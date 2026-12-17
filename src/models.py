"""Modeller, dengesizlik yöntemleri ve çapraz doğrulama düzeni.

Her model kendi preprocessor'ıyla TEK bir pipeline olarak kurulur. Kaydedilen ve
uygulamada yüklenen nesne bu pipeline'dır: ön işleme + model birlikte.

Pipeline neden "düz" (preprocessor adımları + model) ve iç içe değil?
    SMOTE için ``imblearn.pipeline.Pipeline`` gerekir ve imblearn ara adım olarak iç içe
    bir ``Pipeline`` kabul etmez. Bu yüzden preprocessor'ın adımları açılıp sıraya dizilir:
    ``percent_income → int_rate_imputer → columns → [smote] → model``.
    Bonus: SMOTE'suz pipeline'larda ``pipe[:-1]`` preprocessor'ın kendisidir; SHAP için sütun
    isimleri ``pipe[:-1].get_feature_names_out()`` ile alınır. (SMOTE'lu pipeline'da son iki adım
    örnekleyici + model olduğu için preprocessor ``pipe[:-2]``; örnekleyici ``transform`` sunmaz.)
"""

from __future__ import annotations

import numpy as np
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.config import CV_FOLDS, RANDOM_STATE, USE_MISSING_INDICATOR
from src.preprocessing import PREPROCESSOR_FACTORIES

# ---------------------------------------------------------------------------
# Model kataloğu
# ---------------------------------------------------------------------------
MODEL_NAMES = ("dummy", "logreg", "knn", "rf", "xgb")

MODEL_LABELS = {
    "dummy": "Dummy (en sık sınıf)",
    "logreg": "Lojistik Regresyon",
    "knn": "KNN",
    "rf": "Random Forest",
    "xgb": "XGBoost",
}

# Hangi model hangi ön işlemeyi kullanır?
# - LogReg ve KNN ölçeğe duyarlı (katsayı büyüklüğü / mesafe) → doğrusal preprocessor (log + ölçek).
# - RF ve XGBoost eşik soruları sorar, ölçekten etkilenmez → ağaç preprocessor.
# - Dummy özelliklere hiç bakmaz; en ucuz olan ağaç preprocessor yeterli.
PREPROCESSOR_KIND = {"dummy": "tree", "logreg": "linear", "knn": "linear", "rf": "tree", "xgb": "tree"}

BALANCING_METHODS = ("none", "weights", "smote")
BALANCING_LABELS = {"none": "Dengeleme yok", "weights": "Sınıf ağırlığı", "smote": "SMOTE"}


def negative_positive_ratio(y) -> float:
    """XGBoost'un ``scale_pos_weight`` değeri: negatif örnek sayısı / pozitif örnek sayısı."""
    y = np.asarray(y)
    positives = int((y == 1).sum())
    if positives == 0:
        raise ValueError("Pozitif sınıf yok; scale_pos_weight hesaplanamaz")
    return float((y == 0).sum() / positives)


def make_estimator(name: str, *, balancing: str = "none", pos_weight: float | None = None):
    """Kütüphane varsayılan parametreleriyle model (Aşama 4 baseline).

    Sabitlenenler yalnızca: ``random_state=42`` (tekrarlanabilirlik) ve ``n_jobs=1``.
    Neden model içi ``n_jobs=1``? Paralellik ``cross_validate(n_jobs=-1)`` katmanında:
    5 kat aynı anda eğitilir. Model de çekirdek isterse işlemciler aşırı paylaşılır, yavaşlar.

    ``balancing="weights"`` → azınlık sınıfın (temerrüt) hatası daha pahalı sayılır:
    - LogReg / RF: ``class_weight="balanced"`` (ağırlık = n / (2 · sınıf sayısı)),
    - XGBoost: ``scale_pos_weight = negatif / pozitif`` (≈ 3,57).
    KNN ve Dummy sınıf ağırlığı desteklemez.
    """
    if balancing not in ("none", "weights"):
        raise ValueError(f"make_estimator yalnızca 'none' ya da 'weights' alır; gelen: {balancing!r}")
    weighted = balancing == "weights"
    if weighted and name in ("dummy", "knn"):
        raise ValueError(f"{MODEL_LABELS[name]} sınıf ağırlığı desteklemiyor")

    if name == "dummy":
        # "Herkese 0 de" modeli: accuracy tuzağını gösterir (%78 doğruluk, sıfır recall).
        return DummyClassifier(strategy="most_frequent")
    if name == "logreg":
        return LogisticRegression(random_state=RANDOM_STATE, class_weight="balanced" if weighted else None)
    if name == "knn":
        return KNeighborsClassifier(n_jobs=1)
    if name == "rf":
        return RandomForestClassifier(
            random_state=RANDOM_STATE, n_jobs=1, class_weight="balanced" if weighted else None
        )
    if name == "xgb":
        if weighted and pos_weight is None:
            raise ValueError("XGBoost sınıf ağırlığı için pos_weight (negatif/pozitif) gerekli")
        return XGBClassifier(
            random_state=RANDOM_STATE, n_jobs=1, scale_pos_weight=pos_weight if weighted else None
        )
    raise ValueError(f"Bilinmeyen model: {name!r}; seçenekler: {MODEL_NAMES}")


def make_model_pipeline(
    name: str,
    *,
    use_missing_indicator: bool = USE_MISSING_INDICATOR,
    balancing: str = "none",
    y=None,
):
    """Ön işleme + (gerekirse SMOTE) + model: CV'ye ve kayda giden tam pipeline.

    ``balancing="smote"``:
        SMOTE azınlık sınıftan, komşuları arasına sentetik örnekler ekler. imblearn
        Pipeline'ında örnekleyici YALNIZCA ``fit`` sırasında çalışır; ``predict`` /
        ``transform`` sırasında atlanır. CV'de bu, sentetik örneklerin sadece eğitim
        katlarına eklenmesi, doğrulama katının gerçek veriyle kalması demektir.
        SMOTE komşuları mesafeyle bulur. Ağaç preprocessor'ı ölçeksiz olduğu için önüne
        bir ``StandardScaler`` konur (yoksa gelir sütunu mesafeyi tek başına belirler).
        Ağaçlar ölçeklemeden etkilenmediği için bu adım yalnızca komşu seçimini düzeltir.

    ``balancing="weights"`` ve XGBoost: ``scale_pos_weight`` ``y``'den hesaplanır.
        CV'de ``y`` tüm train'dir; stratified katlarda her eğitim katının oranı aynıdır
        (bkz. ``src/baseline.py`` çıktısı), yani katın kendi oranıyla aynı sayı çıkar.
    """
    if balancing not in BALANCING_METHODS:
        raise ValueError(f"Bilinmeyen dengeleme yöntemi: {balancing!r}; seçenekler: {BALANCING_METHODS}")
    kind = PREPROCESSOR_KIND[name]
    steps = list(PREPROCESSOR_FACTORIES[kind](use_missing_indicator=use_missing_indicator).steps)

    if balancing == "smote":
        if kind == "tree":
            steps.append(("scale_for_smote", StandardScaler().set_output(transform="pandas")))
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
        steps.append(("model", make_estimator(name)))
        return ImbPipeline(steps)

    pos_weight = None
    if balancing == "weights" and name == "xgb":
        if y is None:
            raise ValueError("XGBoost + sınıf ağırlığı için y verilmeli (scale_pos_weight hesabı)")
        pos_weight = negative_positive_ratio(y)
    steps.append(("model", make_estimator(name, balancing=balancing, pos_weight=pos_weight)))
    return Pipeline(steps)


# ---------------------------------------------------------------------------
# Çapraz doğrulama düzeni ve metrikler
# ---------------------------------------------------------------------------
def make_cv() -> StratifiedKFold:
    """5 katlı stratified CV. ``shuffle=True`` + sabit tohum: katlar her çalıştırmada aynı.

    Aynı katların kullanılması önemli: bayraklı/bayraksız ya da dengeleme yöntemleri
    karşılaştırılırken fark kat seçiminden değil, yalnızca yöntemden gelir.
    """
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


# Eşik gerektiren metrikler (F1, recall, precision, accuracy) varsayılan 0,5 eşiğiyle hesaplanır.
# ``zero_division=0``: Dummy hiç pozitif tahmin etmez; precision 0/0 olur → uyarı yerine 0.
SCORING = {
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
    "f1": make_scorer(f1_score, zero_division=0),
    "recall": make_scorer(recall_score, zero_division=0),
    "precision": make_scorer(precision_score, zero_division=0),
    "accuracy": "accuracy",
}

METRIC_LABELS = {
    "roc_auc": "ROC-AUC",
    "average_precision": "PR-AUC",
    "f1": "F1",
    "recall": "Recall",
    "precision": "Precision",
    "accuracy": "Accuracy",
}
