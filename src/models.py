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
from scipy.stats import loguniform, randint, uniform
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, make_scorer, precision_score, recall_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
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
    estimator=None,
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

    ``estimator``: verilirse varsayılan model yerine bu kullanılır (HPO'nun temel modeli).
    """
    if balancing not in BALANCING_METHODS:
        raise ValueError(f"Bilinmeyen dengeleme yöntemi: {balancing!r}; seçenekler: {BALANCING_METHODS}")
    kind = PREPROCESSOR_KIND[name]
    steps = list(PREPROCESSOR_FACTORIES[kind](use_missing_indicator=use_missing_indicator).steps)

    if estimator is not None:
        if balancing != "none":
            raise ValueError("estimator verildiğinde dengeleme parametrelerle (arama uzayında) ayarlanır")
        return Pipeline(steps + [("model", estimator)])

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


# ---------------------------------------------------------------------------
# Hiperparametre optimizasyonu (Aşama 5): arama uzayları
# ---------------------------------------------------------------------------
TUNED_MODELS = ("logreg", "knn", "rf", "xgb")

# HPO skorları; en iyi aday ROC-AUC'ye göre seçilir (refit). Eşikli metrikler 0,5'te.
HPO_SCORING = {k: SCORING[k] for k in ("roc_auc", "average_precision", "f1", "recall")}
HPO_REFIT = "roc_auc"
RANDOM_SEARCH_ITERATIONS = {"rf": 40, "xgb": 50}

# LogReg: PLAN'daki C ızgarası. sklearn 1.10'da ``penalty`` kaldırıldı ve ``C`` kullanımdan
# kalkıyor: ceza türü ``l1_ratio`` ile (0 = L2, 1 = L1), gücü ``alpha = 1/C`` ile verilir.
# Arama ``alpha`` üzerinde yapılır; tablo ve grafiklerde ders/literatür alışkanlığıyla C gösterilir.
LOGREG_C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0, 100.0)
LOGREG_ALPHA_GRID = tuple(round(1.0 / c, 6) for c in LOGREG_C_GRID)  # 1000, 100, 10, 1, 0.1, 0.01


def make_tuning_estimator(name: str):
    """HPO'da aranan parametrelerin dışındakiler sabit: tekrarlanabilirlik ve tek çekirdek."""
    if name == "logreg":
        # newton-cd-gram: hem L1 (l1_ratio=1) hem L2 (l1_ratio=0) çözer; n_samples >> n_features
        # olduğu için uygun. (liblinear 1.10'da kullanımdan kalkıyor; sonuçlar aynı katta ±0,002.)
        return LogisticRegression(solver="newton-cd-gram", random_state=RANDOM_STATE)
    if name == "knn":
        return KNeighborsClassifier(n_jobs=1)
    if name == "rf":
        return RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1)
    if name == "xgb":
        return XGBClassifier(tree_method="hist", random_state=RANDOM_STATE, n_jobs=1)
    raise ValueError(f"HPO yapılmayan model: {name!r}; seçenekler: {TUNED_MODELS}")


def search_space(name: str, y=None) -> dict:
    """PLAN.md §Aşama 5'teki arama uzayları (pipeline içinde olduğu için ``model__`` önekli).

    XGBoost'un ``scale_pos_weight`` adayları: 1 (ağırlık yok) ve train'den negatif/pozitif.
    """
    if name == "logreg":
        return {
            "model__alpha": list(LOGREG_ALPHA_GRID),
            "model__l1_ratio": [0.0, 1.0],
            "model__class_weight": [None, "balanced"],
        }
    if name == "knn":
        return {
            "model__n_neighbors": [3, 5, 7, 11, 15, 21, 31],
            "model__weights": ["uniform", "distance"],
            "model__p": [1, 2],
        }
    if name == "rf":
        return {
            "model__n_estimators": [200, 300, 500],
            "model__max_depth": [None, 10, 15, 20, 30],
            "model__min_samples_split": [2, 5, 10],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", "log2", 0.5],
            "model__class_weight": [None, "balanced", "balanced_subsample"],
        }
    if name == "xgb":
        if y is None:
            raise ValueError("XGBoost arama uzayı için y gerekli (scale_pos_weight = negatif/pozitif)")
        return {
            "model__n_estimators": randint(200, 1001),         # 200–1000
            "model__learning_rate": loguniform(0.01, 0.3),     # küçük değerler daha sık örneklenir
            "model__max_depth": randint(3, 11),                # 3–10
            "model__subsample": uniform(0.6, 0.4),             # 0,6–1,0 (uniform(loc, scale))
            "model__colsample_bytree": uniform(0.6, 0.4),      # 0,6–1,0
            "model__min_child_weight": randint(1, 11),         # 1–10
            "model__gamma": uniform(0.0, 5.0),                 # 0–5
            "model__reg_lambda": uniform(0.5, 4.5),            # 0,5–5
            "model__scale_pos_weight": [1.0, negative_positive_ratio(y)],
        }
    raise ValueError(f"HPO yapılmayan model: {name!r}; seçenekler: {TUNED_MODELS}")


def make_search(name: str, y, *, n_jobs: int = -1, verbose: int = 0):
    """LogReg/KNN → GridSearchCV (küçük uzay, hepsi denenir); RF/XGBoost → RandomizedSearchCV.

    - ``cv=make_cv()``: baseline ile AYNI 5 kat → öncesi/sonrası karşılaştırması eşleşik.
    - ``refit="roc_auc"``: en iyi aday seçildikten sonra tüm train'e yeniden fit edilir
      (``best_estimator_`` = kaydedilecek final pipeline).
    - ``n_jobs=-1`` arama nesnesinde, model içinde ``n_jobs=1``: çekirdekler çakışmaz.
    - Test seti burada YOK: arama yalnızca kendisine verilen (train) veriyi görür.
    """
    pipeline = make_model_pipeline(name, estimator=make_tuning_estimator(name))
    common = {
        "scoring": HPO_SCORING,
        "refit": HPO_REFIT,
        "cv": make_cv(),
        "n_jobs": n_jobs,
        "verbose": verbose,
        "error_score": "raise",  # bir aday hata verirse sessizce NaN yazmak yerine dur
    }
    if name in ("logreg", "knn"):
        return GridSearchCV(pipeline, search_space(name, y), **common)
    return RandomizedSearchCV(
        pipeline,
        search_space(name, y),
        n_iter=RANDOM_SEARCH_ITERATIONS[name],
        random_state=RANDOM_STATE,
        **common,
    )
