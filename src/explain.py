"""Açıklanabilirlik: anlamlı özellik isimleri, XGBoost gain önemi ve SHAP değerleri.

Aşama 6 (rapor grafikleri) ve Aşama 7 (uygulamada tek başvurunun açıklaması) aynı
fonksiyonları kullanır; rapordaki SHAP ile uygulamadaki SHAP aynı koddan gelir.

SHAP kısaca: bir tahmini toplamsal parçalara ayırır:

    ham skor (log-odds) = base value + Σ özellik katkıları (SHAP değerleri)

- **base value**: modelin eğitim verisindeki ortalama ham skoru ("hiçbir şey bilmeden" tahmin).
- **SHAP değeri**: o özelliğin bu başvuruda skoru ne kadar yukarı (+, riski artırır) ya da
  aşağı (−, riski azaltır) ittiği. Oyun teorisindeki Shapley değerine dayanır: özellik,
  diğer özelliklerin tüm olası alt kümelerine eklendiğinde skoru ortalama ne kadar değiştiriyor.
- **TreeSHAP**: ağaç modellerinde bu ortalamayı yaklaşıksız ve hızlı hesaplar.
- XGBoost'ta ham skor log-odds uzayındadır; olasılık = sigmoid(ham skor). Bu yüzden katkılar
  olasılık puanı değil, log-odds birimidir (toplanabilirlik log-odds'ta geçerli).

Özellik isimleri pipeline'ın ``get_feature_names_out()`` çıktısından gelir (ör.
``person_home_ownership_RENT``) ve Türkçe etikete çevrilir ("Konut durumu: Kiracı").

Kalibrasyon (Karar 5): kaydedilen modeller ``CalibratedClassifierCV``'dir (Platt). Buradaki her
fonksiyon kalibre modeli de kabul eder ve İÇİNDEKİ temel modeli açıklar (``base_pipeline``).
Kalibre olasılık = σ(A · ham skor + B), A > 0: ham skorun artan bir fonksiyonu. Bu yüzden bir
katkının yönü (riski artırır / azaltır) ve katkıların büyüklük sıralaması kalibre olasılık için de
geçerlidir. Kalibre log-odds'a göre tam katkılar A · SHAP olurdu: yalnızca ölçek değişir.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap

from src.calibration import base_pipeline
from src.config import GRADE_ORDER
from src.eda import CATEGORY_LABELS_TR, LABELS_TR

# One-hot ile birden çok sütuna açılan ham özellikler. Sütun adı "<ham ad>_<kategori>".
ONE_HOT_SOURCES = ("person_home_ownership", "loan_intent", "cb_person_default_on_file")


# ---------------------------------------------------------------------------
# Özellik isimleri
# ---------------------------------------------------------------------------
def transformed_feature_names(model) -> list[str]:
    """Modelin gördüğü sütun isimleri: son adım (model) hariç pipeline'ın çıktısı."""
    return [str(name) for name in base_pipeline(model)[:-1].get_feature_names_out()]


def source_feature(name: str) -> str:
    """Dönüştürülmüş sütunun geldiği ham özellik: ``loan_intent_MEDICAL`` → ``loan_intent``."""
    for source in ONE_HOT_SOURCES:
        if name.startswith(source + "_"):
            return source
    return name


def feature_label(name: str) -> str:
    """Türkçe, okunaklı etiket.

    ``person_home_ownership_RENT`` → "Konut durumu: Kiracı",
    ``cb_person_default_on_file_Y`` → "Geçmiş temerrüt kaydı: Var",
    ``loan_grade`` → "Kredi notu",
    ``log_person_income`` (doğrusal preprocessor) → "Yıllık gelir (log)".
    """
    if name.startswith("log_") and name[4:] in LABELS_TR:
        return f"{LABELS_TR[name[4:]]} (log)"
    source = source_feature(name)
    if source == name:
        return LABELS_TR.get(name, name)
    category = name[len(source) + 1 :]
    if source == "cb_person_default_on_file":
        return f"{LABELS_TR[source]}: {'Var' if category == 'Y' else 'Yok'}"
    return f"{LABELS_TR[source]}: {CATEGORY_LABELS_TR.get(source, {}).get(category, category)}"


def display_value(source: str, model_row: pd.Series, raw_row: pd.Series):
    """Açıklama tablosunda gösterilecek değer (modelin gördüğü değer, okunaklı biçimde).

    Sayısallarda doldurulmuş (impute) değer gösterilir, çünkü model onu gördü.
    """
    if source in ("person_home_ownership", "loan_intent", "cb_person_default_on_file"):
        value = raw_row[source]
        return CATEGORY_LABELS_TR[source].get(value, value)
    if source == "loan_grade":  # ordinal kod 0..6 → harf
        return GRADE_ORDER[int(round(model_row[source]))]
    return float(model_row[source])


# ---------------------------------------------------------------------------
# Global önem: XGBoost gain
# ---------------------------------------------------------------------------
def gain_importance(model) -> pd.Series:
    """XGBoost "gain" önemi, toplamı 1 olacak biçimde.

    gain = özelliğin kullanıldığı bölünmelerde kaybın (loss) ORTALAMA azalışı. "Bu özellikle
    yapılan bir bölünme ne kadar iş görüyor?" sorusunu yanıtlar; kaç kez kullanıldığını değil
    (o "weight"/"total_gain"). Hiç kullanılmayan özellik 0 alır.
    """
    pipeline = base_pipeline(model)
    booster = pipeline[-1].get_booster()
    scores = booster.get_score(importance_type="gain")
    names = transformed_feature_names(pipeline)
    series = pd.Series({name: float(scores.get(name, 0.0)) for name in names})
    return series / series.sum()


# ---------------------------------------------------------------------------
# SHAP
# ---------------------------------------------------------------------------
def make_explainer(model) -> shap.TreeExplainer:
    """Pipeline'ın son adımı (ağaç modeli) için TreeSHAP açıklayıcısı.

    Kalibre model verilirse içindeki temel model açıklanır (SHAP kalibre edilmemiş ham skoru
    açıklar). Uygulamada bir kez oluşturulup önbelleğe alınmalı (995 ağacı okumak birkaç yüz ms sürer).
    """
    model = base_pipeline(model)[-1]
    if not hasattr(model, "get_booster") and not hasattr(model, "estimators_"):
        raise TypeError(f"TreeSHAP yalnızca ağaç modelleri içindir; gelen: {type(model).__name__}")
    return shap.TreeExplainer(model)


def shap_explanation(model, X: pd.DataFrame, explainer: shap.TreeExplainer | None = None,
                     *, turkish_labels: bool = True) -> shap.Explanation:
    """Çok satır için SHAP (beeswarm gibi özet grafikler için).

    ``X`` ham 10 sütunlu veri; ön işleme pipeline'ın kendi adımlarıyla yapılır.
    """
    pipeline = base_pipeline(model)
    Xt = pipeline[:-1].transform(X)
    explanation = (explainer or make_explainer(pipeline))(Xt)
    if turkish_labels:
        explanation.feature_names = [feature_label(name) for name in Xt.columns]
    return explanation


@dataclass
class RowExplanation:
    """Tek başvurunun açıklaması.

    ``base_value + contributions["shap"].sum() == margin`` (ham log-odds) ve
    ``score == sigmoid(margin)``: SHAP'in toplanabilirlik özelliği (temel, kalibre edilmemiş model).
    ``probability``: verilen modelin ``predict_proba`` çıktısı; kalibre modelde σ(A·margin + B).
    """

    base_value: float          # ortalama ham skor (log-odds)
    margin: float              # bu başvurunun ham skoru (log-odds)
    score: float               # temel modelin skoru = sigmoid(margin) (kalibre edilmemiş)
    probability: float         # kalibre olasılık (kalibre model verildiyse; değilse = score)
    contributions: pd.DataFrame  # feature, label, value, shap — |shap|'e göre azalan


def explain_row(model, row: pd.DataFrame, explainer: shap.TreeExplainer | None = None,
                *, group_one_hot: bool = True) -> RowExplanation:
    """Tek satırlık başvuru için SHAP değerleri (Aşama 7: uygulamadaki açıklama).

    Parametreler
    ------------
    model : kaydedilmiş model, ör. ``models/xgb.joblib`` (kalibre; SHAP içindeki temel modeli açıklar)
    row : formdan gelen 1 satırlık ham DataFrame (10 sütun, eğitimdekiyle aynı isimler)
    explainer : ``make_explainer`` ile önceden oluşturulmuş açıklayıcı (yoksa burada kurulur)
    group_one_hot : True ise one-hot sütunların katkıları ham özellikte toplanır
        ("Konut durumu: Kiracı +0,4" ve "Konut durumu: Konut kredili −0,1" → "Konut durumu +0,3").
        SHAP toplamsal olduğu için toplam değişmez; kullanıcıya 19 yerine 11 satır gösterilir.
    """
    if len(row) != 1:
        raise ValueError(f"explain_row tek satır bekler; gelen: {len(row)} satır")
    pipeline = base_pipeline(model)
    Xt = pipeline[:-1].transform(row)
    explanation = (explainer or make_explainer(pipeline))(Xt)
    values = np.asarray(explanation.values)[0]
    base_value = float(np.ravel(explanation.base_values)[0])
    model_row, raw_row = Xt.iloc[0], row.iloc[0]

    frame = pd.DataFrame({"feature": list(Xt.columns), "shap": values})
    if group_one_hot:
        frame["feature"] = frame["feature"].map(source_feature)
        frame = frame.groupby("feature", sort=False, as_index=False)["shap"].sum()
        frame["label"] = [LABELS_TR.get(name, name) for name in frame["feature"]]
        frame["value"] = [display_value(name, model_row, raw_row) for name in frame["feature"]]
    else:
        frame["label"] = [feature_label(name) for name in frame["feature"]]
        frame["value"] = [
            int(model_row[name]) if source_feature(name) != name else display_value(name, model_row, raw_row)
            for name in frame["feature"]
        ]
    frame = frame[["feature", "label", "value", "shap"]]
    frame = frame.reindex(frame["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)

    margin = base_value + float(values.sum())
    score = float(pipeline.predict_proba(row)[0, 1])
    probability = float(model.predict_proba(row)[0, 1])
    return RowExplanation(base_value=base_value, margin=margin, score=score, probability=probability,
                          contributions=frame)
