"""Uygulamanın ortak parçaları: önbellekli yükleme, form doğrulama, risk bantları, hazır profiller.

Neden ayrı bir dosya?
- Sayfalar (``app/app_pages/``) yalnızca arayüzü çizer. Karar veren mantık (doğrulama, risk bandı,
  eşik kararı, profiller) burada, Streamlit'ten bağımsız küçük fonksiyonlar olarak durur; böylece
  ``tests/test_app.py`` bunları tek tek test edebilir.
- Uygulama EĞİTİM YAPMAZ: ``models/`` altındaki kayıtlı pipeline'ları ve JSON dosyalarını okur.
  Veri yalnızca train'in %1–%99 aralığını hesaplamak için okunur (uyarı mesajı için).

Önbellek:
- ``@st.cache_resource``: modeller, JSON dosyaları, SHAP açıklayıcısı. Süreç başına BİR kez
  yüklenir ve tüm kullanıcılar aynı nesneyi paylaşır (kopyalanmaz; modeller salt okunur).
- ``@st.cache_data``: train aralıkları gibi küçük, kopyalanabilir veriler.
"""

from __future__ import annotations

import sys
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
ROOT_DIR = APP_DIR.parent
PAGES_DIR = APP_DIR / "app_pages"

# joblib uyarısı (PLAN Aşama 7): kaydedilen pipeline özel sınıflara "src.preprocessing..." adresiyle
# başvurur. ``streamlit run app/Home.py`` yalnızca app/ klasörünü sys.path'e koyar; repo kökü
# eklenmezse joblib.load "No module named 'src'" hatası verir. Bu yüzden src importlarından ÖNCE.
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import json  # noqa: E402

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.baseline import fmt_dec  # noqa: E402
from src.calibration import base_pipeline  # noqa: E402
from src.config import (  # noqa: E402
    GRADE_ORDER,
    KAGGLE_DATASET,
    MAX_AGE,
    MAX_EMP_LENGTH,
    MIN_WORKING_AGE,
    CLEANING_LOG_PATH,
    FIGURES_DIR,
    MODELS_DIR,
    REPORTS_DIR,
    PERCENT_INCOME_COL,
    RAW_FEATURES,
)
from src.data import clean_data, load_clean_split, load_raw_data  # noqa: E402
from src.eda import CATEGORY_LABELS_TR, COLORS, LABELS_TR, fmt_int, fmt_pct  # noqa: E402
from src.explain import make_explainer  # noqa: E402
from src.models import MODEL_LABELS, TUNED_MODELS  # noqa: E402
from src.preprocessing import compute_loan_percent_income  # noqa: E402

KAGGLE_URL = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}"
EVAL_DIR = REPORTS_DIR / "evaluation"
DISCLAIMER = "Eğitim amaçlı bir projedir; gerçek kredi kararı için kullanılmamalıdır."

# ---------------------------------------------------------------------------
# Form doğrulama kuralları
# ---------------------------------------------------------------------------
# Yaş üst sınırı, çalışma süresi sınırı ve "çalışma süresi ≤ yaş − 14" kuralı src/config.py'deki
# temizlik eşikleriyle AYNI sabitler: eğitimde silinen bir değer kullanımda da kabul edilmez.
MIN_AGE = 18  # kredi başvurusu için reşit olma yaşı (train'deki en küçük yaş 20)

# Eğitim verisi aralığı uyarısı: bu sayısal girdilerden biri train'in %1–%99 aralığı dışındaysa
# tahmin ENGELLENMEZ, sarı uyarı gösterilir. Neden? Ağaç modelleri eğitimde görmediği bölgede
# sabit kalır (ekstrapolasyon yapmaz), KNN'in komşuları uzaklaşır: tahmin daha az güvenilir.
# Kredi / gelir oranı formda sorulmaz ama modele girdiği için o da kontrol edilir.
NUMERIC_INPUTS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "cb_person_cred_hist_length",
]
RANGE_FEATURES = NUMERIC_INPUTS + [PERCENT_INCOME_COL]
RANGE_QUANTILES = (0.01, 0.99)

# ---------------------------------------------------------------------------
# Risk bantları (ana model: kalibre XGBoost olasılığı)
# ---------------------------------------------------------------------------
# Sınırlar SABİT DEĞİL: ana modelin iki eşiğinin kendisi (models/threshold.json, train OOF'tan seçildi,
# kalibre ölçekte; XGBoost'ta F2 = 0,161, F1 = 0,506):
# - Düşük  p < F2 eşiği      : riski kaçırmama eşiği bile onaylar → iki eşik de "Onay önerilir".
# - Orta   F2 ≤ p < F1 eşiği : karar seçilen eşiğe (iş politikasına) bağlı: temkinli eşik onaylar,
#                              riski kaçırmama eşiği "Riskli" der.
# - Yüksek p ≥ F1 eşiği      : temkinli eşik bile reddeder → iki eşik de "Riskli".
# Böylece rozet ile karar ASLA çelişmez (tests/test_app.py bunu ızgara üzerinde doğrular). Önceki
# yuvarlak sınırlar (0,15 / 0,50) 0,500–0,506 aralığında "Yüksek" rozetiyle "Onay" kararını aynı
# anda gösterebiliyordu. Eşikler değişirse (yeniden eğitim) bantlar kendiliğinden güncellenir.
# Train OOF kontrolü (kalibre XGBoost, 25.927 başvuru; test kullanılmadı):
#   Düşük %71,9 başvuru, gerçek temerrüt oranı %4,2; Orta %11,2 / %23,9 (≈ ortalama oran %21,9);
#   Yüksek %17,0 / %95,5. Bantlar gerçekten farklı risk düzeylerini ayırıyor.

# Grafik renkleri, açık ve koyu tema için AYRI seçildi (koyu tema otomatik ters çevirme değil):
# - Gösterge bantları: referans paletin durum (status) renklerinin zemine karıştırılmış tonları
#   (açıkta %20 renk + beyaz, koyuda %35 renk + koyu zemin #0e1117). Renk tek başına anlam taşımaz:
#   risk seviyesi ayrıca ikon + etiketli rozetle yazılır.
# - Katkı grafiği: paletin kırmızı ve mavi adımları (kırmızı riski artırır, mavi azaltır). İki tema
#   için de dataviz doğrulayıcısından geçti (aydınlık bandı, renk körlüğü ayrımı ΔE ≥ 20, zemine
#   karşı kontrast ≥ 3:1).
# - Modeller ve sınıflar: referans paletin kategorik adımları SABİT sırayla (1 mavi, 2 turuncu, 3 su
#   yeşili, 4 sarı); renk modele bağlıdır, sıralamaya değil (rapor grafikleriyle aynı eşleme).
# - Isı haritası: tek tonlu sıralı mavi rampa (açıktan koyuya = düşükten yükseğe temerrüt oranı).
THEME_COLORS = {
    "light": {"ink": COLORS["text"], "axis": COLORS["axis"], "up": "#ec4647", "down": "#257de0",
              "tints": {"low": "#ceeed3", "mid": "#fef0d0", "high": "#f8d8d8"},
              "models": {"logreg": "#257de0", "knn": "#f47230", "rf": "#00b894", "xgb": "#f2a600"},
              "target": {0: "#257de0", 1: "#f47230"},
              "sequential": ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]},
    "dark": {"ink": "#efefef", "axis": "#555555", "up": "#eb6263", "down": "#338ced",
             "tints": {"low": "#0d471b", "mid": "#614a16", "high": "#562024"},
             "models": {"logreg": "#338ced", "knn": "#e76624", "rf": "#00a888", "xgb": "#d28e05"},
             "target": {0: "#338ced", 1: "#e76624"},
             # koyu zeminde büyüklük AÇIKLIKLA artar: düşük oran zemine yakın, yüksek oran parlak
             "sequential": ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3", "#cce3fd"]},
}

# Kategorik alanların seçenekleri: modelin eğitimde gördüğü kodlar (görünen metin Türkçe etiket).
HOME_OPTIONS = ["RENT", "MORTGAGE", "OWN", "OTHER"]
INTENT_OPTIONS = ["EDUCATION", "MEDICAL", "VENTURE", "PERSONAL", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"]
TOP_CONTRIBUTIONS = 8  # "Bu karar neden?" grafiğinde gösterilen en büyük katkı sayısı

# ---------------------------------------------------------------------------
# Eşikler
# ---------------------------------------------------------------------------
# İki eşik de Aşama 5'te train OOF tahminlerinden seçildi (test kullanılmadı). Kalibre modellerde
# kalibre ölçeğe dönüştürüldü (Karar 5); KNN'de Aşama 5 değerleri. Karar kuralı eğitimdekiyle aynı:
# p ≥ eşik → "Riskli".
THRESHOLD_CHOICES = {"f1": "Temkinli (F1 eşiği)", "f2": "Riski kaçırmama (F2 eşiği)"}
UNCALIBRATED_NOTE = "Kalibre edilmedi, orta bölgede riski düşük gösterebilir"

# ---------------------------------------------------------------------------
# Hazır profiller: TEST setinden gerçek başvurular
# ---------------------------------------------------------------------------
# İndeks = ham CSV'nin 0 tabanlı satır indeksi (src.data.load_clean_split() içindeki X_test.index;
# tests/test_app.py değerlerin bu satırlarla birebir aynı olduğunu doğrular). Test seti burada
# YALNIZCA demo örneği seçmek için kullanıldı; hiçbir model, eşik ya da bant buna göre değişmedi.
# Üç profilin de sayısal değerleri train'in %1–%99 aralığında (aralık uyarısı çıkmaz).
PROFILES = {
    # Satır 21036: A notu, konut kredili, kredi/gelir 0,09, geçmiş temerrüt yok.
    # Gerçek sonuç: sorunsuz (0). Kalibre XGBoost 0,010.
    "low": {
        "label": "Düşük riskli başvuru",
        "row": 21036,
        "actual": 0,
        "values": {
            "person_age": 32, "person_income": 45000, "person_home_ownership": "MORTGAGE",
            "person_emp_length": 7, "loan_intent": "DEBTCONSOLIDATION", "loan_grade": "A",
            "loan_amnt": 4000, "loan_int_rate": 7.49, "cb_person_default_on_file": "N",
            "cb_person_cred_hist_length": 7,
        },
    },
    # Satır 716: D notu, kiracı, kredi/gelir 0,30, 1 yıllık çalışma geçmişi.
    # Gerçek sonuç: temerrüt (1). Kalibre XGBoost 0,943.
    "high": {
        "label": "Yüksek riskli başvuru",
        "row": 716,
        "actual": 1,
        "values": {
            "person_age": 23, "person_income": 66000, "person_home_ownership": "RENT",
            "person_emp_length": 1, "loan_intent": "VENTURE", "loan_grade": "D",
            "loan_amnt": 20000, "loan_int_rate": 14.11, "cb_person_default_on_file": "N",
            "cb_person_cred_hist_length": 3,
        },
    },
    # Satır 5536: hata analizindeki tipik kaçırılan temerrüt profili (B notu, kiracı, kredi/gelir
    # < 0,20; Aşama 6 §8). XGBoost'un F1 eşiğinde kaçırdığı bu gruptaki temerrütler arasında
    # sayısal özellikleri grubun medyanına en yakın satır. Gerçek sonuç: temerrüt (1), ama kalibre
    # XGBoost 0,113 diyor: iki eşikte de "onay". Model bu başvuruyu ayırt edecek sinyal görmüyor.
    "hard": {
        "label": "Modelin zorlandığı profil",
        "row": 5536,
        "actual": 1,
        "values": {
            "person_age": 22, "person_income": 59004, "person_home_ownership": "RENT",
            "person_emp_length": 3, "loan_intent": "EDUCATION", "loan_grade": "B",
            "loan_amnt": 5000, "loan_int_rate": 11.11, "cb_person_default_on_file": "N",
            "cb_person_cred_hist_length": 3,
        },
    },
}

# Formun ilk açılıştaki değerleri (tests/conftest.py'deki form satırı). Faiz, C notunun train
# medyanıyla doldurulur (sayfa açılırken ``init_form_state``).
DEFAULT_APPLICATION = {
    "person_age": 30, "person_income": 45000, "person_home_ownership": "RENT",
    "person_emp_length": 4, "loan_intent": "EDUCATION", "loan_grade": "C",
    "loan_amnt": 9000, "cb_person_default_on_file": "N", "cb_person_cred_hist_length": 6,
}

# Session state anahtarları: form alanlarının key'i özellik adının kendisi (RAW_FEATURES).
APPLICATION_KEY = "application"      # son geçerli başvuru (sözlük); sonuç bölümü bunu çizer
PROFILE_KEY = "loaded_profile"       # yüklenen hazır profilin anahtarı (yoksa None)
ERRORS_KEY = "form_errors"           # son gönderimdeki doğrulama hataları
THRESHOLD_KEY = "threshold_kind"     # "f1" / "f2"


# ---------------------------------------------------------------------------
# Yükleme (önbellekli; eğitim yok)
# ---------------------------------------------------------------------------
def _read_json(name: str) -> dict:
    return json.loads((MODELS_DIR / name).read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Modeller yükleniyor…")
def load_models() -> dict:
    """Dört kayıtlı model (ön işleme dahil tam pipeline; LogReg/RF/XGBoost kalibre, KNN ham)."""
    return {name: joblib.load(MODELS_DIR / f"{name}.joblib") for name in TUNED_MODELS}


@st.cache_resource
def load_metrics() -> dict:
    """Aşama 6 test sonuçları (``models/metrics.json``; her modelde "calibrated" alanı)."""
    return _read_json("metrics.json")


@st.cache_resource
def load_thresholds() -> dict:
    """Train OOF'tan seçilen eşikler (``models/threshold.json``), model adına göre."""
    return _read_json("threshold.json")["models"]


def main_model_name() -> str:
    """Ana model: Aşama 5'te tuned CV ROC-AUC'si en yüksek model (XGBoost; test değil)."""
    return load_metrics()["best_model"]


@st.cache_resource(show_spinner="Açıklama modeli hazırlanıyor…")
def load_explainer():
    """Ana modelin TreeSHAP açıklayıcısı (995 ağacı okumak bir kez yapılır)."""
    return make_explainer(load_models()[main_model_name()])


@st.cache_resource
def grade_rate_medians() -> dict[str, float]:
    """Kredi notuna göre train medyan faiz oranı.

    Ayrı bir hesap YAPILMAZ: kayıtlı pipeline'daki ``GradeMedianImputer``'ın eğitimde (yalnızca
    train) öğrendiği değerler okunur. Böylece formdaki varsayılan faiz, modelin eksik faizi
    doldururken kullandığı sayının aynısıdır.
    """
    imputer = base_pipeline(load_models()[main_model_name()]).named_steps["int_rate_imputer"]
    return {grade: float(imputer.group_medians_[grade]) for grade in GRADE_ORDER}


@st.cache_data(show_spinner="Veri yükleniyor…")
def load_clean_data() -> pd.DataFrame:
    """Temizlenmiş verinin tamamı (train + test), Veri Keşfi sayfası için (yalnızca betimleme).

    Kredi/gelir oranı ham sütundan DEĞİL, tutar ÷ gelir olarak yeniden hesaplanır (Karar 1): ham
    sütunda 429 satırlık hedefe bağlı sapma var.
    """
    df, _ = clean_data(load_raw_data())
    return df.assign(**{PERCENT_INCOME_COL: compute_loan_percent_income(df["loan_amnt"], df["person_income"])})


@st.cache_data
def load_cleaning_log() -> dict:
    """Temizlik kaydı (``reports/cleaning_log.json``, ``python -m src.data`` yazar)."""
    return json.loads(CLEANING_LOG_PATH.read_text(encoding="utf-8"))


@st.cache_data
def load_best_params() -> dict:
    return _read_json("best_params.json")


@st.cache_data(show_spinner="Test eğrileri yükleniyor…")
def load_test_curves() -> dict[str, pd.DataFrame]:
    """``src.evaluate``'in yazdığı test eğrileri ve olasılıkları. Uygulama bunları HESAPLAMAZ, okur."""
    return {
        "roc": pd.read_csv(EVAL_DIR / "roc_curves.csv"),
        "pr": pd.read_csv(EVAL_DIR / "pr_curves.csv"),
        "probabilities": pd.read_csv(EVAL_DIR / "test_probabilities.csv", index_col="row"),
        "hpo": pd.read_csv(REPORTS_DIR / "hpo" / "hpo_comparison.csv"),
        "cv_vs_test": pd.read_csv(EVAL_DIR / "cv_vs_test.csv"),
    }


@st.cache_data(show_spinner="Eğitim verisi aralıkları hesaplanıyor…")
def train_ranges() -> dict[str, tuple[float, float]]:
    """Sayısal girdilerin TRAIN verisindeki %1 ve %99 değerleri (test kullanılmaz)."""
    split, _ = load_clean_split()
    X = split.X_train.assign(
        **{PERCENT_INCOME_COL: compute_loan_percent_income(split.X_train["loan_amnt"], split.X_train["person_income"])}
    )
    q = X[RANGE_FEATURES].quantile(list(RANGE_QUANTILES))
    return {col: (float(q[col].iloc[0]), float(q[col].iloc[1])) for col in RANGE_FEATURES}


# ---------------------------------------------------------------------------
# Saf mantık (Streamlit'ten bağımsız; testler doğrudan çağırır)
# ---------------------------------------------------------------------------
def application_frame(application: dict) -> pd.DataFrame:
    """Formdaki 10 ham alan → modele giden 1 satırlık DataFrame (eğitimdeki sütun sırası).

    ``loan_percent_income`` burada YOK: pipeline'ın ilk adımı tutar ÷ gelir olarak hesaplar.
    """
    return pd.DataFrame([{col: application[col] for col in RAW_FEATURES}])[RAW_FEATURES]


def validate_application(application: dict) -> list[str]:
    """Engelleyen hatalar (boş liste = geçerli). Mesajlar kullanıcıya olduğu gibi gösterilir."""
    if any(application.get(col) is None for col in RAW_FEATURES):
        return ["Tüm alanlar doldurulmalı."]
    errors = []
    age, emp = application["person_age"], application["person_emp_length"]
    if not MIN_AGE <= age <= MAX_AGE:
        errors.append(f"Yaş {MIN_AGE} ile {MAX_AGE} arasında olmalı (girilen: {fmt_int(age)}).")
    if not 0 <= emp <= MAX_EMP_LENGTH:
        errors.append(f"Çalışma süresi 0 ile {MAX_EMP_LENGTH} yıl arasında olmalı (girilen: {fmt_int(emp)}).")
    elif emp > age - MIN_WORKING_AGE:
        errors.append(
            f"Çalışma süresi en fazla yaş − {MIN_WORKING_AGE} = {fmt_int(max(age - MIN_WORKING_AGE, 0))} yıl "
            f"olabilir: {MIN_WORKING_AGE} yaşından önce çalışmaya başlanmış kabul edilmez."
        )
    if not application["person_income"] > 0:
        errors.append("Yıllık gelir 0'dan büyük olmalı.")
    if not application["loan_amnt"] > 0:
        errors.append("Kredi tutarı 0'dan büyük olmalı.")
    return errors


def out_of_range(application: dict, ranges: dict[str, tuple[float, float]]) -> list[dict]:
    """Train'in %1–%99 aralığı dışındaki sayısal değerler (uyarı içindir, engellemez)."""
    values = dict(application)
    values[PERCENT_INCOME_COL] = compute_loan_percent_income(application["loan_amnt"], application["person_income"])
    return [
        {"feature": col, "value": float(values[col]), "low": low, "high": high}
        for col, (low, high) in ranges.items()
        if not low <= values[col] <= high
    ]


def confusion_at(y, p, threshold: float) -> dict[str, float]:
    """Kaydedilmiş olasılıklardan seçilen eşikte karışıklık matrisi ve metrikler (p ≥ eşik → temerrüt).

    src.evaluate.threshold_metrics ile aynı kural; tests/test_app.py metrics.json'daki değerlerle
    aynı sonucu verdiğini doğrular.
    """
    y, pred = np.asarray(y).astype(int), np.asarray(p) >= threshold
    tp = int(np.sum(pred & (y == 1)))
    fp = int(np.sum(pred & (y == 0)))
    fn = int(np.sum(~pred & (y == 1)))
    tn = int(np.sum(~pred & (y == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "precision": precision, "recall": recall, "f1": f1,
            "accuracy": (tp + tn) / len(y)}


def risk_bands(entry: dict) -> tuple[float, float]:
    """Ana modelin threshold.json kaydından bant sınırları: (F2 eşiği, F1 eşiği)."""
    low_max, high_min = model_threshold(entry, "f2"), model_threshold(entry, "f1")
    if not low_max <= high_min:
        raise ValueError(f"F2 eşiği ({low_max}) F1 eşiğinden ({high_min}) büyük olamaz")
    return low_max, high_min


def risk_level(p: float, bands: tuple[float, float]) -> tuple[str, str, str]:
    """(etiket, rozet rengi, ikon). ``bands`` = ``risk_bands(...)``; gerekçe yukarıda."""
    low_max, high_min = bands
    if p < low_max:
        return "Düşük risk", "green", ":material/check_circle:"
    if p < high_min:
        return "Orta risk", "orange", ":material/warning:"
    return "Yüksek risk", "red", ":material/error:"


def model_threshold(entry: dict, kind: str) -> float:
    """threshold.json kaydından seçilen türdeki eşik ("f1" = temkinli, "f2" = riski kaçırmama)."""
    return float(entry["threshold"] if kind == "f1" else entry["at_f2_threshold"]["threshold"])


def decision_label(p: float, threshold: float) -> str:
    """Eğitimdeki kuralın aynısı: olasılık eşiğe eşit ya da büyükse riskli."""
    return "Riskli" if p >= threshold else "Onay önerilir"


# Türkçede sayıya gelen iyelik eki ("12'si", "30'u") sayının OKUNUŞUNDAKİ son kelimeye göre değişir:
# on iki → ikisi, otuz → otuzu. Sıfır olmayan son basamak belirler; o yoksa onlar basamağı.
_UNIT_SUFFIX = {1: "i", 2: "si", 3: "ü", 4: "ü", 5: "i", 6: "sı", 7: "si", 8: "i", 9: "u"}
_TENS_SUFFIX = {10: "u", 20: "si", 30: "u", 40: "ı", 50: "si", 60: "ı", 70: "i", 80: "i", 90: "ı"}


def count_with_suffix(n: int) -> str:
    """1–100 arası sayı + iyelik eki: 12 → "12'si", 30 → "30'u", 100 → "100'ü"."""
    if not 1 <= n <= 100:
        raise ValueError(f"1–100 arası bekleniyor: {n}")
    if n == 100:
        suffix = "ü"
    elif n % 10:
        suffix = _UNIT_SUFFIX[n % 10]
    else:
        suffix = _TENS_SUFFIX[n]
    return f"{n}'{suffix}"


def expected_defaults_sentence(p: float) -> str:
    """Kalibre olasılığın sıklık okuması: 0,113 → "100 benzer başvurudan yaklaşık 11'i ..."."""
    n = int(np.floor(p * 100 + 0.5))  # yarımı yukarı yuvarla (Python round() çifte yuvarlar)
    if n == 0:
        return "100 benzer başvurudan 1'den azı temerrüde düşer."
    return f"100 benzer başvurudan yaklaşık {count_with_suffix(n)} temerrüde düşer."


def format_feature_value(feature: str, value) -> str:
    """Açıklama grafiğinde özelliğin değeri (Türkçe sayı yazımı)."""
    if isinstance(value, str):
        return value
    if feature in ("person_income", "loan_amnt"):
        return fmt_int(value)
    if feature in (PERCENT_INCOME_COL, "loan_int_rate"):
        return fmt_dec(value, 2)
    return fmt_int(value)  # yaş, çalışma süresi, kredi geçmişi: tam sayı yıl


def category_label(feature: str, value: str) -> str:
    return CATEGORY_LABELS_TR.get(feature, {}).get(value, value)


# ---------------------------------------------------------------------------
# Grafikler
# ---------------------------------------------------------------------------
def theme_colors() -> dict:
    """Kullanıcının tarayıcı temasına göre renkler (tema bilinmiyorsa açık tema)."""
    theme = getattr(st.context, "theme", None)
    return THEME_COLORS["dark" if getattr(theme, "type", None) == "dark" else "light"]


def gauge_figure(p: float, threshold: float, bands: tuple[float, float]) -> go.Figure:
    """Temerrüt olasılığı göstergesi: bantlar risk seviyeleri, ince çizgi seçilen eşik.

    Bant sınırları iki eşiğin kendisi olduğu için çizgi her zaman bir bant sınırının üstündedir.
    """
    colors = theme_colors()
    low, high = bands[0] * 100, bands[1] * 100
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=p * 100,
        number={"prefix": "%", "valueformat": ".1f", "font": {"size": 44}},
        gauge={
            "axis": {"range": [0, 100], "tickvals": [0, low, high, 100],
                     "ticktext": ["%0", "%" + fmt_dec(low, 1), "%" + fmt_dec(high, 1), "%100"]},
            "bar": {"color": colors["ink"], "thickness": 0.28},
            "bgcolor": "rgba(0,0,0,0)",
            "borderwidth": 0,
            "steps": [
                {"range": [0, low], "color": colors["tints"]["low"]},
                {"range": [low, high], "color": colors["tints"]["mid"]},
                {"range": [high, 100], "color": colors["tints"]["high"]},
            ],
            "threshold": {"line": {"color": colors["ink"], "width": 3}, "thickness": 0.9, "value": threshold * 100},
        },
    ))
    fig.update_layout(separators=",.", height=250, margin={"l": 45, "r": 45, "t": 20, "b": 10})
    return fig


def contribution_figure(contributions: pd.DataFrame, top: int = TOP_CONTRIBUTIONS) -> go.Figure:
    """En büyük ``top`` SHAP katkısı, yatay bar: kırmızı riski artırır, mavi azaltır."""
    colors = theme_colors()
    rows = contributions.head(top).iloc[::-1]  # plotly yatay barda ilk kategori altta: en büyük üste
    labels = np.array([f"{r.label} = {format_feature_value(r.feature, r.value)}" for r in rows.itertuples()])
    fig = go.Figure()
    for name, mask, color in (
        ("Riski artırır", rows["shap"].to_numpy() > 0, colors["up"]),
        ("Riski azaltır", rows["shap"].to_numpy() <= 0, colors["down"]),
    ):
        fig.add_bar(
            x=rows["shap"].to_numpy()[mask], y=labels[mask], orientation="h", name=name,
            marker={"color": color, "cornerradius": 4},
            hovertemplate="<b>%{y}</b><br>Katkı: %{x:+.3f} log-odds<extra></extra>",
        )
    fig.update_layout(
        separators=",.", height=60 + 38 * len(rows), bargap=0.3,
        margin={"l": 10, "r": 10, "t": 40, "b": 50},
        legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "title": None},
        xaxis={"title": "Katkı (log-odds): + riski artırır, − azaltır", "zeroline": True,
               "zerolinecolor": colors["axis"], "zerolinewidth": 1},
        yaxis={"categoryorder": "array", "categoryarray": list(labels), "title": None},
    )
    return fig


def footer() -> None:
    """Her sayfanın altındaki not."""
    st.divider()
    st.caption(f":material/info: {DISCLAIMER}")

