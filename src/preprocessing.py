"""Ön işleme pipeline'ları: özel transformer'lar ve iki preprocessor fabrikası.

Neden bu dosya ``src/`` içinde (notebook'ta değil)?
    ``joblib`` bir modeli kaydederken sınıfın KODUNU değil, yalnızca adresini yazar
    (ör. ``src.preprocessing.GradeMedianImputer``). Model yüklenirken o adres import edilir.
    Sınıf bir notebook hücresinde tanımlansaydı Streamlit uygulaması modeli açamazdı.

Sızıntı önleme ilkesi:
    Veriden bir şey ÖĞRENEN her adım (medyanlar, ölçekleme ortalaması/std'si, one-hot
    kategorileri) burada, Pipeline içinde durur. ``Pipeline.fit`` yalnızca kendisine
    verilen veriyle (train ya da CV'de eğitim katları) çağrılır; test/doğrulama katı
    sadece ``transform`` görür. Böylece test setinin istatistikleri modele sızmaz.

Pipeline'ın adımları (her iki preprocessor'da aynı ilk iki adım):
    1. ``LoanPercentIncomeAdder``  — oranı ``loan_amnt / person_income`` olarak hesaplar (EDA Karar 1)
    2. ``GradeMedianImputer``      — ``loan_int_rate`` eksiklerini kredi notu medyanıyla doldurur
    3. ``ColumnTransformer``       — sütun türüne göre doldurma / kodlama / ölçekleme
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import MissingIndicator, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from src.config import GRADE_ORDER, PERCENT_INCOME_COL, RAW_FEATURES, USE_MISSING_INDICATOR

# ---------------------------------------------------------------------------
# Sütun grupları (ColumnTransformer'a hangi sütunun hangi işleme gideceğini söyler)
# ---------------------------------------------------------------------------
# Çarpık dağılımlı parasal sütunlar: doğrusal modellerde önce log1p (EDA: gelir
# çarpıklığı 32,9 → 0,16). Ağaç modelleri sıralamaya baktığı için log gerekmez.
LOG_COLS = ["person_income", "loan_amnt"]
# Ölçeklenen diğer sayısallar. loan_percent_income ham veriden değil, 1. adımdan gelir.
OTHER_NUMERIC_COLS = ["person_age", "loan_int_rate", PERCENT_INCOME_COL, "cb_person_cred_hist_length"]
EMP_COL = "person_emp_length"          # eksikleri var → SimpleImputer(median)
GRADE_COL = "loan_grade"               # sıralı kategori → OrdinalEncoder (A=0 … G=6)
BINARY_COL = "cb_person_default_on_file"  # Y/N → tek 0/1 sütunu
NOMINAL_COLS = ["person_home_ownership", "loan_intent"]  # sırasız kategori → one-hot


# ---------------------------------------------------------------------------
# Yardımcılar
# ---------------------------------------------------------------------------
def _require_dataframe(X, required: Sequence[str], who: str) -> None:
    """Özel transformer'lar sütun ADIYLA çalışır; bu yüzden DataFrame ve gerekli sütunlar şart."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError(f"{who} pandas DataFrame bekler (sütun adlarıyla çalışır); gelen: {type(X).__name__}")
    missing = [c for c in required if c not in X.columns]
    if missing:
        raise ValueError(f"{who}: girdide eksik sütun(lar) var: {missing}")


def _check_input_features(estimator, input_features) -> list[str]:
    """``get_feature_names_out`` için sklearn sözleşmesi: verilen isimler fit'tekilerle aynı olmalı."""
    check_is_fitted(estimator, "feature_names_in_")
    fitted = list(estimator.feature_names_in_)
    if input_features is not None and list(input_features) != fitted:
        raise ValueError(
            f"{type(estimator).__name__}: input_features fit sırasında görülen sütunlarla aynı olmalı"
        )
    return fitted


def compute_loan_percent_income(loan_amnt, person_income):
    """Kredi tutarının yıllık gelire oranı (yuvarlamasız).

    Hem pipeline'ın ilk adımı hem de Streamlit formu (oranı ekranda göstermek için)
    BU fonksiyonu çağırır: oran tek bir yerde tanımlı, eğitim ve kullanım aynı kodu çalıştırır.
    Skaler ya da pandas Series alır.
    """
    income = pd.Series(person_income, dtype="float64") if np.ndim(person_income) else float(person_income)
    if np.any(pd.isna(income)) or np.any(np.asarray(income) <= 0):
        raise ValueError("person_income pozitif ve dolu olmalı (oran hesaplanamıyor)")
    if np.any(pd.isna(loan_amnt)):
        raise ValueError("loan_amnt dolu olmalı (oran hesaplanamıyor)")
    return loan_amnt / person_income


def _log_feature_names(transformer, input_features) -> list[str]:
    """log1p uygulanan sütunlara ``log_`` öneki: SHAP grafiğinde ölçeğin değiştiği görünür.

    Modül düzeyinde (lambda değil) tanımlı, çünkü joblib lambda'yı kaydedemez.
    """
    return [f"log_{name}" for name in input_features]


# ---------------------------------------------------------------------------
# Özel transformer 1: oran hesaplayıcı (EDA Karar 1)
# ---------------------------------------------------------------------------
class LoanPercentIncomeAdder(TransformerMixin, BaseEstimator):
    """``loan_percent_income = loan_amnt / person_income`` sütununu (yeniden) hesaplar.

    - Ham veri setindeki ``loan_percent_income`` girdide VARSA DÜŞÜRÜLÜR. O sütun 429 satırda
      yalnızca temerrütlerde görülen bir sapma içeriyor; modele girerse hedefe bağlı bir iz
      (sızıntı) öğrenilir ve uygulamada hiç oluşmayan bir sinyale güvenilir.
    - Veriden hiçbir istatistik öğrenmez (durumsuz). ``fit`` yalnızca sütun adlarını ve
      sırasını kaydeder; böylece ``transform`` çıktısının sütun sırası her zaman sabittir.
    - Neden ``FunctionTransformer`` değil? Bir sütunu hem düşürüp hem ekleyen bir adımın
      ``get_feature_names_out``'u ve sütun sırası kontrolü küçük bir sınıfta daha açık.
    """

    def fit(self, X, y=None):
        _require_dataframe(X, ["loan_amnt", "person_income"], type(self).__name__)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        # Ham oran sütunu fit girdisinde olsa bile çıktıya alınmaz.
        self.base_features_ = [c for c in X.columns if c != PERCENT_INCOME_COL]
        return self

    def transform(self, X):
        check_is_fitted(self, "base_features_")
        _require_dataframe(X, self.base_features_, type(self).__name__)
        # Sütunları fit'teki sıraya diz (ham oran sütunu bu seçimde zaten dışarıda kalır).
        out = X[self.base_features_].copy()
        out[PERCENT_INCOME_COL] = compute_loan_percent_income(out["loan_amnt"], out["person_income"])
        return out

    def get_feature_names_out(self, input_features=None):
        _check_input_features(self, input_features)
        return np.asarray(self.base_features_ + [PERCENT_INCOME_COL], dtype=object)


# ---------------------------------------------------------------------------
# Özel transformer 2: kredi notuna göre faiz medyanı
# ---------------------------------------------------------------------------
class GradeMedianImputer(TransformerMixin, BaseEstimator):
    """``loan_int_rate`` eksiklerini, aynı ``loan_grade`` grubunun TRAIN medyanıyla doldurur.

    Neden genel medyan değil? Faiz oranı kredi notuna çok bağlı (EDA: not sırasıyla korelasyon
    0,93). Genel medyanla doldurmanın ortalama hatası 2,69 puan, not medyanıyla 0,79 puan.

    Sızıntı önleme: grup medyanları yalnızca ``fit``'e verilen veriden hesaplanır ve
    ``group_medians_`` içinde saklanır. ``transform`` bu sabit değerleri kullanır; test
    verisi medyanları değiştiremez.

    Yedek (fallback): şu durumlarda train'in GENEL medyanı kullanılır:
    - ``transform``'da train'de hiç görülmemiş bir not (ör. "H") ya da eksik not gelirse,
    - bir not grubunun train'deki faiz değerlerinin hepsi eksikse (o grubun medyanı yok).
    """

    def __init__(self, value_col: str = "loan_int_rate", group_col: str = GRADE_COL):
        # sklearn kuralı: __init__ sadece parametreleri saklar, hesap yapmaz (clone/GridSearch için).
        self.value_col = value_col
        self.group_col = group_col

    def fit(self, X, y=None):
        _require_dataframe(X, [self.value_col, self.group_col], type(self).__name__)
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]

        values = pd.to_numeric(X[self.value_col], errors="raise")
        self.global_median_ = float(values.median())
        if np.isnan(self.global_median_):
            raise ValueError(f"{self.value_col} sütununun tamamı eksik; medyan öğrenilemez")

        # groupby eksik notları (NaN) kendiliğinden dışarıda bırakır. Tamamen boş bir
        # grubun medyanı NaN olur; dropna() onu sözlükten çıkarır → transform'da yedeğe düşer.
        medians = values.groupby(X[self.group_col]).median().dropna()
        self.group_medians_ = {str(grade): float(median) for grade, median in medians.items()}
        return self

    def transform(self, X):
        check_is_fitted(self, "group_medians_")
        _require_dataframe(X, list(self.feature_names_in_), type(self).__name__)
        out = X[list(self.feature_names_in_)].copy()
        out[self.value_col] = pd.to_numeric(out[self.value_col], errors="raise").astype("float64")

        missing = out[self.value_col].isna()
        if missing.any():
            grades = out.loc[missing, self.group_col].astype("string")
            # Bilinmeyen ya da eksik not → map() NaN üretir → genel medyan.
            fill = grades.map(self.group_medians_).astype("float64").fillna(self.global_median_)
            out.loc[missing, self.value_col] = fill.to_numpy()
        return out

    def get_feature_names_out(self, input_features=None):
        # Sütun eklemez/çıkarmaz: çıktı isimleri girdi isimleriyle aynı.
        return np.asarray(_check_input_features(self, input_features), dtype=object)


# ---------------------------------------------------------------------------
# Ortak kodlayıcılar
# ---------------------------------------------------------------------------
def _missing_indicator_step(use_missing_indicator: bool) -> list[tuple]:
    """Çalışma süresi eksiklik bayrağı: açıksa ``missingindicator_person_emp_length`` (True/False).

    Medyanla doldurmak "bu değer bilinmiyordu" bilgisini siler; bayrak onu ayrı bir sütunda
    korur (EDA: eksik olanlarda temerrüt %31,5, dolu olanlarda %21,5). Açık/kapalı kararı
    Aşama 4'te CV ile verilir (EDA Karar 2). Uygulamada alan zorunlu olduğu için bayrak
    kullanımda hep 0 olur (raporda sınırlılık).

    Neden ``SimpleImputer(add_indicator=True)`` değil de ayrı bir ``MissingIndicator``?
    - Doğrusal preprocessor'da imputer'dan sonra ``StandardScaler`` geliyor; ``add_indicator``
      bayrağı da ölçekler ve 0/1 yerine −0,17 / 5,9 gibi değerler çıkar. Ayrı adımda bayrak
      ölçeklenmez, katsayı ve SHAP'ta "eksikti/eksik değildi" olarak okunur.
    - ``features="all"``: eğitim verisinde (ör. bir CV katında) hiç eksik olmasa bile sütun
      yine üretilir; sütun sayısı veriye göre değişmez.
    """
    if not use_missing_indicator:
        return []
    return [("emp_missing", MissingIndicator(features="all"), [EMP_COL])]


def _emp_imputer() -> SimpleImputer:
    """Çalışma süresi eksikleri → train medyanı (çarpık dağılımda ortalamadan daha sağlam)."""
    return SimpleImputer(strategy="median")


def _grade_encoder() -> Pipeline:
    """A<B<…<G sırasını koruyan tam sayı kodu (A=0, G=6).

    Not sırası anlamlı olduğu için one-hot yerine ordinal: tek sütun, risk sırası korunur.
    Bilinmeyen not (ör. "H") ya da eksik not → NaN → train'deki medyan nota doldurulur.
    """
    return Pipeline(
        [
            (
                "encode",
                OrdinalEncoder(
                    categories=[GRADE_ORDER], handle_unknown="use_encoded_value", unknown_value=np.nan
                ),
            ),
            ("impute", SimpleImputer(strategy="median")),
        ]
    )


def _binary_encoder() -> OneHotEncoder:
    """Y/N → tek sütun ``cb_person_default_on_file_Y`` (Y=1, N=0).

    ``drop="if_binary"``: iki kategorili sütunda ikinci sütun gereksiz (biri diğerinin tersi).
    Kategoriler sabit verildiği için veriden öğrenilmez. Bilinmeyen değer → 0 (yani "N") ve
    sklearn bir uyarı yazar; formda bu alan Y/N seçimi olduğu için kullanımda oluşmaz.
    """
    return OneHotEncoder(
        categories=[["N", "Y"]], drop="if_binary", handle_unknown="ignore", sparse_output=False
    )


def _nominal_encoder() -> OneHotEncoder:
    """Sırasız kategoriler → one-hot. Kategoriler train'den öğrenilir.

    ``handle_unknown="ignore"``: train'de görülmemiş kategori hata vermez, tüm sütunları 0 olur.
    ``drop`` yok: hiçbir kategori "referans" olarak gizlenmez; isimler SHAP'ta okunaklı kalır.
    (Doğrusal modeldeki çoklu doğrusallığı LogisticRegression'ın L2 cezası tolere eder.)
    """
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def _wrap(columns: ColumnTransformer) -> Pipeline:
    """Ortak ilk iki adımı ekler; tüm adımlar pandas DataFrame döndürür (sütun isimleri korunur)."""
    pipeline = Pipeline(
        [
            ("percent_income", LoanPercentIncomeAdder()),
            ("int_rate_imputer", GradeMedianImputer()),
            ("columns", columns),
        ]
    )
    return pipeline.set_output(transform="pandas")


# ---------------------------------------------------------------------------
# İki preprocessor fabrikası
# ---------------------------------------------------------------------------
def make_linear_preprocessor(*, use_missing_indicator: bool = USE_MISSING_INDICATOR) -> Pipeline:
    """Ölçek duyarlı modeller (LogisticRegression, KNN) için ön işleme.

    - Gelir ve tutar: ``log1p`` → ``StandardScaler`` (çarpıklık giderilir, aykırı gelirler
      katsayıyı ve KNN mesafesini domine etmez).
    - Diğer sayısallar ve not kodu: ``StandardScaler`` (ortalama 0, std 1). KNN mesafe tabanlı
      olduğu için ölçeksiz bir sütun (ör. gelir) diğerlerini ezer.
    - Kategoriler: one-hot / 0-1 (ölçeklenmez).
    """
    columns = ColumnTransformer(
        transformers=[
            (
                "log_scaled",
                Pipeline(
                    [
                        ("log", FunctionTransformer(np.log1p, feature_names_out=_log_feature_names)),
                        ("scale", StandardScaler()),
                    ]
                ),
                LOG_COLS,
            ),
            ("scaled", StandardScaler(), OTHER_NUMERIC_COLS),
            ("emp", Pipeline([("impute", _emp_imputer()), ("scale", StandardScaler())]), [EMP_COL]),
            *_missing_indicator_step(use_missing_indicator),
            ("grade", Pipeline([("encode", _grade_encoder()), ("scale", StandardScaler())]), [GRADE_COL]),
            ("binary", _binary_encoder(), [BINARY_COL]),
            ("nominal", _nominal_encoder(), NOMINAL_COLS),
        ],
        remainder="drop",
        # False → isimler "scaled__person_age" değil "person_age" olur (SHAP için okunaklı).
        verbose_feature_names_out=False,
    )
    return _wrap(columns)


def make_tree_preprocessor(*, use_missing_indicator: bool = USE_MISSING_INDICATOR) -> Pipeline:
    """Ağaç modelleri (RandomForest, XGBoost) için ön işleme.

    Ağaçlar "x < eşik" sorularıyla bölünür; sonuç sütunun ölçeğinden ve monoton
    dönüşümlerden (log gibi) etkilenmez. Bu yüzden sayısallar olduğu gibi geçer;
    yalnızca eksikler doldurulur ve kategoriler sayıya çevrilir.
    """
    columns = ColumnTransformer(
        transformers=[
            ("numeric", "passthrough", LOG_COLS + OTHER_NUMERIC_COLS),
            ("emp", _emp_imputer(), [EMP_COL]),
            *_missing_indicator_step(use_missing_indicator),
            ("grade", _grade_encoder(), [GRADE_COL]),
            ("binary", _binary_encoder(), [BINARY_COL]),
            ("nominal", _nominal_encoder(), NOMINAL_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return _wrap(columns)


PREPROCESSOR_FACTORIES = {
    "linear": make_linear_preprocessor,
    "tree": make_tree_preprocessor,
}

# Modül yüklenirken basit bir tutarlılık kontrolü: her ham özellik tam bir gruba düşmeli.
_grouped = LOG_COLS + OTHER_NUMERIC_COLS + [EMP_COL, GRADE_COL, BINARY_COL] + NOMINAL_COLS
assert sorted(_grouped) == sorted(RAW_FEATURES + [PERCENT_INCOME_COL]), "Sütun grupları RAW_FEATURES ile uyuşmuyor"
