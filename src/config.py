"""Proje genelindeki sabitler: dosya yolları, rastgelelik tohumu ve veri seti bilgisi.

Neden tek bir config dosyası?
- Bir yol ya da sabit değişince tek yerden değiştirilir; notebook, eğitim betiği
  ve Streamlit uygulaması aynı değeri kullanır.

Neden pathlib ve ``__file__``?
- Yollar bu dosyanın kendi konumundan türetilir. Kod hangi klasörden
  çalıştırılırsa çalıştırılsın (repo kökü, ``notebooks/``, Streamlit Cloud)
  aynı dosyaları bulur.
- ``Path`` nesnesi ``/`` operatörüyle birleştirilir; Windows (``\\``) ve Linux
  (``/``) yol ayracı farkını pathlib kendisi halleder. Bu yüzden kodda elle
  yazılmış yol ayracı yoktur.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Tekrarlanabilirlik
# ---------------------------------------------------------------------------
# train/test ayrımı, CV katlarının karıştırılması, RandomForest/XGBoost'un
# rastgeleliği ve RandomizedSearchCV örneklemesi hep bu tohumu kullanır.
# Aynı kod + aynı veri => aynı sonuç (rapordaki sayılar yeniden üretilebilir).
RANDOM_STATE = 42

# ---------------------------------------------------------------------------
# Yollar
# ---------------------------------------------------------------------------
# Bu dosya src/config.py olduğu için bir üst klasör repo köküdür.
ROOT_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# ---------------------------------------------------------------------------
# Veri seti
# ---------------------------------------------------------------------------
KAGGLE_DATASET = "laotse/credit-risk-dataset"  # kagglehub "sahip/veri-seti" kimliği
RAW_FILE_NAME = "credit_risk_dataset.csv"
RAW_DATA_PATH = RAW_DATA_DIR / RAW_FILE_NAME

# Hedef değişken: 1 = temerrüt (kredi geri ödenmedi), 0 = sorunsuz.
TARGET = "loan_status"

# Ham CSV'de beklenen sütunlar. İndirme sonrası doğrulamada kullanılır:
# Kaggle'daki dosya bir gün değişirse eğitim sessizce yanlış veriyle
# çalışmak yerine burada açık bir hata alırız.
RAW_COLUMNS = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "loan_status",
    "loan_percent_income",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

# ---------------------------------------------------------------------------
# Model girdisi (Aşama 3, EDA Karar 1)
# ---------------------------------------------------------------------------
# Ham veri setindeki oran sütunu. Model girdisine ALINMAZ: 429 satırda yalnızca
# temerrütlerde görülen bir sapma içeriyor (hedefe bağlı iz = sızıntı riski).
# Pipeline'ın ilk adımı bu sütunu (gelirse) düşürür ve aynı adla yeniden hesaplar.
PERCENT_INCOME_COL = "loan_percent_income"

# Uygulamanın formdan alıp modele göndereceği 10 ham özellik. Eğitimde de
# pipeline tam olarak bu sütunlarla eğitilir; böylece eğitim girdisi = kullanım girdisi.
RAW_FEATURES = [
    "person_age",
    "person_income",
    "person_home_ownership",
    "person_emp_length",
    "loan_intent",
    "loan_grade",
    "loan_amnt",
    "loan_int_rate",
    "cb_person_default_on_file",
    "cb_person_cred_hist_length",
]

# Kredi notunun doğal sırası (A en düşük risk). OrdinalEncoder bu sırayı kullanır.
GRADE_ORDER = list("ABCDEFG")

# ---------------------------------------------------------------------------
# Kural tabanlı temizlik eşikleri (alan bilgisi; veriden öğrenilmez)
# ---------------------------------------------------------------------------
# Uygulamadaki form doğrulaması da aynı eşikleri kullanır: eğitimde silinen bir
# değer kullanımda da kabul edilmez.
MAX_AGE = 100           # yaş > 100 imkânsız kabul edilir
MAX_EMP_LENGTH = 60     # 60 yıldan uzun çalışma süresi imkânsız kabul edilir
MIN_WORKING_AGE = 14    # çalışma süresi > yaş − 14 ise kişi 14 yaşından önce çalışmaya başlamış olur

# ---------------------------------------------------------------------------
# Train/test ayrımı
# ---------------------------------------------------------------------------
TEST_SIZE = 0.2         # %80 train, %20 test (test sadece final değerlendirmede bir kez kullanılır)
CLEANING_LOG_PATH = REPORTS_DIR / "cleaning_log.json"

# ---------------------------------------------------------------------------
# Modelleme (Aşama 4+)
# ---------------------------------------------------------------------------
# Çapraz doğrulama: StratifiedKFold(CV_FOLDS, shuffle=True, random_state=RANDOM_STATE).
# Model seçimi, HPO ve eşik seçimi yalnızca train içindeki bu katlarla yapılır.
CV_FOLDS = 5

# Çalışma süresi eksiklik bayrağı (EDA Karar 2). Preprocessor fabrikalarının varsayılanı
# buradan okunur. Aşama 4 kararı: KAPALI. Bayraklı/bayraksız baseline CV'de ROC-AUC farkı
# 3/4 modelde pozitif ama hiçbirinde kat std'sini aşmıyor (en büyük fark +0,0010, en küçük
# std 0,0020; XGBoost'ta −0,0004). Ayrıntı: reports/missing_indicator_cv.csv, PLAN.md Karar 3.
USE_MISSING_INDICATOR = False
