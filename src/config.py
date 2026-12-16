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
