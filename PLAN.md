# KrediRisk — Makine Öğrenmesi ile Kredi Temerrüt Riski Tahmini

> **Ders:** Introduction to Machine Learning — Dönem Projesi (Doç. Dr. M. Erdem İsenkul)
> **Öğrenci:** Alperen Çiftcibaşı (bireysel)
> **Son teslim:** 25 Aralık 2026, Cuma, 14.00 → **hedef: 24 Aralık akşamı teslim**
> **Teslim:** GitHub reposu (kaynak kod + Kaggle linki + rapor + README.md), e-posta ile link, **ek dosya yok**

Bu dosya projenin yol haritasıdır. Claude Code ile çalışırken aşamaları sırayla takip et; her aşamanın sonunda "Çıktılar" listesindeki dosyalar oluşmuş olmalı.

---

## 1. Problem tanımı

Bir bankaya kredi başvurusu yapan kişinin, krediyi **geri ödeyememe (temerrüt) olasılığını** başvuru bilgilerinden tahmin etmek.

- **Görev:** İkili sınıflandırma — `loan_status` (1 = temerrüt, 0 = sorunsuz)
- **Neden önemli:** Yanlış onaylanan riskli kredi (yanlış negatif) bankaya doğrudan para kaybettirir; gereksiz reddedilen iyi müşteri (yanlış pozitif) gelir kaybıdır. İki hatanın maliyeti farklı → sadece accuracy'ye bakmak yetmez.
- **Kullanıcı senaryosu:** Kredi değerlendirme uzmanı web uygulamasına başvuru bilgilerini girer, modelin verdiği temerrüt olasılığını, risk seviyesini ve bu kararı en çok etkileyen faktörleri görür.
- **Başarı ölçütü (ana metrik):** ROC-AUC (eşikten bağımsız ayırt edicilik). Yardımcı metrikler: PR-AUC, temerrüt sınıfı için Recall / Precision / F1.

## 2. Veri seti

- **Kaggle:** https://www.kaggle.com/datasets/laotse/credit-risk-dataset
- **Dosya:** `credit_risk_dataset.csv` — ~32.581 satır, 12 sütun (11 özellik + hedef)
- **Lisans:** ✅ Kaggle metadata'sından kontrol edildi: **CC0: Public Domain** → CSV repoda (`data/raw/`, 1,8 MB).
- **İndirme:** `python -m src.download_data` (içeride `kagglehub.dataset_download("laotse/credit-risk-dataset")`; Kaggle kimliği `KAGGLE_API_TOKEN` ortam değişkeninden okunur). Ayrıntılar `data/README.md`'de.

### Sütunlar ve yapılacak işlem

| Sütun | Anlamı | Tip | Ön işleme |
|---|---|---|---|
| `person_age` | Yaş | sayısal | >100 olan satırlar hatalı → çıkar |
| `person_income` | Yıllık gelir | sayısal | Çok çarpık → LogReg/KNN için `log1p` |
| `person_home_ownership` | Ev durumu (RENT/OWN/MORTGAGE/OTHER) | kategorik | One-hot |
| `person_emp_length` | Çalışma süresi (yıl) | sayısal | Eksik → medyan; >60 hatalı → çıkar; eksiklik bayrağı (`add_indicator`) **Aşama 4'te CV ile denenir** |
| `loan_intent` | Kredi amacı (EDUCATION, MEDICAL, VENTURE, PERSONAL, DEBTCONSOLIDATION, HOMEIMPROVEMENT) | kategorik | One-hot |
| `loan_grade` | Bankanın kredi notu (A en iyi … G en kötü) | sıralı | `OrdinalEncoder` (A<B<…<G) |
| `loan_amnt` | Kredi tutarı | sayısal | — |
| `loan_int_rate` | Faiz oranı (%) | sayısal | Eksik → **aynı `loan_grade` grubunun medyanı**; eksiklik bayrağı yok |
| `loan_percent_income` | Kredi tutarı / gelir | sayısal | **Ham sütun kullanılmaz.** Pipeline'ın ilk adımı `loan_amnt / person_income` olarak yeniden hesaplar; formda sorulmaz |
| `cb_person_default_on_file` | Geçmişte temerrüt kaydı (Y/N) | ikili | Y→1, N→0 |
| `cb_person_cred_hist_length` | Kredi geçmişi süresi (yıl) | sayısal | — |
| `loan_status` | **Hedef** — 1 = temerrüt | ikili | — |

### EDA'da doğrulanacak beklenen durumlar
(Rakamlar beklentidir; ilk iş gerçek değerleri kontrol edip rapora o değerleri yaz.)
- `loan_int_rate` ≈ 3.100 eksik, `person_emp_length` ≈ 900 eksik
- ≈ 165 tekrarlı (duplicate) satır
- Aykırı değerler: yaşı 120+ olan birkaç kayıt, çalışma süresi 123 yıl gibi kayıtlar, milyonlarca gelir
- Sınıf dağılımı ≈ %78 / %22 → **dengesiz**. "Herkese 0 de" diyen bir model bile ~%78 doğruluk alır (DummyClassifier ile göster)
- `loan_percent_income` ≈ `round(loan_amnt / person_income, 2)` mi? Kontrol et (eşitse uygulamada hesaplayarak üret)

✅ Gerçek değerler `notebooks/01_eda.ipynb` §12'de: eksik 3.116 / 895, tekrar 165, imkânsız değer 7 satır, sınıf oranı %78,18 / %21,82.

### EDA sonrası kararlar (16 Aralık 2026, onaylandı)

**Karar 1: `loan_percent_income` yeniden hesaplanır, ham sütun kullanılmaz.**
- Bulgu: satırların %96,9'unda ham sütun `round(loan_amnt / person_income, 2)` ile aynı. Ama 429 satırda kayıtlı oran hesaplananın ≈0,85 katı ve bu satırların **%100'ü temerrüt**. Fark > 0,05 olan **68 satır** var (hepsi temerrüt, en büyük fark 0,093). Bu satırlarda `loan_amnt` yuvarlak tutar (%81,6'sı 500'ün katı); bozuk olan oran sütunu.
- Risk: model "kayıtlı oran hesaplanandan düşükse temerrüt" izini öğrenir → test skoru şişer, uygulamada bu iz hiç oluşmaz (veri sızıntısı + eğitim/kullanım tutarsızlığı).
- Uygulama: ham sütun model girdisinden (X) çıkarılır. Pipeline'ın **ilk adımı** oranı `loan_amnt / person_income` olarak hesaplar (yuvarlamasız, öğrenen bir şey yok). Uygulama sadece `loan_amnt` ve `person_income` verir; oran tek bir yerde hesaplanır.

**Karar 2: Eksiklik bayrağı koşullu.**
- `person_emp_length`: eksik olanlarda temerrüt %31,5 (n = 895), dolu olanlarda %21,5 → fark +10,0 puan, iki oran z-testi z = 7,12, p ≈ 1·10⁻¹². Fark aynı kredi notu içinde de sürüyor (ör. A: %20,2'ye karşı %9,6). **Fark belirgin → Aşama 4 baseline CV'de bayraklı/bayraksız denenir, ROC-AUC'yi iyileştirirse tutulur.**
- `loan_int_rate`: eksik %20,7, dolu %21,9 → fark −1,3 puan, z = −1,63, p = 0,10. **Fark belirgin değil → bayrak eklenmez.**
- Sınırlılık (rapora yazılacak): uygulamada çalışma süresi zorunlu alan, bu yüzden bayrak kullanımda **hep 0** olur. Model eğitimde gördüğü "çalışma süresi bilinmiyor" sinyalini uygulamada hiç kullanmaz.

## 3. Ortam ve repo yapısı

- **Ortam:** Windows 11, Python 3.12, `C:\Python312\python.exe -m venv .venv` → `.venv\Scripts\activate` (Git Bash'te `source .venv/Scripts/activate`). Deploy hedefi Streamlit Cloud (Linux), bu yüzden kod ve bağımlılıklar her iki işletim sisteminde de çalışmalı; yollar her yerde `pathlib` ile kurulur.
- **Kütüphaneler (`requirements.txt`, uygulama + eğitim):** pandas, numpy, scikit-learn, xgboost, imbalanced-learn (SMOTE deneyi için), shap, matplotlib, seaborn, plotly, streamlit, joblib, kagglehub
- **Geliştirme araçları (`requirements-dev.txt`):** ilk satır `-r requirements.txt`, ardından pytest, ipykernel, nbconvert. Lokal kurulum tek komut: `pip install -r requirements-dev.txt`
- **Sürümler sabit (`==`)** ve sadece doğrudan kullanılan paketler yazılı; `pip freeze` kullanılmaz (Windows'a özgü alt bağımlılıklar Linux'ta kurulmaz). Eğitimde kullanılan scikit-learn sürümü ile uygulamadaki aynı olmalı, yoksa `joblib` modeli açılmayabilir.

```
credit-risk-term-project/
├── README.md
├── PLAN.md                 # bu dosya
├── CLAUDE.md               # Claude Code için kurallar
├── requirements.txt        # uygulama + eğitim paketleri (sabit sürüm)
├── requirements-dev.txt    # -r requirements.txt + pytest, ipykernel, nbconvert
├── pytest.ini              # pythonpath = . (testler "from src ..." import edebilsin)
├── .gitignore              # .venv, __pycache__, .ipynb_checkpoints, kaggle.json
├── .gitattributes          # ham CSV'nin satır sonları dönüştürülmez
├── data/
│   ├── raw/credit_risk_dataset.csv
│   └── README.md           # Kaggle linki + sütun açıklamaları
├── notebooks/
│   ├── 01_eda.ipynb        # keşifsel analiz (anlatımlı, grafikli)
│   └── 02_modeling.ipynb   # sonuçların anlatımı (src/ fonksiyonlarını çağırır)
├── src/
│   ├── __init__.py
│   ├── config.py           # yollar, RANDOM_STATE=42, sütun listeleri
│   ├── download_data.py    # Kaggle'dan indirme + doğrulama (python -m src.download_data)
│   ├── eda.py              # EDA tabloları + grafikleri (01_eda.ipynb ve Veri Keşfi sayfası kullanır)
│   ├── data.py             # yükleme + kural tabanlı temizlik + split (python -m src.data)
│   ├── preprocessing.py    # özel transformer'lar + iki preprocessor (doğrusal / ağaç)
│   ├── models.py           # 4 model + arama uzayları
│   ├── train.py            # CV, HPO, eşik seçimi, modelleri kaydetme
│   └── evaluate.py         # metrikler, grafikler, metrics.json
├── models/                 # *.joblib (tam pipeline), metrics.json, best_params.json, threshold.json
├── reports/
│   ├── figures/            # tüm png grafikler
│   ├── cleaning_log.json   # kural kural silinen satırlar + split özeti (rapora girer)
│   └── rapor.pdf
├── app/
│   ├── Home.py             # Streamlit giriş sayfası
│   ├── pages/
│   │   ├── 1_Veri_Kesfi.py
│   │   ├── 2_Model_Karsilastirma.py
│   │   └── 3_Kredi_Risk_Tahmini.py
│   └── utils.py            # model/veri yükleme (cache), ortak fonksiyonlar
└── tests/
    ├── conftest.py         # ortak fixture'lar (temiz split, form satırı)
    ├── test_data.py        # temizlik sayıları, stratified split
    ├── test_preprocessing.py  # sızıntı, NaN, tek satır, bilinmeyen kategori, joblib
    └── test_smoke.py       # model yüklenip örnek başvuruya olasılık dönüyor mu
```

**Temel prensip:** Kaydedilen her model, ön işleme dahil **tam bir `Pipeline`**. Uygulama ham form girdisini doğrudan pipeline'a verir. Böylece eğitimdeki ve uygulamadaki dönüşümler birebir aynı olur (train/serve skew olmaz).

---

## 4. Aşamalar

### Aşama 1 — Kurulum
- Repo, venv, `.gitignore`, `requirements.txt`, klasör iskeleti
- Veriyi indir, `data/raw/` altına koy, `data/README.md` yaz
- **Çıktılar:** boş iskelet + veri, ilk commit

### Aşama 2 — Keşifsel Veri Analizi (`notebooks/01_eda.ipynb`)
- `df.info()`, `describe()`, eksik değer tablosu, tekrarlı satır sayısı
- Hedef dağılımı (bar grafik + oran)
- Sayısal değişkenler: histogram + boxplot (aykırı değerler görünsün), hedefe göre karşılaştırma
- Kategorik değişkenler: her kategoride temerrüt oranı (ör. `loan_grade` A→G arttıkça temerrüt artıyor mu? `loan_intent`'e göre fark?)
- Korelasyon ısı haritası (sayısallar)
- `loan_percent_income` ile `loan_amnt/person_income` ilişkisinin kontrolü
- Her grafiğin altına 1–2 cümle Türkçe yorum (rapor için hazır metin olur)
- **Çıktılar:** `reports/figures/eda_*.png`, rapor için bulgu listesi
- **Durum:** ✅ tamamlandı. Bulgular notebook §13'te, kararlar §2 "EDA sonrası kararlar"da.

### Aşama 3 — Ön İşleme (`src/data.py`, `src/preprocessing.py`)
**3a. Kural tabanlı temizlik (split'ten önce, veriden bir şey "öğrenmez")**
- Tekrarlı satırları sil (aynı satır hem train'e hem test'e düşmesin)
- `person_age > 100` ve `person_emp_length > 60` satırlarını sil; ayrıca `person_emp_length > person_age - 14` gibi mantıksız kayıtları kontrol et (EDA: ek satır yakalamıyor)
- Silinen satır sayılarını kaydet (rapora yazılacak). EDA'ya göre beklenen: 165 + 7 → 32.409 satır kalır
- Model girdisi (X) = uygulamanın formdan aldığı 10 ham özellik. Ham `loan_percent_income` X'e **girmez** (Karar 1); özellik listesi `src/config.py`'de

**3b. Train/test ayrımı**
- `train_test_split(test_size=0.2, stratify=y, random_state=42)`
- Test seti **sadece en sonda bir kez** kullanılır. Model seçimi, HPO ve eşik seçimi train içindeki CV ile yapılır.

**3c. Pipeline içi dönüşümler (yalnızca train'e fit edilir)**
- **İlk adım:** `LoanPercentIncomeAdder` (küçük transformer): ham `loan_percent_income` girdide varsa düşürür, `loan_amnt / person_income` olarak yeniden hesaplar (yuvarlamasız). Durumsuzdur, veriden bir şey öğrenmez. Uygulama da oranı ekranda göstermek için aynı fonksiyonu (`compute_loan_percent_income`) çağırır (Karar 1).
- `GradeMedianImputer` (özel transformer): `loan_int_rate` eksiklerini train'deki aynı `loan_grade` grubunun medyanıyla doldurur. Faiz oranı nota bağlı olduğu için genel medyandan daha doğru (EDA: hata 0,79 puana karşı genel medyanda 2,69). Görülmemiş/eksik not ya da train'de tamamen boş not grubu → genel medyan. Eksiklik bayrağı yok.
- Özel transformer'lar `src/preprocessing.py`'de (joblib modeli Streamlit'te açabilsin), ikisi de `get_feature_names_out` destekler. Çıktı sütun sırası fit'teki sıraya sabitlenir.
- `person_emp_length` → `SimpleImputer(strategy="median")`. Bayrak ayrı bir `MissingIndicator(features="all")` adımıyla eklenir (`add_indicator` yerine: doğrusal preprocessor'da bayrak ölçeklenmesin, 0/1 kalsın; eğitim katında hiç eksik olmasa da sütun üretilsin). Preprocessor fonksiyonlarına `emp_missing_indicator: bool` parametresiyle verilir; açık/kapalı kararı Aşama 4'te (Karar 2)
- `cb_person_default_on_file` → 0/1
- `loan_grade` → `OrdinalEncoder(categories=[["A","B","C","D","E","F","G"]])`
- `person_home_ownership`, `loan_intent` → `OneHotEncoder(handle_unknown="ignore")`
- Ölçek duyarlı modeller (LogReg, KNN) için: `person_income` ve `loan_amnt` → `log1p`, sonra tüm sayısallara `StandardScaler`
- Ağaç modelleri (RF, XGBoost) için ölçekleme gerekmez. İki ayrı preprocessor fonksiyonu yaz: `make_linear_preprocessor()`, `make_tree_preprocessor()`
- **Çıktılar:** `preprocessing.py`, dönüşüm sonrası özellik isimleri (`get_feature_names_out`)
- **Durum:** ✅ tamamlandı. `python -m src.data` → `reports/cleaning_log.json` (32.581 → 32.409 satır; 165 tekrar + 5 yaş + 2 çalışma süresi; yaş − 14 kuralı ek satır yakalamadı). Train 25.927 / test 6.482, temerrüt oranı %21,87 / %21,88. Her iki preprocessor 19 sütun üretir (bayrakla 20). Testler: `tests/test_data.py`, `tests/test_preprocessing.py`.

### Aşama 4 — Modeller (`src/models.py`)
Dört farklı öğrenme yaklaşımı + taban çizgisi:

| Model | Yaklaşım | Neden |
|---|---|---|
| `DummyClassifier(strategy="most_frequent")` | Taban çizgisi | Accuracy tuzağını göstermek |
| `LogisticRegression` | Doğrusal model | Yorumlanabilir, hızlı, güçlü baseline |
| `KNeighborsClassifier` | Örnek tabanlı | Derste görülen yöntem; ölçeklemenin önemini gösterir |
| `RandomForestClassifier` | Bagging topluluğu | Doğrusal olmayan ilişkiler, özellik önemleri |
| `XGBClassifier` | Boosting topluluğu | Tablo verisinde genelde en güçlü |

- **Dengesizlik:** Varsayılan çözüm sınıf ağırlıkları: LogReg/RF'de `class_weight="balanced"`, XGBoost'ta `scale_pos_weight = negatif/pozitif`. KNN'de ağırlık yok, eşik ayarıyla telafi edilir.
- **Ek deney (opsiyonel, +puan):** `imblearn.pipeline.Pipeline` ile SMOTE. Yalnızca eğitim katlarına uygulanır; sonucu class_weight ile karşılaştır.
- **Baseline adımı:** Her modeli varsayılan parametrelerle `StratifiedKFold(5)` CV'de çalıştır. Bu tablo, "HPO öncesi" sütunu olur.
- **Eksiklik bayrağı deneyi (Karar 2):** Baseline CV'yi `person_emp_length` bayrağı açık ve kapalı olarak, aynı katlarla tekrarla. Bayrak ROC-AUC'yi iyileştirirse tut, iyileştirmezse çıkar. Kat bazındaki farkları da raporla (iyileşme gürültü düzeyinde mi?). Karar yalnızca train CV ile verilir, test setine bakılmaz.
- **Çıktılar:** baseline CV tablosu (ortalama ± std), bayraklı/bayraksız karşılaştırma tablosu

### Aşama 5 — Hiperparametre Optimizasyonu (`src/train.py`)
- CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Skorlama: `scoring={"roc_auc", "average_precision", "f1", "recall"}`, `refit="roc_auc"`
- Paralellik: estimator'da `n_jobs=1`, arama nesnesinde `n_jobs=-1` (çekirdekler çakışmasın)

| Model | Yöntem | Arama uzayı |
|---|---|---|
| LogReg | `GridSearchCV` | `C`: [0.001, 0.01, 0.1, 1, 10, 100]; `penalty`: [l1, l2] (`solver="liblinear"`); `class_weight`: [None, balanced] |
| KNN | `GridSearchCV` | `n_neighbors`: [3, 5, 7, 11, 15, 21, 31]; `weights`: [uniform, distance]; `p`: [1, 2] |
| RF | `RandomizedSearchCV` (n_iter=40) | `n_estimators`: [200, 300, 500]; `max_depth`: [None, 10, 15, 20, 30]; `min_samples_split`: [2, 5, 10]; `min_samples_leaf`: [1, 2, 4]; `max_features`: [sqrt, log2, 0.5]; `class_weight`: [None, balanced, balanced_subsample] |
| XGBoost | `RandomizedSearchCV` (n_iter=50) | `n_estimators`: 200–1000; `learning_rate`: loguniform(0.01, 0.3); `max_depth`: 3–10; `subsample`: 0.6–1.0; `colsample_bytree`: 0.6–1.0; `min_child_weight`: 1–10; `gamma`: 0–5; `reg_lambda`: 0.5–5; `scale_pos_weight`: [1, neg/pos]; `tree_method="hist"` |

- Opsiyonel bonus: XGBoost için Optuna ile aynı bütçede arama yapıp RandomizedSearch ile karşılaştır.
- **Eşik seçimi:** En iyi parametrelerle train üzerinde `cross_val_predict(method="predict_proba")` ile out-of-fold olasılıklar al. F1'i (ya da recall'u daha önemseyen F2'yi) maksimize eden eşiği seç. Eşik **test setinde seçilmez**.
- Her final pipeline'ı tüm train verisiyle yeniden eğit ve `models/<model>.joblib` olarak kaydet (`compress=3`). **RF dosyası 50 MB'ı geçerse** `max_depth` sınırla veya `n_estimators` düşür (GitHub ve Streamlit Cloud sınırları).
- **Çıktılar:** `models/*.joblib`, `models/best_params.json`, `models/threshold.json`, `models/cv_results.csv`, HPO öncesi/sonrası tablosu

### Aşama 6 — Değerlendirme ve Karşılaştırma (`src/evaluate.py`, `notebooks/02_modeling.ipynb`)
Test seti üzerinde, her model için:
- **Tablo:** Accuracy, Precision, Recall, F1 (temerrüt sınıfı), ROC-AUC, PR-AUC, eğitim süresi, tek tahmin süresi. Hem 0.5 eşiğiyle hem seçilen eşikle.
- **Grafikler:** tüm modellerin ROC eğrileri tek grafikte, PR eğrileri tek grafikte, her model için confusion matrix, HPO öncesi/sonrası bar grafik, CV skorlarının boxplot'u (model kararlılığı)
- **Açıklanabilirlik (en iyi model):** özellik önemleri (RF/XGB), permutation importance, SHAP özet grafiği (beeswarm)
- **Analiz soruları (rapora yazılacak):**
  - Hangi model en iyi, fark anlamlı mı? (CV std'lerine bak)
  - Neden boosting/bagging doğrusal modelden iyi? (doğrusal olmayan etkileşimler)
  - Eşik 0.5 yerine seçilen eşikle recall/precision nasıl değişti, banka açısından anlamı ne?
  - En etkili özellikler hangileri, EDA bulgularıyla tutarlı mı?
  - Opsiyonel ablation: `loan_grade` ve `loan_int_rate` (bankanın kendi risk değerlendirmesi) çıkarılınca performans ne kadar düşüyor?
- **Model seçimi** CV ROC-AUC'ye göre yapılır, test sonucu sadece raporlanır.
- **Çıktılar:** `models/metrics.json`, `reports/figures/*.png`

### Aşama 7 — Streamlit Web Uygulaması (`app/`) — 20 puan
Uygulama **eğitim yapmaz**; `models/` altındaki dosyaları `@st.cache_resource`, veriyi `@st.cache_data` ile yükler. Yollar `pathlib` ile repo köküne göre kurulur (Streamlit Cloud'da da çalışsın). Arayüz Türkçe olacak.
- **joblib uyarısı:** kaydedilen pipeline özel sınıflara `src.preprocessing...` adresiyle başvurur. `streamlit run app/Home.py` yalnızca `app/` klasörünü `sys.path`'e koyar; bu yüzden `app/utils.py` repo kökünü (`Path(__file__).resolve().parents[1]`) `sys.path`'e eklemeli, yoksa `joblib.load` "No module named 'src'" hatası verir.

1. **Ana Sayfa (`Home.py`):** proje özeti, problem, veri seti linki, en iyi modelin skoru (metric kartları), kullanım rehberi
2. **Veri Keşfi:** interaktif plotly grafikleri. Değişken seçilip hedefe göre dağılım, kategorilere göre temerrüt oranı, filtreler (yaş aralığı, kredi amacı)
3. **Model Karşılaştırma:** metrik tablosu (en iyiler vurgulu), ROC/PR eğrileri, confusion matrix seçici, HPO öncesi/sonrası, en iyi parametreler
4. **Kredi Risk Tahmini (ana demo):**
   - `st.form` ile başvuru formu: yaş, gelir, ev durumu, çalışma süresi, kredi amacı, kredi notu, tutar, faiz, geçmiş temerrüt, kredi geçmişi süresi
   - `loan_percent_income` formda sorulmaz. Model girdisine sadece `loan_amnt` ve `person_income` gider, oranı pipeline'ın ilk adımı hesaplar. Ekranda gösterilen oran da aynı fonksiyondan gelir (Karar 1)
   - Çalışma süresi zorunlu alan, bu yüzden eksiklik bayrağı (tutulursa) uygulamada hep 0 olur (Karar 2, raporda sınırlılık)
   - Doğrulama: yaş 18–100, çalışma süresi 0–60 ve yaştan makul, gelir > 0; hatalı girişte açık uyarı
   - Sonuç: temerrüt olasılığı (plotly gauge), risk seviyesi (Düşük/Orta/Yüksek renkli), seçilen eşiğe göre "Onay önerilir / Riskli" kararı
   - **Dört modelin tahmini yan yana**: aynı başvuruya her model ne diyor
   - **"Neden?" bölümü:** en iyi model için SHAP waterfall (bu başvuruda riski artıran/azaltan faktörler)
   - Hazır örnek profiller ("düşük riskli öğrenci", "yüksek riskli başvuru" gibi butonlar), demoda hızlı gösterim için
5. **(Opsiyonel) Toplu tahmin:** CSV yükle → olasılıklar eklenmiş CSV indir

- **Deploy (önerilir):** Streamlit Community Cloud (repo public, giriş dosyası `app/Home.py`). Canlı link README'nin en üstünde olsun. Yedek olarak README'ye ekran görüntüleri ve kısa bir GIF ekle.
- **Çıktılar:** çalışan uygulama (lokal + canlı link), `reports/figures/app_*.png` ekran görüntüleri

### Aşama 8 — README ve Rapor
**README.md:**
- Proje adı, ad-soyad, öğrenci no, ders adı
- 🔗 Canlı demo linki · 🔗 Kaggle veri seti linki
- Kısa problem tanımı, sonuç tablosu (test metrikleri), 2–3 ekran görüntüsü
- Kurulum: `pip install -r requirements-dev.txt` (sadece uygulamayı çalıştırmak için `requirements.txt` yeterli) → `python -m src.train` → `streamlit run app/Home.py`
- Proje yapısı, kullanılan yöntemler (madde madde)
- **Yapay zeka araçları beyanı:** "Geliştirmede Claude / Claude Code kullanıldı; yöntem seçimleri ve kodun mantığı öğrenci tarafından anlaşılmış ve doğrulanmıştır."

**Rapor (`reports/rapor.pdf`):** başlıklar:
1. Özet
2. Giriş ve problem tanımı
3. Veri seti (kaynak, değişken tablosu, temel istatistikler)
4. Keşifsel veri analizi (önemli bulgular + grafikler)
5. Veri ön işleme (temizlik, eksik değer, kodlama, ölçekleme, sızıntı önlemleri, silinen satır sayıları)
6. Yöntemler (4 algoritmanın kısa teorisi + neden seçildi)
7. Hiperparametre optimizasyonu (arama uzayları, CV düzeni, en iyi parametreler, öncesi/sonrası)
8. Sonuçlar ve karşılaştırma (tablo, ROC/PR, confusion matrix, eşik analizi, SHAP)
9. Web uygulaması (mimari, sayfalar, ekran görüntüleri)
10. Tartışma ve sınırlılıklar (veri kaynağının belirsizliği, dengesizlik, genellenebilirlik, olası iyileştirmeler). EDA'dan gelen maddeler:
    - Simüle veri izleri: A/B notunda hiç geçmiş temerrüt kaydı yok; `loan_percent_income` sütunu 429 satırda yalnızca temerrütlerde görülen sistematik sapma içeriyor (ham sütun kullanılmadı, Karar 1)
    - Eksiklik bayrağı tutulursa: uygulamada çalışma süresi zorunlu olduğu için bayrak hep 0; model eğitimde öğrendiği "bilinmiyor" sinyalini kullanımda hiç görmez (Karar 2)
11. Sonuç
12. Kaynakça (veri seti, scikit-learn, XGBoost, SHAP vb.)

Rapor metnini Claude ile sohbette birlikte yazıp PDF'e dönüştürebilirsin. Notebook'lardaki yorumlar ham metin olarak kullanılır.

---

## 5. Takvim

| Gün | Tarih | İş | Bitince elde olan |
|---|---|---|---|
| 1 | 16 Ara Çar (akşam) | Aşama 1: kurulum + veri | Repo iskeleti, ilk commit |
| 2 | 17 Ara Per | Aşama 2: EDA | `01_eda.ipynb`, EDA grafikleri |
| 3 | 18 Ara Cum | Aşama 3–4: temizlik, pipeline, baseline CV | Baseline tablosu |
| 4 | 19 Ara Cmt | Aşama 5: HPO + eşik + model kaydı | `models/*.joblib` |
| 5 | 20 Ara Paz | Aşama 6: test değerlendirmesi, grafikler, SHAP | `metrics.json`, figürler |
| 6 | 21 Ara Pzt | Aşama 7: Tahmin sayfası | Çalışan demo |
| 7 | 22 Ara Sal | Aşama 7: diğer sayfalar + deploy | Canlı link |
| 8 | 23 Ara Çar | Aşama 8: README + rapor | `rapor.pdf`, README |
| 9 | 24 Ara Per | Tampon, hakimiyet provası, son kontrol, **e-posta** | Teslim edildi |
| — | 25 Ara Cum 14.00 | Son teslim (final sınavı öncesi) | — |

Geride kalırsan kesilecekler (öncelik sırasıyla): toplu tahmin sayfası → SMOTE deneyi → Optuna bonusu → ablation. **Kesilmeyecekler:** 4 model + HPO + karşılaştırma + tahmin sayfası + README + rapor.

## 6. Değerlendirme kriterlerinin karşılanması

| Kriter | Puan | Projede nerede |
|---|---|---|
| Problem tanımı ve veri seti seçimi | 10 | README + Rapor §2–3; maliyet asimetrisi, kullanıcı senaryosu |
| Veri ön işleme | 10 | Duplicate/aykırı temizliği, gruplu medyan imputation, kodlama, log + ölçekleme, sızıntısız pipeline |
| Model geliştirme | 20 | Dummy + 4 model (doğrusal, örnek tabanlı, bagging, boosting), dengesizlik yönetimi |
| Hiperparametre optimizasyonu | 10 | Grid + Randomized search, 5-kat stratified CV, öncesi/sonrası tablosu, eşik optimizasyonu |
| Model değerlendirme ve karşılaştırma | 15 | 6+ metrik, ROC/PR, confusion matrix, CV kararlılığı, SHAP, yorumlar |
| Web uygulaması ve arayüz | 20 | 4 sayfalı Streamlit, form doğrulama, 4 modelin yan yana tahmini, SHAP açıklaması, canlı deploy |
| Teknik hakimiyet | 15 | §7'deki soruların hepsine kendi cümlelerinle cevap verebilmek |

## 7. Teknik hakimiyet: kendine sor, cevapla

Teslimden önce her birini sesli, kendi cümlelerinle açıklayabiliyor olmalısın.

1. **Neden accuracy ana metrik değil?** Sınıflar ~%78/%22. Hep "ödeyecek" diyen model %78 alır ama hiç riskli müşteri yakalamaz. ROC-AUC sıralama kalitesini, PR-AUC/recall azınlık sınıfı başarısını ölçer.
2. **Veri sızıntısını nasıl önledin?** Medyan, ölçek, one-hot gibi öğrenilen her şey Pipeline içinde ve sadece eğitim katlarına fit ediliyor. Test seti en sona kadar dokunulmadı. Eşik de test'te değil, OOF tahminlerinde seçildi.
3. **Aykırı satırları split'ten önce silmek sızıntı değil mi?** Değil. Bu kurallar (yaş > 100 imkânsız) veriden öğrenilmiyor, alan bilgisinden geliyor. Medyan gibi istatistikler ise yalnızca train'den hesaplanıyor.
4. **`loan_int_rate` eksiklerini neden nota göre doldurdun?** Faiz oranı kredi notuna bağlı belirleniyor. Genel medyan, A notlu ile G notlu krediyi aynı faize çeker.
5. **`class_weight="balanced"` ne yapar?** Azınlık sınıfındaki hatalara, sınıf frekansıyla ters orantılı daha büyük ceza verir. SMOTE ise sentetik azınlık örneği üretir ve sadece eğitim katlarına uygulanmalıdır.
6. **KNN ve LogReg neden ölçekleme ister, ağaçlar neden istemez?** KNN mesafe hesaplar; gelir (on binler) yaşı (onlar) ezer. LogReg'de düzenlileştirme katsayıları ölçeğe duyarlıdır. Ağaçlar tek bir özelliğin eşiğiyle böldüğü için ölçekten etkilenmez.
7. **Hiperparametreler:** LogReg `C` (küçük C = güçlü düzenlileştirme), KNN `k` (küçük k = aşırı öğrenme), RF `max_depth`/`min_samples_leaf`/`max_features`, XGBoost `learning_rate` × `n_estimators` dengesi, `subsample`/`colsample_bytree` (rastgelelik ile genelleme).
8. **Grid vs Randomized search farkı?** Grid her kombinasyonu dener (küçük uzaylar). Randomized sabit bütçeyle rastgele örnekler (büyük uzaylarda daha verimli).
9. **Neden Stratified K-Fold?** Her katta sınıf oranı korunur; dengesiz veride katlar arası adil karşılaştırma sağlar.
10. **Bagging ile boosting farkı?** RF ağaçları bağımsız, paralel eğitir ve varyansı düşürür. XGBoost ağaçları sırayla, önceki hataları düzeltecek şekilde eğitir ve yanlılığı düşürür.
11. **Eşiği neden değiştirdin?** 0.5 eşiği dengesiz veride azınlığı az yakalar. Bankada riskli krediyi kaçırmak daha pahalı olduğu için recall'u artıran eşik seçildi. Precision–recall ödünleşimini göster.
12. **SHAP waterfall ne anlatıyor?** Bu başvuru için her özelliğin, ortalama tahminden bu kişinin tahminine olan katkısını gösterir.
13. **`loan_percent_income` neden formda yok, neden ham sütunu kullanmadın?** Tutar ve gelirden türetiliyor; kullanıcıdan istemek tutarsız girişe yol açar. Ayrıca veri setindeki ham sütun 429 satırda hesaplananın ≈0,85 katı ve bu satırların hepsi temerrüt. Bu, hedefe bağlı bir iz (sızıntı): model bunu öğrenirse test skoru şişer ama uygulamada bu iz hiç oluşmaz. Bu yüzden oran pipeline'ın ilk adımında `loan_amnt / person_income` olarak hesaplanıyor; eğitimde ve uygulamada aynı kod.
14. **Uygulama modeli nasıl kullanıyor?** Eğitimde kaydedilen tam pipeline (`joblib`) yükleniyor, form DataFrame'e çevrilip `predict_proba` çağrılıyor. Ön işleme pipeline'ın içinde olduğu için eğitimle birebir aynı.
15. **Eksiklik bayrağı (`add_indicator`) nedir, neden sadece çalışma süresinde denedin?** Medyanla doldurmak "bu değer bilinmiyordu" bilgisini siler; bayrak bunu ayrı bir 0/1 sütunda korur. Çalışma süresi eksik olanlarda temerrüt %31,5, dolu olanlarda %21,5 (p ≈ 10⁻¹²), yani eksiklik bilgi taşıyor. Faiz oranında fark anlamlı değil (p = 0,10). Bayrağın tutulup tutulmayacağına train CV'deki ROC-AUC karar verir. Uygulamada alan zorunlu olduğu için bayrak hep 0.

## 8. Riskler ve önlemler

| Risk | Önlem |
|---|---|
| Final haftası, zaman darlığı | 24 Ara tampon günü; kesilecekler listesi (§5) |
| RF modeli çok büyük (>100 MB GitHub limiti) | `compress=3`, `max_depth` sınırı, boyutu kontrol et |
| scikit-learn sürüm uyuşmazlığı → model açılmaz | `requirements.txt`'te sürümleri sabitle |
| SHAP kurulum/uyumluluk sorunu | Yedek: permutation importance + özellik önemi grafiği |
| Streamlit Cloud deploy başarısız | README'de ekran görüntüleri + GIF; lokal çalıştırma talimatı |
| Veri kaynağı belirsiz / simüle olabilir | Raporda "Sınırlılıklar" bölümünde açıkça belirt |
| Hedefe bağlı veri izi (`loan_percent_income`, 429 satır) | Ham sütun kullanılmaz, oran pipeline içinde yeniden hesaplanır (Karar 1) |

## 9. Teslim kontrol listesi

- [ ] Repo **public** ve linkten açılıyor (gizli pencerede dene)
- [ ] README: ad-soyad, öğrenci no, Kaggle linki, canlı demo linki, kurulum adımları
- [ ] `reports/rapor.pdf` repoda
- [ ] Temiz bir ortamda `pip install -r requirements.txt` → `streamlit run app/Home.py` çalışıyor
- [ ] `python -m src.train` modelleri baştan üretebiliyor
- [ ] Notebook'lar çıktılarıyla kaydedilmiş (hocanın çalıştırmadan görebilmesi için)
- [ ] `.venv`, büyük gereksiz dosyalar commit edilmemiş
- [ ] E-posta gönderildi (ek dosya **yok**)

### E-posta şablonu
**Kime:** eisenkul@iuc.edu.tr
**Konu:** Introduction to Machine Learning Dönem Projesi – KrediRisk – Alperen Çiftcibaşı

> Sayın Doç. Dr. M. Erdem İsenkul,
>
> Introduction to Machine Learning dersi dönem projemin bilgileri aşağıdadır.
>
> **Proje adı:** KrediRisk – Makine Öğrenmesi ile Kredi Temerrüt Riski Tahmini
> **Grup üyesi:** Alperen Çiftcibaşı – [Öğrenci Numarası] (bireysel)
> **GitHub reposu:** https://github.com/alperenCiftcibasi/[repo-adı]
> **Canlı uygulama:** [Streamlit linki]
>
> Kaynak kodlar, Kaggle veri seti bağlantısı, proje raporu ve README.md dosyası repoda bulunmaktadır.
>
> Saygılarımla,
> Alperen Çiftcibaşı
