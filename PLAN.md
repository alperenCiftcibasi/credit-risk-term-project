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
| `person_emp_length` | Çalışma süresi (yıl) | sayısal | Eksik → medyan; >60 hatalı → çıkar; eksiklik bayrağı Aşama 4'te denendi, **kaldırıldı** (Karar 3) |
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
- **Sonuç (Aşama 4):** bayrak ROC-AUC'yi hiçbir modelde kat std'sinin üstünde iyileştirmedi → kaldırıldı (bkz. Aşama 4, Karar 3). Yukarıdaki sınırlılık bu yüzden geçerli değil.

## 3. Ortam ve repo yapısı

- **Ortam:** Windows 11, Python 3.12, `C:\Python312\python.exe -m venv .venv` → `.venv\Scripts\activate` (Git Bash'te `source .venv/Scripts/activate`). Deploy hedefi Streamlit Cloud (Linux), bu yüzden kod ve bağımlılıklar her iki işletim sisteminde de çalışmalı; yollar her yerde `pathlib` ile kurulur.
- **Kütüphaneler (`requirements.txt`, uygulama + eğitim):** pandas, numpy, scikit-learn, scipy (HPO dağılımları), xgboost, imbalanced-learn (SMOTE deneyi için), shap, matplotlib, seaborn, plotly, streamlit, joblib, kagglehub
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
│   ├── models.py           # 4 model + Dummy, dengeleme yöntemleri, CV düzeni (+ Aşama 5'te arama uzayları)
│   ├── baseline.py         # Aşama 4 deneyleri: baseline CV, bayrak, dengesizlik (python -m src.baseline)
│   ├── train.py            # HPO, OOF eşik seçimi, modelleri kaydetme (python -m src.train)
│   ├── hpo_report.py       # Aşama 5 tabloları + grafikleri (python -m src.hpo_report)
│   ├── calibration.py      # Karar 5: Platt kalibrasyonu + eşik dönüşümü (python -m src.calibration)
│   ├── explain.py          # özellik etiketleri, gain önemi, SHAP (tek başvuru: explain_row)
│   └── evaluate.py         # metrikler, grafikler, metrics.json
├── models/                 # *.joblib (kalibre tam pipeline), metrics.json, best_params.json, threshold.json
├── reports/
│   ├── figures/            # tüm png grafikler
│   ├── cleaning_log.json   # kural kural silinen satırlar + split özeti (rapora girer)
│   ├── baseline_cv.csv     # Aşama 4 tabloları (+ *_folds.csv, missing_indicator_cv, overfitting_cv, imbalance_cv)
│   ├── hpo/                # Aşama 5: <model>_cv_results.csv, hpo_comparison.csv, top10.md, oof_probabilities.csv
│   ├── logs/hpo.log        # HPO ilerleme günlüğü
│   ├── evaluation/         # Aşama 6: test metrikleri, bootstrap, kalibrasyon, önem, hata analizi tabloları
│   ├── rapor_notlari.md    # rapora geçecek sayılar ve analiz soruları (Aşama 2–6)
│   └── rapor.pdf
├── app/
│   ├── Home.py             # giriş dosyası (Streamlit Cloud da bunu çalıştırır): yalnızca yönlendirici,
│   │                       #   st.set_page_config + st.navigation (Türkçe sayfa başlıkları) + pg.run()
│   ├── app_pages/          # sayfalar (bilerek "pages/" değil: o ad Streamlit'in eski otomatik keşfine ayrılmış)
│   │   ├── ana_sayfa.py            # "Ana Sayfa"
│   │   ├── veri_kesfi.py           # "Veri Keşfi"
│   │   ├── model_karsilastirma.py  # "Model Karşılaştırma"
│   │   └── kredi_risk_tahmini.py   # "Kredi Risk Tahmini"
│   └── utils.py            # model/veri yükleme (cache), doğrulama, risk bantları, hazır profiller, grafikler
└── tests/
    ├── conftest.py         # ortak fixture'lar (temiz split, form satırı)
    ├── test_data.py        # temizlik sayıları, stratified split
    ├── test_preprocessing.py  # sızıntı, NaN, tek satır, bilinmeyen kategori, joblib
    ├── test_models.py      # model pipeline'ları, SMOTE yalnızca fit'te, sınıf ağırlıkları, CV katları
    ├── test_train.py       # arama bütçeleri/uzayları, cv_results tablosu, eşik hesabı
    ├── test_evaluate.py    # test metrikleri, eşleşik bootstrap, ablation pipeline'ı, metrics.json
    ├── test_calibration.py # Karar 5: eşik dönüşümünde kararlar aynı, ROC-AUC aynı, tek temel model
    ├── test_explain.py     # Türkçe özellik etiketleri, SHAP toplanabilirliği (tek başvuru)
    ├── test_smoke.py       # model yüklenip örnek başvuruya olasılık dönüyor mu
    └── test_app.py         # Streamlit AppTest: gezinme, profiller, doğrulama, not → faiz; utils mantığı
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
- `person_emp_length` → `SimpleImputer(strategy="median")`. Bayrak ayrı bir `MissingIndicator(features="all")` adımıyla eklenir (`add_indicator` yerine: doğrusal preprocessor'da bayrak ölçeklenmesin, 0/1 kalsın; eğitim katında hiç eksik olmasa da sütun üretilsin). Preprocessor fonksiyonlarına `use_missing_indicator: bool` parametresiyle verilir; varsayılanı `src/config.py`'deki `USE_MISSING_INDICATOR` (Aşama 4 kararı: `False`, Karar 3)
- `cb_person_default_on_file` → 0/1
- `loan_grade` → `OrdinalEncoder(categories=[["A","B","C","D","E","F","G"]])`
- `person_home_ownership`, `loan_intent` → `OneHotEncoder(handle_unknown="ignore")`
- Ölçek duyarlı modeller (LogReg, KNN) için: `person_income` ve `loan_amnt` → `log1p`, sonra tüm sayısallara `StandardScaler`
- Ağaç modelleri (RF, XGBoost) için ölçekleme gerekmez. İki ayrı preprocessor fonksiyonu yaz: `make_linear_preprocessor()`, `make_tree_preprocessor()`
- **Çıktılar:** `preprocessing.py`, dönüşüm sonrası özellik isimleri (`get_feature_names_out`)
- **Durum:** ✅ tamamlandı. `python -m src.data` → `reports/cleaning_log.json` (32.581 → 32.409 satır; 165 tekrar + 5 yaş + 2 çalışma süresi; yaş − 14 kuralı ek satır yakalamadı). Train 25.927 / test 6.482, temerrüt oranı %21,87 / %21,88. Her iki preprocessor 19 sütun üretir (bayrakla 20). Testler: `tests/test_data.py`, `tests/test_preprocessing.py`.

### Aşama 4 — Modeller (`src/models.py`, `src/baseline.py`)
Dört farklı öğrenme yaklaşımı + taban çizgisi:

| Model | Yaklaşım | Neden |
|---|---|---|
| `DummyClassifier(strategy="most_frequent")` | Taban çizgisi | Accuracy tuzağını göstermek |
| `LogisticRegression` | Doğrusal model | Yorumlanabilir, hızlı, güçlü baseline |
| `KNeighborsClassifier` | Örnek tabanlı | Derste görülen yöntem; ölçeklemenin önemini gösterir |
| `RandomForestClassifier` | Bagging topluluğu | Doğrusal olmayan ilişkiler, özellik önemleri |
| `XGBClassifier` | Boosting topluluğu | Tablo verisinde genelde en güçlü |

- **Dengesizlik:** Varsayılan çözüm sınıf ağırlıkları: LogReg/RF'de `class_weight="balanced"`, XGBoost'ta `scale_pos_weight = negatif/pozitif`. KNN'de ağırlık yok, eşik ayarıyla telafi edilir. Aşama 4 deneyi bu varsayılanı destekledi (Karar 4); Aşama 5'ten itibaren geçerli. Baseline ise dengelemesiz çalışır.
- **Dengesizlik deneyi (yapıldı):** LogReg ve XGBoost için, diğer parametreler varsayılanda: (a) dengeleme yok, (b) sınıf ağırlığı, (c) SMOTE (`imblearn.pipeline.Pipeline`, yalnızca eğitim katlarında). XGBoost+SMOTE kolunda SMOTE'tan önce `StandardScaler` var: SMOTE komşuları mesafeyle bulur, ağaç preprocessor'ı ölçeksiz; ağaçlar ölçeklemeden etkilenmez.
- **Baseline adımı:** Her model kütüphane varsayılanlarıyla (yalnızca `random_state=42` ve model içi `n_jobs=1`; `class_weight` yok). `StratifiedKFold(5, shuffle=True, random_state=42)` + `cross_validate(return_train_score=True, n_jobs=-1)`. Metrikler: ROC-AUC, PR-AUC, F1, recall, precision, accuracy (eşik 0,5) ve fit süresi. Bu tablo "HPO öncesi" sütunu olur. Komut: `python -m src.baseline`.
- **Pipeline yapısı:** düz (`percent_income → int_rate_imputer → columns → [smote] → model`), çünkü imblearn iç içe `Pipeline`'ı ara adım olarak kabul etmez. SMOTE'suz pipeline'da `pipe[:-1]` preprocessor'dır (SHAP için sütun isimleri buradan).
- **Eksiklik bayrağı deneyi (Karar 2):** Baseline CV'yi `person_emp_length` bayrağı açık ve kapalı olarak, aynı katlarla tekrarla. Bayrak ROC-AUC'yi iyileştirirse tut, iyileştirmezse çıkar. Kat bazındaki farkları da raporla (iyileşme gürültü düzeyinde mi?). Karar yalnızca train CV ile verilir, test setine bakılmaz. → Sonuç: Karar 3.
- **Çıktılar:** `reports/baseline_cv.csv` (+ kat bazında `baseline_cv_folds.csv`), `reports/missing_indicator_cv.csv`, `reports/overfitting_cv.csv`, `reports/imbalance_cv.csv` (+ `imbalance_cv_folds.csv`), `reports/baseline_summary.json`, `reports/figures/baseline_cv_boxplot.png`
- **Durum:** ✅ tamamlandı. Testler: `tests/test_models.py`.

#### Aşama 4 kararları (17 Aralık 2026)

**Baseline sonuçları** (doğrulama katları, ortalama ± std, bayrak kapalı):

| Model | ROC-AUC | PR-AUC | Recall | Precision | Train ROC-AUC |
|---|---|---|---|---|---|
| Dummy | 0,500 ± 0,000 | 0,219 | 0,000 | 0,000 | 0,500 |
| LogReg | 0,874 ± 0,006 | 0,724 | 0,535 | 0,762 | 0,875 |
| KNN | 0,870 ± 0,006 | 0,752 | 0,621 | 0,859 | 0,965 |
| RF | 0,929 ± 0,003 | 0,882 | 0,717 | 0,970 | 1,000 |
| XGBoost | **0,947 ± 0,002** | **0,902** | 0,738 | 0,947 | 0,993 |

**Karar 3: Çalışma süresi eksiklik bayrağı kaldırıldı (`USE_MISSING_INDICATOR = False`, `src/config.py`).**
- Kural (önceden kararlaştırıldı): bayrak yalnızca 4 gerçek modelin **hepsinde** ROC-AUC'yi artırırsa **ve** artış bayraksız kat std'sinden büyükse tutulur.
- Sonuç (bayraklı − bayraksız ROC-AUC): LogReg +0,0006 (std 0,0059), KNN +0,0001 (0,0057), RF +0,0010 (0,0031), XGBoost **−0,0004** (0,0020). 3/4 modelde pozitif, **0/4 modelde std'yi aşıyor** → kaldırıldı.
- Yorum: EDA'daki ilişki gerçek (eksiklerde temerrüt %31,5'e karşı %21,5), ama yalnızca 895 satırda (%2,75). Bu kadar küçük bir grubun sıralama metriğine katkısı katlar arası gürültünün altında kalıyor. Basit model tercih edildi; uygulamadaki "bayrak hep 0" sınırlılığı da ortadan kalktı.
- Parametre (`use_missing_indicator`) duruyor; ileride yeniden denemek için tek satır.

**Karar 4: SMOTE kullanılmaz; Aşama 5'ten itibaren sınıf ağırlıkları (PLAN varsayılanı).**

| Model | Yöntem | ROC-AUC | PR-AUC | Recall | Precision | F1 |
|---|---|---|---|---|---|---|
| LogReg | yok | 0,874 | 0,724 | 0,535 | 0,762 | 0,629 |
| LogReg | sınıf ağırlığı | 0,875 | 0,718 | 0,787 | 0,525 | 0,630 |
| LogReg | SMOTE | 0,874 | 0,718 | 0,786 | 0,526 | 0,630 |
| XGBoost | yok | 0,947 | 0,902 | 0,738 | 0,947 | 0,829 |
| XGBoost | `scale_pos_weight` (3,57) | 0,946 | 0,902 | 0,792 | 0,835 | 0,813 |
| XGBoost | SMOTE | 0,942 | 0,896 | 0,739 | 0,947 | 0,830 |

- **ROC-AUC neredeyse değişmiyor:** dengeleme, olasılıkları yukarı kaydırır ama sıralamayı pek değiştirmez. ROC-AUC sıralamaya baktığı için aynı kalır; 0,5 eşiğindeki recall/precision ise değişir.
- **LogReg'de SMOTE ≈ sınıf ağırlığı:** tek doğrusal sınır var; sınıfları dengelemek (örnek ekleyerek ya da ağırlıkla) esasen sabit terimi kaydırır → recall 0,535 → 0,79, precision 0,76 → 0,53.
- **XGBoost'ta SMOTE recall'u artırmıyor** (0,738 → 0,739), ROC-AUC'yi düşürüyor (0,947 → 0,942). SMOTE sentetik temerrütleri iki temerrüt komşusunun arasına, yani model için zaten "kolay" bölgelere koyuyor; esnek ağaçlar orayı zaten ayırıyordu. Kaçırılan temerrütler "temiz görünen" müşterilerin arasında ve SMOTE oraya örnek eklemiyor (bir katta doğrulama ortalama olasılığı 0,210 → 0,222). `scale_pos_weight` ise her temerrüdün hatasını 3,57 kat pahalı sayar, zor örnekler dahil → recall 0,792.
- Ek sorunlar: SMOTE one-hot sütunlarda kesirli değerler üretir (gerçekte olmayan "yarı EDUCATION" başvurular), eğitim süresini uzatır.
- Recall hedefi asıl olarak Aşama 5'teki **eşik seçimiyle** ayarlanacak; dengeleme yöntemi sıralamayı iyileştirmediği için eşik daha doğrudan bir araç.

**Aşırı öğrenme gözlemi (train − doğrulama ROC-AUC):** LogReg 0,001, XGBoost 0,046, RF 0,071, KNN 0,095.
- RF'nin train AUC'si 1,000: varsayılan ağaçlar sınırsız derinlikte (`max_depth=None`, `min_samples_leaf=1`), her ağaç kendi örneklerini ezberler. Bu tek başına "kötü" değil; RF'nin doğrulama skoru (0,929) yüksek, ama açık ağaçların gürültüyü de öğrendiğini gösteriyor.
- KNN 0,965: train'de her nokta kendi en yakın komşusu olduğu için skor şişer (k = 5'in biri kendisi).
- Aşama 5 arama uzayları bu açığı kapatan parametreleri içeriyor: RF `max_depth`/`min_samples_leaf`, KNN `n_neighbors`, XGBoost `max_depth`/`learning_rate`/`subsample`.

### Aşama 5 — Hiperparametre Optimizasyonu (`src/train.py`)
- CV: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`
- Skorlama: `scoring={"roc_auc", "average_precision", "f1", "recall"}`, `refit="roc_auc"`
- Paralellik: estimator'da `n_jobs=1`, arama nesnesinde `n_jobs=-1` (çekirdekler çakışmasın)

| Model | Yöntem | Arama uzayı |
|---|---|---|
| LogReg | `GridSearchCV` | `alpha` (= 1/C): [1000, 100, 10, 1, 0.1, 0.01], yani C: [0.001, 0.01, 0.1, 1, 10, 100]; `l1_ratio`: [0 (L2), 1 (L1)]; `class_weight`: [None, balanced]; `solver="newton-cd-gram"` |
| KNN | `GridSearchCV` | `n_neighbors`: [3, 5, 7, 11, 15, 21, 31]; `weights`: [uniform, distance]; `p`: [1, 2] |
| RF | `RandomizedSearchCV` (n_iter=40) | `n_estimators`: [200, 300, 500]; `max_depth`: [None, 10, 15, 20, 30]; `min_samples_split`: [2, 5, 10]; `min_samples_leaf`: [1, 2, 4]; `max_features`: [sqrt, log2, 0.5]; `class_weight`: [None, balanced, balanced_subsample] |
| XGBoost | `RandomizedSearchCV` (n_iter=50) | `n_estimators`: 200–1000; `learning_rate`: loguniform(0.01, 0.3); `max_depth`: 3–10; `subsample`: 0.6–1.0; `colsample_bytree`: 0.6–1.0; `min_child_weight`: 1–10; `gamma`: 0–5; `reg_lambda`: 0.5–5; `scale_pos_weight`: [1, neg/pos]; `tree_method="hist"` |

- **sklearn 1.10 API notu:** `LogisticRegression`'da `penalty` kaldırıldı (ceza türü → `l1_ratio`), `C` ve `solver="liblinear"` kullanımdan kalkıyor (güç → `alpha = 1/C`). Arama aynı 24 aday üzerinde `alpha`/`l1_ratio` ile yapılır; tablo ve grafiklerde ders/literatürdeki gibi C gösterilir. (Aynı katta liblinear ile fark ≤ 0,002 AUC.)
- XGBoost `scale_pos_weight` adayı train'den negatif/pozitif (3,57); dağılımlar `scipy.stats` (`loguniform`, `randint`, `uniform`), `RandomizedSearchCV(random_state=42)`.
- Opsiyonel bonus: XGBoost için Optuna ile aynı bütçede arama yapıp RandomizedSearch ile karşılaştır.
- **Eşik seçimi:** En iyi parametrelerle train üzerinde `cross_val_predict(method="predict_proba")` ile out-of-fold olasılıklar al. F1'i (ya da recall'u daha önemseyen F2'yi) maksimize eden eşiği seç. Eşik **test setinde seçilmez**.
- Her final pipeline'ı tüm train verisiyle yeniden eğit ve `models/<model>.joblib` olarak kaydet (`compress=3`). **RF dosyası 50 MB'ı geçerse** `max_depth` sınırla veya `n_estimators` düşür (GitHub ve Streamlit Cloud sınırları).
- **Çıktılar:** `models/*.joblib`, `models/best_params.json`, `models/threshold.json`, `reports/hpo/<model>_cv_results.csv`, `reports/hpo/hpo_comparison.csv` (HPO öncesi/sonrası), `reports/hpo/top10.md` (RF/XGBoost en iyi 10), `reports/hpo/oof_probabilities.csv`, LogReg L1 katsayı kontrolü (`reports/hpo/logreg_l1_*.csv`), grafikler `reports/figures/hpo_*.png` ve `threshold_curve_<model>.png`, ilerleme günlüğü `reports/logs/hpo.log`
- Komutlar: `python -m src.train` (HPO + eşik + kayıt, ≈ 10 dk), `python -m src.hpo_report` (tablolar/grafikler, HPO'yu yeniden çalıştırmaz)
- **Durum:** ✅ tamamlandı (710 arama fiti + 4 refit + 20 OOF fiti, 548 sn). Testler: `tests/test_train.py`, `tests/test_smoke.py`.

#### Aşama 5 sonuçları (17 Aralık 2026)

**HPO öncesi/sonrası** (CV, aynı 5 kat, ortalama ± std; kural: |kazanç| ≤ max(std) ise gürültü düzeyinde):

| Model | En iyi parametreler | ROC-AUC baseline → tuned | Kazanç | PR-AUC baseline → tuned |
|---|---|---|---|---|
| LogReg | C = 0,1, L1, balanced | 0,874 ± 0,006 → 0,875 ± 0,006 | +0,001 (gürültü) | 0,724 → 0,718 (gürültü) |
| KNN | k = 31, distance, p = 1 | 0,870 ± 0,006 → 0,906 ± 0,005 | **+0,036** (5/5 kat) | 0,752 → 0,839 |
| RF | 300 ağaç, max_depth 30, leaf 1, split 5, max_features 0,5, balanced_subsample | 0,929 ± 0,003 → 0,937 ± 0,003 | **+0,007** (5/5 kat) | 0,882 → 0,892 |
| XGBoost | 995 ağaç, lr 0,027, derinlik 7, spw 3,57, gamma 3,1, λ 4,1 | 0,947 ± 0,002 → **0,948 ± 0,002** | +0,002 (gürültü) | 0,902 → 0,904 (gürültü) |

- Varsayılanı zaten iyi olan modellerde (LogReg, XGBoost) kazanç std'nin altında; asıl kazanç varsayılanı kötü olan KNN'de (k = 5 → 31) ve RF'de (max_features sqrt → 0,5).
- 0,5 eşiğindeki F1/recall değişimleri çoğunlukla sınıf ağırlığından gelir, daha iyi sıralamadan değil: LogReg recall 0,535 → 0,786 (ROC-AUC aynı), XGBoost recall +0,055 ama F1 −0,015 (`scale_pos_weight` seçildi). Bu yüzden F1/recall eşik seçiminden sonra karşılaştırılmalı.
- Sınırdaki değerler: KNN'de en iyi k ızgaranın üst sınırı (31) ve eğri hâlâ hafif yükseliyor; XGBoost'ta en iyi iki aday ≈ 1000 ağaç. Daha geniş uzay biraz daha iyi sonuç verebilir; uzaylar PLAN'daki gibi bırakıldı.
- **L1 kanıtı:** en iyi C = 0,1'de L1 19 katsayının 4'ünü tam 0 yapıyor (`person_age`, `home_ownership_MORTGAGE`, `home_ownership_OTHER`, `loan_intent_PERSONAL`), L2'de 0/19. C küçüldükçe sıfır sayısı artıyor: 0,001 → 16, 0,01 → 9, 0,1 → 4, 1 → 2, 10 → 1, 100 → 0.
- Model dosyaları: LogReg < 0,01 MB, KNN 0,75 MB, RF 19,9 MB, XGBoost 0,8 MB → 50 MB önlemi gerekmedi.

**Eşikler** (train OOF, F1-maks seçildi; F2 bilgi amaçlı):

| Model | 0,5'te P / R / F1 | F1-maks eşik → P / R / F1 | F2-maks eşik → P / R |
|---|---|---|---|
| LogReg | 0,523 / 0,786 / 0,628 | 0,66 → 0,656 / 0,668 / 0,662 | 0,40 → 0,459 / 0,849 |
| KNN | 0,943 / 0,597 / 0,732 | 0,37 → 0,848 / 0,695 / 0,764 | 0,22 → 0,647 / 0,792 |
| RF | 0,970 / 0,722 / 0,828 | 0,46 → 0,957 / 0,731 / 0,829 | 0,20 → 0,669 / 0,841 |
| XGBoost | 0,837 / 0,793 / 0,814 | 0,69 → 0,955 / 0,740 / 0,834 | 0,34 → 0,671 / 0,862 |

- Sınıf ağırlıklı modellerde F1 eşiği 0,5'in **üstüne** çıkıyor (LogReg 0,66, XGBoost 0,69): ağırlıklar olasılıkları yukarı kaydırıyor (ortalama OOF olasılığı LogReg 0,38, XGBoost 0,29; gerçek temerrüt oranı 0,22), eşik bunu geri alıyor. Ağırlıksız KNN'de eşik 0,5'in altında.
- Bu olasılıklar kalibre değil; uygulamada "temerrüt olasılığı" diye gösterilecekse Aşama 6'da kalibrasyon eğrisine bakılmalı.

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
- **Uygulama (17 Aralık 2026):** `python -m src.evaluate` (≈ 2 dk; `--skip-ablation` ile daha kısa). Test seti burada bir kez kullanılır; test sonucuna göre hiçbir model/eşik değiştirilmez.
  - Eklenenler: tek satır tahmin süresi (1000 çağrının medyanı), test ROC-AUC için 1000 örnekli **eşleşik bootstrap** %95 GA, CV–test karşılaştırması, en iyi model için **kalibrasyon eğrisi + Brier**, testten 2000 satırla SHAP, **hata analizi** (kaçırılan temerrütlerin profilleri), **ablation** (not + faiz olmadan)
  - `src/explain.py`: özellik isimleri `get_feature_names_out`'tan Türkçe etikete; `explain_row()` tek başvurunun SHAP değerlerini döndürür (Aşama 7 "Neden?" bölümü)
  - Çıktılar: `models/metrics.json`, `reports/evaluation/` (test_metrics, cv_vs_test, bootstrap, calibration, importance, error_* tabloları), grafikler `roc_curves`, `pr_curves`, `confusion_matrices`, `hpo_before_after`, `test_roc_auc_ci`, `calibration_before_after` (Karar 5), `importance_gain_xgb`, `importance_permutation_xgb`, `shap_beeswarm_xgb`; `notebooks/02_modeling.ipynb` (çıktıları gösterir); `reports/rapor_notlari.md` (rapora geçecek sayılar + analiz soruları)
  - CV boxplot (model kararlılığı): Aşama 4 `baseline_cv_boxplot.png` + `hpo_before_after.png`'deki kat std çubukları
- **Durum:** ✅ tamamlandı. Testler: `tests/test_evaluate.py`, `tests/test_explain.py`, `tests/test_calibration.py`. Sonuçlar ve analiz soruları `reports/rapor_notlari.md`'de.

**Karar 5 (17 Aralık 2026): yalnızca sınıf ağırlığı kullanan modeller (LogReg, RF, XGBoost) Platt (sigmoid) ile kalibre edilir; eşik yeniden aranmaz, dönüştürülür. KNN kalibre edilmez.**
- Sorun: sınıf ağırlıkları skorları yukarı kaydırıyordu (XGBoost: ortalama skor 0,293, gerçek oran 0,219; orta bölgede ≈ 2 kat yüksek). Aynı sapma train OOF'ta da vardı (sistematik).
- Uygulama (`src/calibration.py`, `python -m src.calibration`; `python -m src.train` sonunda da çalışır): `CalibratedClassifierCV(estimator=<tuned pipeline>, method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=42), ensemble=False)`, yalnızca train. Kalibratör Aşama 5 OOF skorlarının logit'ine `p_kal = σ(A·logit(p) + B)` fit eder; temel model Aşama 5 modelinin aynısı (tahminler bit bit eşit). `ensemble=False` → tek model, dosya boyutu değişmez. Kaydedilen `models/<model>.joblib` artık kalibre model.
- sklearn 1.10'da sigmoid kalibratörün girdisi her modelde logit ölçeğinde: önce `predict_proba` denenir ve logit'e çevrilir (LogReg'de bu `decision_function`'ın kendisi). Eşik dönüşümü bu yüzden `t_kal = σ(A·logit(t) + B)`.
- Doğrulama: dönüştürülmüş F1 ve F2 eşikleriyle train OOF'ta, train `predict_proba` yolunda ve testte kararlar birebir aynı; OOF ve test ROC-AUC/PR-AUC farkı 0.
- Sonuç (test Brier önce → sonra): LogReg 0,141 → 0,105, RF 0,054 → 0,053, XGBoost 0,062 → 0,050. XGBoost eşiği 0,69 → 0,506; LogReg'de B = −1,268 ≈ −log 3,57 (class_weight kayması geri alındı).
- **KNN kalibre edilmedi** (kullanıcı kararı, train OOF'a dayalı): sınıf ağırlığı yok, ham OOF ortalaması (0,197) gerçek orana (0,219) yakın; sigmoid OOF Brier'i kötüleştirdi (0,0814 → 0,0852; skorların %18'i tam 0/1, log-loss fit'ine hâkim oluyor); isotonic eşit skorlar üretip "kararlar aynı" garantisini bozar. `models/knn.joblib` ham tuned pipeline (Aşama 5 dosyası), eşikler 0,37 / 0,22. `metrics.json`'da her modelin `calibrated` alanı var; dört model aynı `predict_proba` arayüzüyle yüklenir (`tests/test_smoke.py`).
- SHAP kalibre edilmemiş temel modeli açıklar (`explain.py` içteki modeli kullanır): kalibre olasılık ham skorun artan fonksiyonu, katkıların yönü ve sıralaması geçerli.
- Aşama 7: gauge "temerrüt olasılığı" gösterebilir (kalibre); karar eşiği `threshold.json`'daki kalibre `threshold`.

### Aşama 7 — Streamlit Web Uygulaması (`app/`) — 20 puan
Uygulama **eğitim yapmaz**; `models/` altındaki dosyaları `@st.cache_resource`, veriyi `@st.cache_data` ile yükler. Yollar `pathlib` ile repo köküne göre kurulur (Streamlit Cloud'da da çalışsın). Arayüz Türkçe olacak.
- **joblib uyarısı:** kaydedilen pipeline özel sınıflara `src.preprocessing...` adresiyle başvurur. `streamlit run app/Home.py` yalnızca `app/` klasörünü `sys.path`'e koyar; bu yüzden `app/utils.py` repo kökünü (`Path(__file__).resolve().parents[1]`) `sys.path`'e eklemeli, yoksa `joblib.load` "No module named 'src'" hatası verir.
- **Gezinme (17 Aralık 2026, onaylandı):** `pages/` klasörüyle otomatik menü ana dosyayı adıyla ("Home") gösterir. Menü Türkçe olsun diye `app/Home.py` yalnızca yönlendirici (`st.navigation`); sayfalar `app/app_pages/` altında, başlıklar "Ana Sayfa", "Veri Keşfi", "Model Karşılaştırma", "Kredi Risk Tahmini". Henüz yazılmamış sayfalar menüye eklenmez. Giriş dosyası (yerelde ve Streamlit Cloud'da) `app/Home.py`.

1. **Ana Sayfa (`Home.py`):** proje özeti, problem, veri seti linki, en iyi modelin skoru (metric kartları), kullanım rehberi
2. **Veri Keşfi:** interaktif plotly grafikleri. Değişken seçilip hedefe göre dağılım, kategorilere göre temerrüt oranı, filtreler (yaş aralığı, kredi amacı)
3. **Model Karşılaştırma:** metrik tablosu (en iyiler vurgulu), ROC/PR eğrileri, confusion matrix seçici, HPO öncesi/sonrası, en iyi parametreler
4. **Kredi Risk Tahmini (ana demo):**
   - `st.form` ile başvuru formu: yaş, gelir, ev durumu, çalışma süresi, kredi amacı, kredi notu, tutar, faiz, geçmiş temerrüt, kredi geçmişi süresi
   - `loan_percent_income` formda sorulmaz. Model girdisine sadece `loan_amnt` ve `person_income` gider, oranı pipeline'ın ilk adımı hesaplar. Ekranda gösterilen oran da aynı fonksiyondan gelir (Karar 1)
   - Çalışma süresi zorunlu alan. Eksiklik bayrağı Aşama 4'te kaldırıldığı için (Karar 3) eğitim/kullanım uyumsuzluğu yok; eğitimdeki eksikler train medyanıyla doldurulmuştu
   - Doğrulama: yaş 18–100, çalışma süresi 0–60 ve yaştan makul, gelir > 0; hatalı girişte açık uyarı
   - Sonuç: temerrüt olasılığı (plotly gauge), risk seviyesi (Düşük/Orta/Yüksek renkli), seçilen eşiğe göre "Onay önerilir / Riskli" kararı
   - **Dört modelin tahmini yan yana**: aynı başvuruya her model ne diyor
   - **"Neden?" bölümü:** en iyi model için SHAP katkıları (`src/explain.py` `explain_row`; one-hot sütunlar ham özellikte toplanır → 11 özellik). Kullanıcı kararıyla waterfall yerine **yatay bar**: en büyük 8 katkı, riski artıranlar kırmızı, azaltanlar mavi; birim log-odds, yön kalibre olasılık için de geçerli
   - Hazır örnek profiller: test setinden gerçek başvurular (satır numaraları `app/utils.py`'de), demoda hızlı gösterim için

   **Aşama 7, birinci kısım (17 Aralık 2026): Ana Sayfa + Kredi Risk Tahmini.** Uygulanan kararlar:
   - Ana model kalibre XGBoost (`metrics.json` `best_model`). Dört model tabloda, her biri kendi eşiğiyle; eşik türü (temkinli = F1 / riski kaçırmama = F2) radio ile seçilir. KNN satırında `calibrated: false` notu.
   - Kredi notu formun **üstünde** (form dışında, `on_change` callback'li): `st.form` içinde alan değişince betik yeniden çalışmaz ve `on_change` yasaktır. Callback faiz alanının key'ine o notun train medyanını yazar; medyanlar kayıtlı pipeline'daki `GradeMedianImputer`'dan okunur (eğitimdeki dolduruşla aynı sayı). Hazır profiller notu ve faizi birlikte yazar.
   - Doğrulama (engeller): yaş 18–100, çalışma süresi 0–60 ve ≤ yaş − 14, gelir > 0, tutar > 0. Aralık uyarısı (engellemez, sarı): sayısal girdi ya da hesaplanan kredi/gelir oranı train'in %1–%99 aralığı dışında.
   - Risk bantları **eşiklerin kendisi** (`threshold.json`, ikinci kısımda düzeltildi): Düşük < F2 eşiği (kalibre 0,161) ≤ Orta < F1 eşiği (0,506) ≤ Yüksek. İlk sürümdeki yuvarlak 0,15 / 0,50 sınırı 0,500–0,506 aralığında "Yüksek" rozetiyle "Onay" kararını aynı anda gösterebiliyordu; artık rozet ile karar hiçbir olasılıkta çelişmez (test ızgarayla doğrular). Train OOF'ta (kalibre XGBoost) bant payları %71,9 / %11,2 / %17,0, gerçek temerrüt oranları %4,2 / %23,9 / %95,5.
   - Grafik renkleri açık ve koyu tema için ayrı (tarayıcı teması `st.context.theme`); referans paletten, doğrulayıcıdan geçti.

   **Aşama 7, ikinci kısım (18 Aralık 2026): Veri Keşfi + Model Karşılaştırma + deploy hazırlığı.** Uygulanan kararlar:
   - Faiz açıklaması seçili notla dinamik: "B notunun eğitim verisindeki medyan faizi: %10,99. Alandaki değeri değiştirebilirsiniz."
   - Veri Keşfi: temizlenmiş verinin tamamı (yalnızca betimleme); kenar çubuğunda yaş / amaç / konut filtreleri tüm grafiklere uygulanır. Kredi/gelir oranı tutar ÷ gelir (Karar 1). Kategori oranlarında %95 Wilson aralığı ve başvuru sayısı; ısı haritasında 30'dan az başvurulu hücrelere sayı yazılmaz.
   - Model Karşılaştırma: uygulama hesap yapmaz. `src.evaluate` artık `reports/evaluation/roc_curves.csv`, `pr_curves.csv` ve `test_probabilities.csv` yazar (olasılıklar tam hassasiyetle: yuvarlama eşikteki kararı değiştirebilirdi). Eşik gezgini kaydedilmiş olasılıklarda "p ≥ eşik" sayar; F1 eşiğinde karışıklık matrisi `metrics.json` ile birebir aynı (test). Sayfanın başında: "Model seçimi CV'ye göre yapıldı; bu sayfadaki test sonuçları yalnızca raporlama içindir."
   - Streamlit kaydırıcısı işaret (tick) desteklemiyor: F1/F2 eşikleri kaydırıcının yanında iki düğme (eşiği tam değerine koyar) ve eşik–metrik grafiğinde kesikli çizgi olarak işaretli.
   - Deploy kontrolü: yalnızca `requirements.txt` kurulu temiz venv'de `/_stcore/health` 200, dört sayfa hatasız; eksik paket yok. İzlenen dosyalar toplamı ≈ 31 MB (en büyük `models/rf.joblib` ≈ 20 MB).
5. **(Opsiyonel) Toplu tahmin:** CSV yükle → olasılıklar eklenmiş CSV indir

- **Deploy (önerilir):** Streamlit Community Cloud (repo public, giriş dosyası `app/Home.py`). Canlı link README'nin en üstünde olsun. Yedek olarak README'ye ekran görüntüleri ve kısa bir GIF ekle.
- **Çıktılar:** çalışan uygulama (lokal + canlı link), `reports/figures/app_*.png` ekran görüntüleri

### Aşama 8 — README ve Rapor
**README.md:**
- Proje adı, ad-soyad, ders adı (öğrenci numarası public repoya yazılmaz, yalnızca teslim e-postasında yer alır)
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
    - Eksiklik bayrağı: EDA'da çalışma süresi eksikliği temerrütle ilişkiliydi, ama CV'de ROC-AUC'ye katkısı gürültü düzeyinde kaldı ve bayrak kaldırıldı (Karar 3). Bu bilgi modelde yok; uygulamada alan zorunlu olduğu için kullanımda zaten oluşmaz
    - Dengesizlik: SMOTE denendi, kullanılmadı (Karar 4); one-hot sütunlarda gerçek dışı kesirli örnekler üretir. SMOTENC gibi kategori duyarlı yöntemler denenmedi
    - HPO iyimserliği: aynı 5 CV katı hem hiperparametre seçmek hem skoru raporlamak için kullanıldı. Seçilen aday katlardaki şansa da uyum sağlamış olabilir; bu yüzden tuned CV skorları (ve OOF ile seçilen eşikler) hafif iyimserdir. Tarafsız tahmin Aşama 6'daki tek seferlik test seti sonucudur (iç içe CV daha temiz ama 5 kat daha pahalı). Aşama 6'da bu iyimserlik görünmedi (test, CV'den 0,001–0,007 yüksek; CV ortalaması her modelde test GA'sı içinde): final modeller %25 daha fazla veriyle eğitildi ve test skoru da ±0,007 oynuyor
    - Kalibrasyon: sınıf ağırlıkları (`scale_pos_weight`, `balanced`) skorları yukarı kaydırıyordu (XGBoost'ta orta bölgede ≈ 2 kat). Platt ile düzeltildi (Karar 5; LogReg, RF, XGBoost). KNN kalibre edilmedi; üst-orta bölgede az güvenli. Kalibre olasılık da bir tahmin: temerrüt oranı zamanla değişirse yeniden kalibrasyon gerekir
    - Kaçırılan temerrütler (test FN'lerin ≈ %52'si 5 profilde): düşük kredi/gelir oranlı, A–C notlu, iyi müşterilere benzeyen başvurular. Veri setinde bunları ayıracak bilgi yok (zaman içi olaylar, gelir değişimi)
    - Zaman boyutu yok: veri tek kesit; modelin gelecekteki başvurularda (ekonomik koşul değişince) aynı başarıyı göstereceği test edilemedi
11. Sonuç
12. Kaynakça (veri seti, scikit-learn, XGBoost, SHAP vb.)

**Uygulama (23 Aralık 2026):**
- Rapor kaynağı `reports/rapor.html`; `python -m src.build_report` PDF'e çevirir. Rapor değişirse HTML düzenlenir, komut yeniden çalıştırılır.
- Tablo 4, 5 ve 7–10'daki sayılar sonuç dosyalarıyla (`models/metrics.json`, `reports/*.csv`) otomatik karşılaştırıldı; diğerleri `reports/rapor_notlari.md`'den alındı.
- Uygulama metninde düzeltme: kredi/gelir bulgusu artık aralıkları doğru söylüyor (0,2–0,3: %21,9; 0,3–0,4: %68,7).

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
15. **Eksiklik bayrağı (`add_indicator`) nedir, neden sadece çalışma süresinde denedin?** Medyanla doldurmak "bu değer bilinmiyordu" bilgisini siler; bayrak bunu ayrı bir 0/1 sütunda korur. Çalışma süresi eksik olanlarda temerrüt %31,5, dolu olanlarda %21,5 (p ≈ 10⁻¹²), yani eksiklik bilgi taşıyor. Faiz oranında fark anlamlı değil (p = 0,10). Bayrağın tutulup tutulmayacağına train CV'deki ROC-AUC karar verdi: fark hiçbir modelde kat std'sini aşmadı (en büyük +0,0010, XGBoost'ta −0,0004), bayrak kaldırıldı. İlişki gerçek ama yalnızca %2,75'lik bir grupta; sıralama metriğine katkısı gürültünün altında.
16. **SMOTE neden LogReg'de recall'u artırdı da XGBoost'ta artırmadı?** LogReg'in tek bir doğrusal sınırı var; sınıfları dengelemek sabit terimi kaydırır, tüm olasılıklar yükselir, 0,5 eşiğinde recall artar (0,54 → 0,79). XGBoost esnek: SMOTE'un sentetik temerrütleri zaten temerrüt olan bölgelere düşüyor, model orayı zaten ayırıyordu. Kaçırılan temerrütler "temiz görünen" müşterilerin arasında; SMOTE oraya örnek eklemez. `scale_pos_weight` ise her temerrüdün hatasını pahalı sayar, recall'u artıran o.
17. **Dengeleme ROC-AUC'yi neden değiştirmedi?** ROC-AUC tüm eşiklerdeki sıralama kalitesini ölçer. Dengeleme olasılıkları yukarı kaydırır ama kimin daha riskli olduğu sırasını pek değiştirmez. Değişen, sabit 0,5 eşiğindeki recall/precision dengesidir; aynı etkiyi eşik seçimiyle de elde ederiz.
18. **RF'nin train AUC'si neden 1,0? Bu aşırı öğrenme mi?** Varsayılan RF ağaçları sınırsız derinlikte büyür ve her yaprakta tek örnek kalabilir; ağaç eğitim örneklerini ezberler. Önemli olan doğrulama skoru (0,929) ve train–doğrulama açığı (0,071). HPO'da `max_depth` ve `min_samples_leaf` bu açığı kapatmak için aranır.
19. **L1 neden katsayıyı tam sıfır yapar, L2 yapmaz?** L1 cezası |w|'nin türevi sıfır dışında sabit (±1): küçük bir katsayının kaybı düşürmeye katkısı cezadan azsa optimum tam 0'da kalır (coordinate descent'te "soft-thresholding"). L2 cezası w² sıfıra yaklaştıkça zayıflar, katsayıyı küçültür ama sıfırlamaz. Projede C = 0,1'de L1 4/19 katsayıyı sıfırladı, L2 hiçbirini. Sıfırlananlardan ikisi ev sahipliği one-hot'ları: dört kategori birlikte sabit terimle aynı bilgiyi taşıdığı için L1 ikisini "referans" yapıp atıyor.
20. **Eşiği neden OOF tahminlerinde seçtin?** Eğitimde kullanılan veride tahmin yapılırsa model o satırları "görmüştür", olasılıklar fazla emin çıkar ve eşik yanlış yere düşer. `cross_val_predict` her satırı, o satırı görmemiş katın modeliyle tahmin eder; eşik böylece yeni veriye benzer olasılıklarla seçilir. Test seti hâlâ dokunulmamış kalır.
21. **F1 ve F2 eşiği neden farklı?** F_β'da recall β² kat ağırlık alır. F2'de recall 4 kat önemli, bu yüzden daha düşük eşik seçer: daha çok başvuru "riskli" işaretlenir, recall artar, precision düşer (XGBoost: F1 eşiği 0,69 → R 0,740; F2 eşiği 0,34 → R 0,862). Hangisinin seçileceği iş kararı: kaçırılan temerrüt mü, reddedilen iyi müşteri mi daha pahalı?
22. **Tuned CV skoru neden iyimser?** 50 adaydan en iyisini aynı 5 katın ortalamasıyla seçtik; seçilen aday biraz da o katlardaki şansa uymuş olabilir (seçim yanlılığı). Tarafsız tahmin hiç dokunulmamış test seti (Aşama 6) ya da iç içe CV ile alınır.
23. **Neden bazı eşikler 0,5'in üstünde?** Sınıf ağırlığı (`balanced`, `scale_pos_weight`) azınlık hatalarını pahalı saydığı için olasılıkları yukarı kaydırır. F1'i en iyi dengeleyen kesim noktası da yukarı kayar; eşik bu kaymayı geri alır.
24. **Bootstrap güven aralığı nedir, neden "eşleşik"?** Test setinden yerine koyarak 1000 yeni test seti üretip her birinde ROC-AUC ölçtük; skorların %2,5–%97,5 yüzdelikleri %95 aralıktır ("test seti biraz farklı olsaydı skor ne kadar oynardı"). Tüm modeller aynı örneklerde ölçüldüğü için iki modelin farkının aralığı da hesaplanır. XGBoost − RF = +0,012 [+0,008, +0,015]: aralık sıfırı içermiyor, fark örnekleme şansı değil. İki ayrı aralığın biraz örtüşmesi tek başına "fark yok" demek değildir.
25. **Kalibrasyon ve Brier skoru nedir? Model iyi sıralayıp kötü kalibre olabilir mi?** Kalibrasyon: "0,30 denenlerin gerçekten %30'u mu temerrüde düşüyor?". Brier = ortalama (skor − gerçek)². ROC-AUC yalnızca sıralamaya bakar; skorların hepsini monoton biçimde kaydırmak AUC'yi değiştirmez ama kalibrasyonu bozar. XGBoost'ta tam olarak bu oldu: AUC 0,954 ama `scale_pos_weight` yüzünden skor 0,42 denenlerde gerçek oran 0,18.
26. **Gain, permutation ve SHAP neden farklı sıralama veriyor?** Gain eğitimde bölünme başına kazancı ölçer (az ama etkili bölünmeler öne çıkar: kredi notu, kiracı). Permutation testte özelliğin bilgisi yok edilince AUC'nin ne kadar düştüğünü ölçer; ilişkili özellikler önemi paylaşır (faiz notla telafi edildiği için düşük). SHAP her başvuruda katkıyı ve yönü verir. Üçü de kredi/gelir oranı, gelir ve notu en üste koyuyor.
27. **Test skoru neden CV'den yüksek çıktı, iyimserlik nerede?** Final modeller train'in tamamıyla (CV modellerinden %25 fazla veri) eğitildi ve test skorunun kendisi de ±0,007 oynuyor. Seçim yanlılığı muhtemelen var ama bu büyüklükte bir test setiyle ayırt edilemeyecek kadar küçük.
28. **Platt kalibrasyonu nedir, eşiği neden yeniden aramadın?** OOF skorlarının logit'ine 2 parametreli lojistik eğri fit edilir: `p_kal = σ(A·logit(p) + B)`. B sınıf ağırlığının sabit kaymasını geri alır (LogReg'de B = −1,268 ≈ −log 3,57), A güveni ayarlar. A > 0 iken dönüşüm artan olduğundan `p ≥ t ⟺ p_kal ≥ σ(A·logit(t) + B)`: eşiği aynı fonksiyondan geçirmek kararları birebir korur, ROC-AUC değişmez. Yeniden arama yeni bir seçim olurdu; gerek yok.
29. **Kalibratör neden OOF skorlarına fit ediliyor, `ensemble=False` ne demek?** Modelin kendi eğitim satırlarındaki skorları aşırı emindir; kalibratör onlara fit edilse görülmemiş veride yanlış düzeltir. `ensemble=False`: OOF skorları `cross_val_predict` ile alınır, tek kalibratör fit edilir, temel model tüm train'e bir kez eğitilir → tek model (dosya boyutu ve SHAP açıklaması değişmez). `ensemble=True` 5 kat modelini saklayıp ortalardı.
30. **KNN neden kalibre edilmedi?** Kalibrasyonun amacı sınıf ağırlıklarının kaydırdığı skorları geri almaktı; KNN'de ağırlık yok ve ham ortalama (0,197) gerçek orana (0,219) yakın. Sigmoid train OOF'ta Brier'i kötüleştirdi: KNN skorlarının %18'i tam 0 ya da 1 (31 komşunun hepsi aynı sınıf), logit'leri ±36'ya kırpılır, bu "emin" hatalar log-loss'a hâkim olur ve Platt eğimi düşürür (A = 0,805), orta bölge yukarı kayar. Log-loss biraz iyileşir, Brier kötüleşir: iki ölçüt uç hatalara farklı ceza verir. Isotonic eşit skorlar üretip "kararlar aynı" garantisini bozardı. Karar testten önce, OOF'a dayanarak verildi.
31. **SHAP neden kalibre edilmemiş model üzerinden?** TreeSHAP ağaç modelinin ham log-odds'unu açıklar; kalibre log-odds = A · ham + B (A > 0) doğrusal ve artan. Katkıların yönü ve sıralaması aynı kalır; kalibre log-odds için tam katkılar A·φᵢ olurdu (yalnızca ölçek).

## 8. Riskler ve önlemler

| Risk | Önlem |
|---|---|
| Final haftası, zaman darlığı | 24 Ara tampon günü; kesilecekler listesi (§5) |
| RF modeli çok büyük (>100 MB GitHub limiti) | `compress=3`, `max_depth` sınırı, boyutu kontrol et (Aşama 5: 19,9 MB, sınırın altında) |
| scikit-learn sürüm uyuşmazlığı → model açılmaz | `requirements.txt`'te sürümleri sabitle |
| SHAP kurulum/uyumluluk sorunu | Yedek: permutation importance + özellik önemi grafiği |
| Streamlit Cloud deploy başarısız | README'de ekran görüntüleri + GIF; lokal çalıştırma talimatı |
| Veri kaynağı belirsiz / simüle olabilir | Raporda "Sınırlılıklar" bölümünde açıkça belirt |
| Hedefe bağlı veri izi (`loan_percent_income`, 429 satır) | Ham sütun kullanılmaz, oran pipeline içinde yeniden hesaplanır (Karar 1) |

## 9. Teslim kontrol listesi

- [x] Repo **public** ve linkten açılıyor (gizli pencerede dene)
- [x] README: ad-soyad, Kaggle linki, canlı demo linki, kurulum adımları
- [x] `reports/rapor.pdf` repoda
- [x] Temiz bir ortamda `pip install -r requirements.txt` → `streamlit run app/Home.py` çalışıyor
- [x] `python -m src.train` modelleri baştan üretebiliyor (23 Aralık: temiz klonda ≈ 11 dk, dört modelin tahminleri repodakilerle birebir aynı)
- [x] Notebook'lar çıktılarıyla kaydedilmiş (hocanın çalıştırmadan görebilmesi için)
- [x] `.venv`, büyük gereksiz dosyalar commit edilmemiş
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
> **GitHub reposu:** https://github.com/alperenCiftcibasi/credit-risk-term-project
> **Canlı uygulama:** https://credit-risk-term-project.streamlit.app/
>
> Kaynak kodlar, Kaggle veri seti bağlantısı, proje raporu ve README.md dosyası repoda bulunmaktadır.
>
> Saygılarımla,
> Alperen Çiftcibaşı
