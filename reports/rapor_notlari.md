# KrediRisk — Rapor notları (Aşama 2–7, Karar 5 dahil)

Rapora geçecek sayılar ve yorumlar tek yerde. Her sayının kaynağı parantez içinde; sayılar Türkçe yazımla (ondalık virgül, binlik nokta).
Komutlar: `python -m src.data`, `python -m src.baseline`, `python -m src.train` (sonunda `src.calibration`), `python -m src.evaluate` (hepsi `random_state = 42`, tekrar çalıştırılınca aynı sonuç; yalnızca tahmin süreleri makine yüküne göre oynar).

---

## 1. Veri ve temizlik (`reports/cleaning_log.json`, `notebooks/01_eda.ipynb`)

- Kaynak: Kaggle `laotse/credit-risk-dataset`, CC0. Ham veri **32.581 satır × 12 sütun**, temerrüt oranı **%21,82**.
- Eksik değer: `loan_int_rate` **3.116**, `person_emp_length` **895**.
- Temizlik (split'ten önce, alan bilgisine dayalı kurallar; veriden bir şey öğrenilmez):

| Kural | Ham veride eşleşen | Silinen | Silinen temerrüt |
|---|---|---|---|
| Tekrarlı satır (12 sütun aynı) | 165 | 165 | 19 |
| Yaş > 100 | 5 | 5 | 0 |
| Çalışma süresi > 60 yıl | 2 | 2 | 1 |
| Çalışma süresi > yaş − 14 | 2 | 0 (zaten silinmişti) | 0 |
| **Toplam** | | **172 (%0,53)** | |

- Temizlik sonrası **32.409 satır**, temerrüt oranı **%21,87**.
- Stratified 80/20 split: **train 25.927** (%21,87), **test 6.482** (%21,88).
- EDA'nın modellemeye etkileyen bulguları:
  - Kredi notu en güçlü kategorik sinyal: temerrüt A'da %10,0 → G'de %98,4. Faiz notla sıkı bağlı (ρ = 0,93).
  - Kredi/gelir oranında 0,30 eşiği: temerrüt 0,2–0,3 aralığında %21,9, 0,3–0,4 aralığında %68,7 (ham veri). Konut × not etkileşimi: D notlu kiracı %74, D notlu ev sahibi %6. Bu doğrusal olmayan yapı ağaç modellerini öne çıkarır.
  - `loan_percent_income` anomalisi: 429 satırda kayıtlı oran hesaplananın ≈ 0,85 katı ve hepsi temerrüt. Hedefe bağlı iz olduğu için ham sütun kullanılmadı; oran pipeline'da `loan_amnt / person_income` olarak hesaplanıyor (Karar 1).
  - Çalışma süresi eksik olanlarda temerrüt %31,5, dolu olanlarda %21,5 (z = 7,12). Bayrak CV'de denendi, katkısı gürültü düzeyinde kaldı → kaldırıldı (Karar 3).

## 2. Ön işleme (`src/preprocessing.py`)

- Öğrenilen her dönüşüm Pipeline içinde, yalnızca eğitim katlarına fit edilir.
- Faiz eksikleri: aynı kredi notunun train medyanıyla. Çalışma süresi eksikleri: train medyanıyla.
- İki preprocessor (her biri 19 sütun):
  - Doğrusal modeller (LogReg, KNN): `log1p` + ölçekleme.
  - Ağaçlar (RF, XGBoost): ölçeksiz.
  - Not ordinal (A=0 … G=6), konut ve amaç one-hot, geçmiş temerrüt kaydı 0/1.

## 3. Baseline (Aşama 4; `reports/baseline_cv.csv`)

Varsayılan parametreler, dengeleme yok. `StratifiedKFold(5, shuffle=True, random_state=42)`, doğrulama katları, ortalama ± std:

| Model | ROC-AUC | PR-AUC | Recall | Precision | Train ROC-AUC |
|---|---|---|---|---|---|
| Dummy | 0,500 ± 0,000 | 0,219 | 0,000 | 0,000 | 0,500 |
| LogReg | 0,874 ± 0,006 | 0,724 | 0,535 | 0,762 | 0,875 |
| KNN | 0,870 ± 0,006 | 0,752 | 0,621 | 0,859 | 0,965 |
| RF | 0,929 ± 0,003 | 0,882 | 0,717 | 0,970 | 1,000 |
| XGBoost | 0,947 ± 0,002 | 0,902 | 0,738 | 0,947 | 0,993 |

- **Eksiklik bayrağı:** ROC-AUC farkı LogReg +0,0006, KNN +0,0001, RF +0,0010, XGBoost −0,0004. Hiçbiri kat std'sini aşmadı → kaldırıldı.
- **Dengesizlik:** ROC-AUC'yi hiçbir yöntem anlamlı değiştirmedi.
  - LogReg: sınıf ağırlığı ≈ SMOTE (recall 0,535 → 0,79, precision 0,76 → 0,53).
  - XGBoost: `scale_pos_weight` recall 0,738 → 0,792. SMOTE recall'u artırmadı (0,739), ROC-AUC'yi düşürdü (0,942).
  - Karar: SMOTE yok, sınıf ağırlıkları kullanılır.
- **Aşırı öğrenme (train − doğrulama ROC-AUC):** LogReg 0,001, XGBoost 0,046, RF 0,071, KNN 0,095.

## 4. HPO ve eşik (Aşama 5; `models/best_params.json`, `models/threshold.json`, `reports/hpo/`)

- 710 arama fiti, 548 sn. Arama yöntemleri: GridSearchCV (LogReg 24 aday, KNN 28), RandomizedSearchCV (RF 40, XGBoost 50).
- Aynı 5 kat, `refit = roc_auc`.

| Model | En iyi parametreler | CV ROC-AUC baseline → tuned | Kazanç |
|---|---|---|---|
| LogReg | C = 0,1, L1, class_weight = balanced | 0,874 → 0,875 ± 0,006 | +0,001 (std'den küçük) |
| KNN | k = 31, distance, p = 1 | 0,870 → 0,906 ± 0,005 | **+0,036** |
| RF | 300 ağaç, max_depth 30, max_features 0,5, balanced_subsample | 0,929 → 0,937 ± 0,003 | **+0,007** |
| XGBoost | 995 ağaç, lr 0,027, derinlik 7, scale_pos_weight 3,57 | 0,947 → **0,948 ± 0,002** | +0,002 (std'den küçük) |

- **L1 kanıtı (LogReg, C = 0,1):**
  - L1, 19 katsayının 4'ünü tam 0 yapıyor; L2 hiçbirini sıfırlamıyor.
  - C küçüldükçe sıfır sayısı artıyor: C = 100 → 0, 10 → 1, 1 → 2, 0,1 → 4, 0,01 → 9, 0,001 → 16.
- **Eşikler** train OOF olasılıklarından seçildi (F1-maks). F2-maks eşik bilgi amaçlı.

| Model | F1-maks eşik | OOF P / R / F1 | F2-maks eşik | OOF P / R |
|---|---|---|---|---|
| LogReg | 0,66 | 0,656 / 0,668 / 0,662 | 0,40 | 0,459 / 0,849 |
| KNN | 0,37 | 0,848 / 0,695 / 0,764 | 0,22 | 0,647 / 0,792 |
| RF | 0,46 | 0,957 / 0,731 / 0,829 | 0,20 | 0,669 / 0,841 |
| XGBoost | 0,69 | 0,955 / 0,740 / 0,834 | 0,34 | 0,671 / 0,862 |

- **Model dosyaları:** LogReg < 0,01 MB, KNN 0,75 MB, RF 19,9 MB, XGBoost 0,8 MB. Hepsi 50 MB sınırının altında; kalibrasyondan sonra da aynı.
- Bu tablodaki eşikler Aşama 5'in ham skor ölçeğinde. Karar 5 bunları kalibre ölçeğe taşıdı; kararlar aynı (bkz. §6).
- **En iyi model:** CV ROC-AUC'ye göre **XGBoost**. Bu seçim testten önce yapıldı.

## 5. Test sonuçları (Aşama 6, Karar 5 sonrası kayıtlı modellerle; `models/metrics.json`, `reports/evaluation/test_metrics.csv`)

Test seti 6.482 satır, temerrüt oranı %21,88. Model, eşik ve kalibrasyon kararları train CV/OOF'a dayanır; test sonucuna göre hiçbir model veya eşik değiştirilmedi.

**Yalnızca sınıf ağırlığı kullanan modeller (LogReg, RF, XGBoost) kalibre edildi**; KNN ham tuned pipeline olarak kaldı (bkz. §6). `metrics.json`'da her modelin `calibrated` alanı bunu söyler. Değerlendirme Karar 5 sonrası kayıtlı modellerle yeniden çalıştırıldı:
- Kalibre modellerde ROC-AUC, PR-AUC ve seçilen eşikteki kararlar kalibrasyon öncesiyle birebir aynı.
- Değişenler: Brier, olasılıkların ölçeği ve "0,5" satırı. Kalibre modellerde bu satır kalibre olasılıkta 0,5.
- "Seçilen" eşik: kalibre modellerde Aşama 5 eşiğinin kalibre ölçeğe dönüşümü (parantez içinde ham skordaki değeri); KNN'de Aşama 5 eşiğinin kendisi.
- KNN satırları Aşama 6'nın ilk sonuçlarıyla aynı.

| Model | Eşik | Accuracy | Precision | Recall | F1 | ROC-AUC [%95 GA] | PR-AUC | Brier | Tahmin (ms) | Fit (sn) |
|---|---|---|---|---|---|---|---|---|---|---|
| Dummy | 0,5 | 0,781 | 0,000 | 0,000 | 0,000 | 0,500 | 0,219 | 0,219 | 16,0 | 0,16 |
| LogReg | 0,5 | 0,856 | 0,735 | 0,532 | 0,617 | 0,876 [0,866–0,886] | 0,707 | 0,105 | 20,2 | 0,21 |
| LogReg | 0,358 (ham 0,66) | 0,846 | 0,642 | 0,669 | 0,655 | 〃 | 〃 | 〃 | 〃 | 〃 |
| KNN (kalibre edilmedi) | 0,5 | 0,907 | 0,945 | 0,612 | 0,743 | 0,912 [0,903–0,922] | 0,846 | 0,079 | 24,9 | 0,11 |
| KNN (kalibre edilmedi) | 0,37 | 0,908 | 0,851 | 0,703 | 0,770 | 〃 | 〃 | 〃 | 〃 | 〃 |
| RF | 0,5 | 0,937 | 0,976 | 0,728 | 0,834 | 0,942 [0,934–0,949] | 0,900 | 0,053 | 40,7 | 15,87 |
| RF | 0,434 (ham 0,46) | 0,937 | 0,962 | 0,741 | 0,837 | 〃 | 〃 | 〃 | 〃 | 〃 |
| XGBoost | 0,5 | 0,937 | 0,951 | 0,752 | 0,840 | **0,954 [0,947–0,960]** | **0,913** | **0,050** | 17,6 | 4,49 |
| **XGBoost** | **0,506 (ham 0,69)** | **0,938** | **0,953** | **0,751** | **0,840** | 〃 | 〃 | 〃 | 〃 | 〃 |

- **Kalibre modellerde, kalibrasyon öncesi ham skorda 0,5 eşiği** (P / R / F1):
  - LogReg 0,527 / 0,796 / 0,634
  - RF 0,973 / 0,732 / 0,835
  - XGBoost 0,835 / 0,814 / 0,824
  - Brier önce (LogReg / RF / XGBoost): 0,141 / 0,054 / 0,062.
- **Tahmin süresi:** tek satırlık başvuru, ön işleme (ve kalibre modellerde kalibratör) dahil, 1000 çağrının medyanı.
  - Kalibrasyon öncesi ölçüm 12–26 ms'ydi. Sarmalayıcı (sklearn girdi kontrolleri) birkaç ms ekliyor; makine yükü de ölçümü oynatıyor.
  - Dummy'nin de ≈ 16 ms sürmesi, sürenin çoğunun ön işlemede geçtiğini gösteriyor. Hepsi uygulama için yeterince hızlı.
- **Fit süresi:** seçilen adayın CV'deki ortalama eğitim süresi (train'in 4/5'i, tek çekirdek). Kalibrasyon bunun üstüne 5 kat + 1 tam fit ekler; bir kez, train'de yapılır.
- **XGBoost karışıklık matrisleri** (test):
  - Kalibre 0,5 eşiğinde: TP 1.066, FP 55, FN 352, TN 5.009.
  - Seçilen eşikte (0,506 = ham 0,69): TP 1.065, FP 52, FN 353, TN 5.012.
  - Ham skorda 0,5 (kalibrasyon öncesi): TP 1.154, FP 228, FN 264, TN 4.836.

### Farklar anlamlı mı? (eşleşik bootstrap, 1000 örnek; `reports/evaluation/bootstrap_roc_auc.csv`)

| Karşılaştırma | Test ROC-AUC farkı | %95 GA | Fark ≤ 0 olan örnek payı |
|---|---|---|---|
| XGBoost − RF | +0,0117 | [+0,0082, +0,0149] | %0,0 |
| XGBoost − KNN | +0,0413 | [+0,0344, +0,0476] | %0,0 |
| XGBoost − LogReg | +0,0782 | [+0,0702, +0,0861] | %0,0 |

### CV ve test yan yana (`reports/evaluation/cv_vs_test.csv`)

| Model | Baseline CV | Tuned CV | OOF | Test [%95 GA] | Test − tuned CV |
|---|---|---|---|---|---|
| LogReg | 0,874 | 0,875 ± 0,006 | 0,875 | 0,876 [0,866–0,886] | +0,0007 |
| KNN | 0,870 | 0,906 ± 0,005 | 0,906 | 0,912 [0,903–0,922] | +0,0065 |
| RF | 0,929 | 0,937 ± 0,003 | 0,937 | 0,942 [0,934–0,949] | +0,0050 |
| XGBoost | 0,947 | 0,948 ± 0,002 | 0,948 | 0,954 [0,947–0,960] | +0,0055 |

- **Seçim yanlılığı (tuned CV'nin iyimserliği) bu testte görünmedi.**
  - Her modelde test, CV'den biraz yüksek ve CV ortalaması test aralığının içinde.
  - Açıklama 1: final modeller train'in tamamıyla eğitildi, yani CV modellerinden %25 daha fazla veriyle.
  - Açıklama 2: test skorunun kendisi de ±0,007 oynuyor.
  - Sonuç: iyimserlik muhtemelen var ama bu test boyutuyla ayırt edilemeyecek kadar küçük. Rapordaki tarafsız tahmin test sonucudur.
- **Sıralama tutarlı:** CV, OOF ve testte sıra aynı (XGBoost > RF > KNN > LogReg).

## 6. Kalibrasyon (Karar 5: Platt / sigmoid, sınıf ağırlıklı modeller; `src/calibration.py`, `reports/evaluation/calibration_before_after.csv`, `calibration_before_after.png`)

**Sorun (Aşama 6).** XGBoost test Brier 0,0620; ortalama skor 0,293, gerçek oran 0,219; en büyük kutu sapması 0,232. Orta bölgede risk ≈ 2 kat yüksek görünüyordu: skoru 0,42 olan grupta gerçek oran 0,18.
- Neden: `scale_pos_weight = 3,57`. Temerrütler eğitimde 3,57 kat ağırlık aldığı için log-odds yukarı kayıyor.
- Aynı sapma train OOF'ta da vardı, yani sistematik. LogReg ve RF'deki `class_weight` da aynı etkiyi yapıyor.

**Kural: yalnızca sınıf ağırlığı kullanan modeller (LogReg, RF, XGBoost) kalibre edildi.** Kalibrasyonun amacı sınıf ağırlıklarının kaydırdığı skorları geri almak. KNN'de sınıf ağırlığı yok; ham tuned pipeline olarak kaldı (gerekçe aşağıda).

**Karar (a): kalibre et.** Yalnızca train ile:
`CalibratedClassifierCV(estimator=<tuned pipeline>, method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=42), ensemble=False)`
- Aşama 5'tekiyle aynı katlarda OOF skorları alınır. Bunların logit'ine 2 parametreli lojistik eğri fit edilir: `p_kal = σ(A·logit(p) + B)`.
- Temel model train'in tamamına yeniden fit edilir. Aşama 5 modelinin aynısı: train'de tahminler bit bit eşit.
- `ensemble=False` → tek model; dosya boyutu değişmedi (RF 19,9 MB).
- sklearn 1.10'da kalibratörün girdisi her modelde `logit(predict_proba)`. LogReg'de bu, `decision_function`'ın kendisi. Bu yüzden eşik dönüşümü üç modelde de logit üzerinden yapıldı.

**Eşik yeniden aranmadı, dönüştürüldü:** `t_kal = σ(A·logit(t) + B)`. A > 0 olduğu için dönüşüm artan ve kararlar korunur.

| Model | A (eğim) | B (sabit) | F1 eşiği ham → kalibre | F2 eşiği ham → kalibre |
|---|---|---|---|---|
| LogReg | 1,031 | −1,268 | 0,66 → 0,358 | 0,40 → 0,156 |
| RF | 1,115 | −0,088 | 0,46 → 0,434 | 0,20 → 0,163 |
| XGBoost | 1,142 | −0,890 | 0,69 → 0,506 | 0,34 → 0,161 |

**Doğrulama** (`tests/test_calibration.py`, `models/metrics.json`):
- Dönüştürülmüş F1 ve F2 eşikleriyle kararlar birebir aynı: train OOF'ta, train `predict_proba` yolunda ve testte (karışıklık matrisleri aynı).
- OOF ve test ROC-AUC / PR-AUC farkı 0.
- Kalibre `predict_proba` formülle aynı. Fark en fazla 2,5e-8 (XGBoost'un float32 olasılıkları).

**Sonuç** (Brier ve en büyük kutu sapması: düşük iyi):

| Model | Brier OOF önce → sonra | Brier test önce → sonra | Ort. olasılık test önce → sonra (gerçek 0,219) | Maks. kutu sapması test önce → sonra |
|---|---|---|---|---|
| LogReg | 0,1405 → 0,1041 | 0,1407 → 0,1052 | 0,379 → 0,220 | 0,302 → 0,016 |
| KNN (kalibre edilmedi) | 0,0814 (ham) | 0,0791 (ham) | 0,197 (ham) | 0,149 (ham) |
| RF | 0,0563 → 0,0555 | 0,0536 → 0,0527 | 0,237 → 0,221 | 0,063 → 0,026 |
| XGBoost | 0,0643 → 0,0531 | 0,0620 → 0,0499 | 0,293 → 0,222 | 0,232 → 0,037 |

- **LogReg:** B = −1,268 ≈ −log 3,57 = −1,273 ve A ≈ 1. Kalibratör, `class_weight="balanced"`'ın log-odds'a eklediği sabit kaymayı neredeyse birebir geri aldı. Test Brier skill 0,18 → 0,38.
- **XGBoost:** Brier skill 0,637 → 0,708 (referans: herkese train temerrüt oranı, Brier 0,1709).
  - Kalibre 0,5 eşiği eski F1 eşiğiyle neredeyse aynı kararı veriyor (seçilen eşik 0,506).
  - F1-maks eşiğin 0,5'ten uzak olmasının nedeni zaten bu kaymaydı.
- **RF:** `balanced_subsample` kaymayı az yapmıştı; küçük iyileşme.
- **KNN: kalibre edilmedi.** Model ham tuned pipeline (Aşama 5 dosyasının aynısı), eşikleri Aşama 5 değerleri: F1 0,37, F2 0,22. Gerekçe train OOF'a dayanıyor, testten önce verildi:
  - **Sınıf ağırlığı yok, geri alınacak kayma yok.** Ham OOF ortalaması 0,197, gerçek oran 0,219'a zaten yakın.
  - **Sigmoid denendi, OOF Brier'i kötüleştirdi** (0,0814 → 0,0852).
    - KNN skorlarının %18,2'si tam 0 ya da 1, çünkü 31 komşunun hepsi aynı sınıf.
    - p = 0 olan 4.571 başvurunun %1,5'i yine de temerrüde düştü. Logit'leri ±36'ya kırpıldığı için bu "emin" hatalar log-loss'a hâkim oluyor.
    - Platt log-loss'u küçültürken eğimi düşürüyor (A = 0,805), orta bölge yukarı kayıyor. Log-loss biraz iyileşiyor (0,3695 → 0,3632), Brier kötüleşiyor.
  - **Isotonic** OOF'ta daha iyiydi (0,0743) ama eşit skorlar ürettiği için "dönüştürülmüş eşikte kararlar birebir aynı" garantisini bozar.
  - Kalan sınırlılık: KNN'in üst-orta bölgesi hâlâ az güvenli (0,47 denen kutuda gerçek oran 0,60). Uygulamada KNN olasılığı bu çekinceyle okunmalı.
- **Arayüz:** dört model de aynı biçimde kullanılır: `joblib.load` → `predict_proba` → `p ≥ threshold.json["models"][m]["threshold"]`. Eşik her zaman modelin kendi `predict_proba` ölçeğinde (test: `tests/test_smoke.py`).
- **Test yalnızca raporlama için:** kalibrasyon kararı Aşama 5 OOF'undaki sapmaya dayanıyor. Kalibratör testi hiç görmedi.

## 7. Açıklanabilirlik (XGBoost; `reports/evaluation/importance_xgb.csv`)

| Özellik | Gain payı | Permutation (test ROC-AUC düşüşü) | Ort. \|SHAP\| | Sıra gain / perm. / SHAP |
|---|---|---|---|---|
| Kredi / gelir oranı | %7,3 | 0,107 | 0,938 | 3 / 1 / 1 |
| Yıllık gelir | %4,0 | 0,088 | 0,851 | 9 / 2 / 2 |
| Kredi notu | %28,8 | 0,061 | 0,845 | 1 / 3 / 3 |
| Konut: Kiracı | %13,2 | 0,019 | 0,414 | 2 / 5 / 4 |
| Faiz oranı | %2,3 | 0,012 | 0,407 | 11 / 7 / 5 |
| Konut: Ev sahibi | %6,2 | 0,026 | 0,353 | 4 / 4 / 6 |
| Amaç: Girişim | %4,9 | 0,015 | 0,342 | 8 / 6 / 7 |
| Amaç: Ev tadilatı | %5,5 | 0,009 | 0,178 | 6 / 8 / 8 |
| Geçmiş temerrüt kaydı | %1,3 | ≈ 0 | 0,013 | 19 / 19 / 18 |

- SHAP yönleri (beeswarm):
  - Yüksek kredi/gelir oranı ve kötü not riski artırıyor; yüksek gelir riski azaltıyor.
  - Kiracı riski artırıyor, ev sahibi belirgin biçimde azaltıyor.
  - Girişim amacı riski azaltıyor; ev tadilatı, borç birleştirme ve sağlık amacı artırıyor.
- `src/explain.py`, `explain_row()` ile tek başvuru için 11 satırlık açıklama döndürüyor (one-hot katkıları ham özellikte toplanır). Toplanabilirlik testte doğrulandı: base + Σ katkı = ham skor, hata < 1e-4.

**SHAP ve kalibrasyon.** SHAP açıklamaları kalibre edilmemiş temel XGBoost üzerinden yapılıyor. `explain_row` ve özet grafikler kalibre modeli alıp içindeki temel modeli açıklıyor.
- **Neden geçerli?** Platt dönüşümü ham log-odds'un artan, doğrusal bir fonksiyonu:
  - Kalibre log-odds = A · (base + Σ φᵢ) + B, A = 1,142 > 0.
  - Bir katkının yönü (riski artırır / azaltır) ve katkıların büyüklük sıralaması kalibre olasılık için de aynı.
  - Kalibre log-odds'a göre tam katkılar A · φᵢ olurdu: yalnızca ölçek %14 büyür, sıra değişmez.
- **Olasılık ölçeğinde katkılar toplanmaz** (sigmoid doğrusal değil). Uygulamada katkılar log-odds birimiyle, sonuç ise kalibre olasılıkla gösterilmeli.
- **Örnek başvuru** (30 yaş, 45.000 gelir, kiracı, C notu, 9.000 kredi): ham skor −1,743 log-odds → temel model 0,149 → kalibre olasılık 0,053.

## 8. Hata analizi (XGBoost, eşik 0,506 = ham 0,69; `reports/evaluation/error_*.csv`)

Kaçırılan temerrütler (FN = 353) yakalananlara değil, iyi müşterilere benziyor:

| | Kaçırılan temerrüt (FN) | Yakalanan temerrüt (TP) | İyi müşteri (TN) |
|---|---|---|---|
| Başvuru sayısı | 353 | 1.065 | 5.012 |
| Medyan gelir | 54.000 | 38.000 | 60.000 |
| Medyan kredi / gelir | 0,136 | 0,300 | 0,133 |
| Medyan faiz (%) | 11,8 | 14,3 | 10,6 |
| Not A veya B | %55,5 | %32,7 | %74,2 |
| Kiracı | %47,9 | %80,7 | %44,2 |
| Konut kredili | %50,7 | %15,4 | %45,7 |
| Geçmiş temerrüt kaydı | %23,2 | %35,5 | %12,4 |
| Medyan kalibre olasılık | 0,165 | 0,992 | 0,028 |

En tipik 5 profil, FN'lerin %51,8'ini oluşturuyor:

| Not | Konut | Kredi/gelir | FN | FN payı | Profilde başvuru | Profil temerrüt oranı | Profil içi recall |
|---|---|---|---|---|---|---|---|
| B | Kiracı | < 0,20 | 42 | %11,9 | 703 | %8,0 | %25,0 |
| C | Kiracı | < 0,20 | 39 | %11,0 | 428 | %13,6 | %32,8 |
| B | Konut kredili | < 0,20 | 38 | %10,8 | 584 | %7,2 | %9,5 |
| C | Konut kredili | < 0,20 | 37 | %10,5 | 292 | %14,0 | %9,8 |
| A | Kiracı | < 0,20 | 27 | %7,6 | 593 | %5,7 | %20,6 |

- **Neden "güvenli" görünüyorlar?** Ortak nokta, düşük kredi/gelir oranı (< 0,20) ve iyi-orta not (A–C).
  - Bu profillerde temerrüt oranı %6–14, genel oranın (%22) altında.
  - Model bu gruplarda doğru biçimde düşük risk diyor; bu temerrütleri iyi müşterilerden ayıracak bilgi (başvuru sonrası olaylar gibi) veri setinde yok.
- **FN'lerin %50,7'sinin olasılığı F2 eşiğinin (kalibre 0,161; ham 0,34) üstünde.** Daha düşük bir eşikle yakalanırlardı; bedeli daha çok yanlış alarm olurdu.

## 9. Ablation: kredi notu ve faiz olmadan (XGBoost, aynı parametreler; final model değişmez)

| | CV ROC-AUC | Test ROC-AUC | Test PR-AUC |
|---|---|---|---|
| Tam model (19 özellik) | 0,9481 | 0,9536 | 0,913 |
| Not + faiz yok (17 özellik) | 0,9027 ± 0,0058 | 0,9095 | 0,825 |
| Düşüş | 0,0455 | 0,0441 (%95 GA 0,037–0,052) | 0,089 |

---

## 10. Analiz soruları (PLAN Aşama 6)

**1. Hangi model en iyi, fark anlamlı mı?**
XGBoost hem seçim kriterinde (CV ROC-AUC 0,948 ± 0,002) hem testte (0,954 [0,947–0,960]) en iyi. En yakın rakip RF:
- CV'de fark 0,011; bu, iki modelin kat std'lerinin (0,002 ve 0,003) birkaç katı.
- Testte eşleşik bootstrap farkı +0,012 [+0,008, +0,015]; sıfırı içermiyor, yani fark örnekleme şansı değil.

Pratikte fark küçük: seçilen eşikte F1 0,840'a 0,837. RF dosyası 25 kat büyük ve tek tahmini daha yavaş. Bu yüzden XGBoost uygulama için de doğru seçim.

**2. Neden boosting/bagging doğrusal modelden iyi?**
EDA veride eşik etkileri ve etkileşimler gösterdi:
- Kredi/gelir oranı 0,30'u geçince temerrüt %22'den %69'a çıkıyor.
- D notunda kiracının temerrüt oranı %74, ev sahibinin %6.

Lojistik regresyon tek bir doğrusal sınır çizer; bunları ancak elle türetilmiş özelliklerle yakalar. Ağaçlar ise bölünmelerle doğrudan öğrenir (test ROC-AUC 0,876'ya karşı 0,942 / 0,954).
- Bagging (RF): bağımsız derin ağaçların ortalamasıyla varyansı düşürür.
- Boosting (XGBoost): her ağacı öncekilerin hatasına odaklayarak yanlılığı da azaltır; bu yüzden en yüksek skor onda.
- KNN (0,912) arada kalıyor: yerel komşulukla doğrusal olmayanı yakalıyor ama tüm özelliklere aynı mesafe ağırlığını veriyor.

**3. Eşik 0,5 yerine seçilen eşikle recall/precision nasıl değişti, banka açısından anlamı ne?**
Kalibrasyon öncesi XGBoost'ta ham skorda eşik 0,5 → 0,69 değişince:
- Precision 0,835 → 0,953, recall 0,814 → 0,751, F1 0,824 → 0,840.
- Yanlış alarm 228 → 52, ama kaçırılan temerrüt 264 → 353.

F1-maks eşiğin 0,5'ten bu kadar uzak olmasının nedeni, `scale_pos_weight`'in skorları yukarı kaydırmasıydı. Platt kalibrasyonundan sonra aynı eşik 0,506'ya iniyor. Kalibre olasılıkta 0,5 neredeyse aynı kararı veriyor (precision 0,951, recall 0,752). Yani kalibre modelde "0,5" zaten temkinli çalışma noktasına denk geliyor.

F1 eşiği temkinli bir çalışma noktası: "riskli" denenlerin %95'i gerçekten temerrüde düşüyor ve iyi müşterilerin yalnızca %1'i reddediliyor. Kaçırılan temerrüt banka için reddedilen iyi müşteriden çok daha pahalıysa F2 eşiği daha uygun (kalibre 0,161; ham 0,34): OOF'ta recall 0,862, precision 0,671. Eşik bir iş kararıdır, modelin değil.

**4. En etkili özellikler hangileri, EDA bulgularıyla tutarlı mı?**
Permutation importance ve SHAP aynı üçlüyü veriyor: kredi/gelir oranı, yıllık gelir, kredi notu. Ardından konut durumu (kiracı ↑, ev sahibi ↓) ve kredi amacı geliyor. Bu, EDA'daki en güçlü sinyallerle tutarlı: notun tekdüze artan riski, 0,30 oran eşiği, kiracı/ev sahibi farkı.

Uyuşmayan iki özellik var: faiz oranı ve geçmiş temerrüt kaydı. EDA'da hedefle ilişkiliydiler ama modelde düşük önemde. Bilgilerinin çoğu kredi notunda zaten var (faiz–not ρ = 0,93; A/B notunda hiç geçmiş temerrüt kaydı yok). İlişkili özellikler önemi paylaşıyor.

**5. Ablation: `loan_grade` ve `loan_int_rate` çıkarılınca performans ne kadar düşüyor?**
Aynı XGBoost parametreleriyle, bankanın kendi risk değerlendirmesi olmadan:
- CV ROC-AUC 0,948 → 0,903 (−0,045).
- Test ROC-AUC 0,954 → 0,909 (−0,044, %95 GA 0,037–0,052).
- Test PR-AUC 0,913 → 0,825.

Not anlamlı ek bilgi taşıyor, ama model yalnızca başvuranın kendi bilgisiyle de 0,90'ın üstünde kalıyor. Bu, notun kendisinin büyük ölçüde aynı başvuru bilgilerinden türetildiğini düşündürüyor.

---

## 11. Sınırlılıklar (rapor §10 için)

- **Simüle veri izleri:** A/B notunda hiç geçmiş temerrüt kaydı yok; `loan_percent_income` 429 satırda hedefe bağlı sapma içeriyor (ham sütun kullanılmadı).
- **Eksiklik bayrağı:** kaldırıldı (katkı gürültü düzeyinde). SMOTE denendi, kullanılmadı; SMOTENC denenmedi.
- **HPO iyimserliği:** aynı katlar hem seçim hem raporlama için kullanıldı. Testte görünmedi (bkz. §5); iç içe CV yapılmadı.
- **Kalibrasyon:** sınıf ağırlıklarının kaydırdığı skorlar Platt ile düzeltildi (Karar 5; LogReg, RF, XGBoost). KNN kalibre edilmedi; üst-orta bölgede az güvenli (0,47 denen kutuda gerçek oran 0,60). Kalibre olasılık da bir tahmin: gerçek temerrüt oranı zamanla değişirse yeniden kalibrasyon gerekir.
- **Kaçırılan temerrütler:** düşük oranlı, iyi notlu başvurular; veri setinde onları ayıracak bilgi yok.
- **Arama uzayının sınırı:** KNN'nin en iyi k'sı ızgaranın sınırında (31); XGBoost'un en iyi iki adayı ≈ 1000 ağaç. Daha geniş uzay biraz daha iyi sonuç verebilirdi.
- **Zaman boyutu yok:** veri tek kesit; ekonomik koşullar değişince başarının korunup korunmayacağı test edilemedi.

---

## 12. Uygulama: risk bantları (Aşama 7; `app/utils.py`, `reports/hpo/oof_probabilities.csv`)

Bant sınırları ana modelin iki eşiği (kalibre XGBoost, `models/threshold.json`): Düşük < F2 eşiği 0,161 ≤ Orta < F1 eşiği 0,506 ≤ Yüksek. Böylece "Düşük" bantta iki eşik de onaylar, "Yüksek" bantta ikisi de reddeder; rozet ile karar hiçbir olasılıkta çelişmez. Train OOF kontrolü (25.927 başvuru, test kullanılmadı):

| Bant | Kalibre olasılık | Başvuru payı | Gerçek temerrüt oranı |
|---|---|---|---|
| Düşük | < 0,161 | %71,9 (18.640) | %4,2 (781) |
| Orta | 0,161–0,506 | %11,2 (2.891) | %23,9 (691) |
| Yüksek | ≥ 0,506 | %17,0 (4.396) | %95,5 (4.198) |

Orta bandın oranı genel ortalamaya (%21,9) yakın: model bu başvuruları ayıramıyor, karar iş politikasına (eşik seçimine) kalıyor. İlk sürümdeki yuvarlak 0,15 / 0,50 sınırları (%70,7 / %12,3 / %17,0; %4,0 / %22,9 / %95,3) 0,500–0,506 arasında "Yüksek" rozetiyle "Onay" kararını birlikte gösterebiliyordu.
