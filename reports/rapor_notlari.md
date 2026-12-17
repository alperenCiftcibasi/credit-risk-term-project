# KrediRisk — Rapor notları (Aşama 2–6)

Rapora geçecek sayılar ve yorumlar tek yerde. Her sayının kaynağı parantez içinde; sayılar Türkçe yazımla (ondalık virgül, binlik nokta).
Komutlar: `python -m src.data`, `python -m src.baseline`, `python -m src.train`, `python -m src.evaluate` (hepsi `random_state = 42`, tekrar çalıştırılınca aynı sonuç; yalnızca tahmin süreleri makine yüküne göre oynar).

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
  - Kredi/gelir oranında 0,30 eşiği: %21,9 → %68,7. Konut × not etkileşimi: D notlu kiracı %74, D notlu ev sahibi %6. Bu doğrusal olmayan yapı ağaç modellerini öne çıkarır.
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

- **Model dosyaları:** LogReg < 0,01 MB, KNN 0,75 MB, RF 19,9 MB, XGBoost 0,8 MB. Hepsi 50 MB sınırının altında.
- **En iyi model:** CV ROC-AUC'ye göre **XGBoost**. Bu seçim testten önce yapıldı.

## 5. Test sonuçları (Aşama 6; `models/metrics.json`, `reports/evaluation/test_metrics.csv`)

Test seti tek seferlik kullanıldı (6.482 satır, temerrüt %21,88). Eşikler train OOF'tan alındı; test sonucuna göre hiçbir model veya eşik değiştirilmedi.

| Model | Eşik | Accuracy | Precision | Recall | F1 | ROC-AUC [%95 GA] | PR-AUC | Brier | Tahmin (ms) | Fit (sn) |
|---|---|---|---|---|---|---|---|---|---|---|
| Dummy | 0,5 | 0,781 | 0,000 | 0,000 | 0,000 | 0,500 | 0,219 | 0,219 | 14,9 | 0,16 |
| LogReg | 0,5 | 0,799 | 0,527 | 0,796 | 0,634 | 0,876 [0,866–0,886] | 0,707 | 0,141 | 19,4 | 0,21 |
| LogReg | 0,66 | 0,846 | 0,642 | 0,669 | 0,655 | 〃 | 〃 | 〃 | 〃 | 〃 |
| KNN | 0,5 | 0,907 | 0,945 | 0,612 | 0,743 | 0,912 [0,903–0,922] | 0,846 | 0,079 | 18,2 | 0,11 |
| KNN | 0,37 | 0,908 | 0,851 | 0,703 | 0,770 | 〃 | 〃 | 〃 | 〃 | 〃 |
| RF | 0,5 | 0,937 | 0,973 | 0,732 | 0,835 | 0,942 [0,934–0,949] | 0,900 | 0,054 | 26,3 | 15,87 |
| RF | 0,46 | 0,937 | 0,962 | 0,741 | 0,837 | 〃 | 〃 | 〃 | 〃 | 〃 |
| XGBoost | 0,5 | 0,924 | 0,835 | 0,814 | 0,824 | **0,954 [0,947–0,960]** | **0,913** | 0,062 | 12,2 | 4,49 |
| **XGBoost** | **0,69** | **0,938** | **0,953** | **0,751** | **0,840** | 〃 | 〃 | 〃 | 〃 | 〃 |

- Tahmin süresi: tek satırlık başvuru, ön işleme dahil, 1000 çağrının medyanı. Dummy'nin de ≈ 15 ms sürmesi, sürenin çoğunun modelde değil pandas ön işlemesinde geçtiğini gösteriyor. Hepsi uygulama için fazlasıyla hızlı.
- Fit süresi: seçilen adayın CV'deki ortalama eğitim süresi (train'in 4/5'i, tek çekirdek).
- XGBoost karışıklık matrisleri:
  - 0,5 eşiğinde: TP 1.154, FP 228, FN 264, TN 4.836.
  - 0,69 eşiğinde: TP 1.065, FP 52, FN 353, TN 5.012.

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

## 6. Kalibrasyon (en iyi model; `reports/evaluation/calibration_xgb.csv`, `calibration_xgb.png`)

- Brier (test) **0,0620**.
  - Bilgisiz referans (herkese train temerrüt oranı): 0,1709 → Brier skill 0,637.
  - Train OOF Brier: 0,0643.
- Ortalama skor **0,293**, gerçek temerrüt oranı **0,219**. En büyük kutu sapması 0,232.
- Orta bölgede model riski yaklaşık iki kat yüksek söylüyor (test kutuları):

| Ortalama skor | 0,038 | 0,073 | 0,116 | 0,176 | 0,265 | 0,416 | 0,837 |
|---|---|---|---|---|---|---|---|
| Gerçekleşen oran | 0,022 | 0,020 | 0,035 | 0,062 | 0,113 | 0,184 | 0,747 |

- **Neden:** `scale_pos_weight = 3,57`. Temerrütler eğitimde 3,57 kat ağırlık aldığı için log-odds yukarı kayıyor. Aynı sapma train OOF'ta da var, yani sistematik; test şansı değil.
- **Kalibrasyon tahmini** (yalnızca train OOF, 5 katlı CV; test kullanılmadı):

| | Brier | ROC-AUC | Ortalama skor | Maks. kutu sapması |
|---|---|---|---|---|
| Ham skor | 0,0643 | 0,948 | 0,291 | 0,203 |
| Kapalı form (odds / 3,57) | 0,0536 | 0,948 | 0,201 | 0,065 |
| Platt (sigmoid) | 0,0531 | 0,948 | 0,219 | 0,017 |
| Isotonic | 0,0529 | 0,947 | 0,219 | 0,008 |

- Karar 5 bekliyor: kalibre etmek ya da "risk skoru" ifadesi (bkz. `PLAN.md` Aşama 6).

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

## 8. Hata analizi (XGBoost, eşik 0,69; `reports/evaluation/error_*.csv`)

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
| Medyan model skoru | 0,346 | 0,993 | 0,088 |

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
- **FN'lerin %50,7'sinin skoru F2 eşiğinin (0,34) üstünde.** Daha düşük bir eşikle yakalanırlardı; bedeli daha çok yanlış alarm olurdu.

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
XGBoost'ta eşik 0,5 → 0,69 değişince:
- Precision 0,835 → 0,953, recall 0,814 → 0,751, F1 0,824 → 0,840.
- Yanlış alarm 228 → 52, ama kaçırılan temerrüt 264 → 353.

Eşiğin 0,5'in üstüne çıkması `scale_pos_weight`'in skorları yukarı kaydırmasını geri alıyor. F1 eşiği "riskli" dediğinin %95'inin gerçekten temerrüde düştüğü, iyi müşterinin yalnızca %1'ini reddeden temkinli bir çalışma noktası. Kaçırılan temerrüt banka için reddedilen iyi müşteriden çok daha pahalıysa F2 eşiği (0,34) daha uygun: OOF'ta recall 0,862, precision 0,671. Eşik bir iş kararıdır, modelin değil.

**4. En etkili özellikler hangileri, EDA bulgularıyla tutarlı mı?**
Permutation importance ve SHAP aynı üçlüyü veriyor: kredi/gelir oranı, yıllık gelir, kredi notu. Ardından konut durumu (kiracı ↑, ev sahibi ↓) ve kredi amacı geliyor. Bu, EDA'daki en güçlü sinyallerle tutarlı: notun tekdüze artan riski, 0,30 oran eşiği, kiracı/ev sahibi farkı.

Uyuşmayan iki özellik var: faiz oranı ve geçmiş temerrüt kaydı. EDA'da hedefle ilişkiliydiler ama modelde düşük önemde. Bilgilerinin çoğu kredi notunda zaten var (faiz–not ρ = 0,93; A/B notunda hiç geçmiş temerrüt kaydı yok). İlişkili özellikler önemi paylaşıyor.

**5. Ablation: `loan_grade` ve `loan_int_rate` çıkarılınca performans ne kadar düşüyor?**
Aynı XGBoost parametreleriyle, bankanın kendi risk değerlendirmesi olmadan:
- CV ROC-AUC 0,948 → 0,903 (−0,045).
- Test ROC-AUC 0,954 → 0,910 (−0,044, %95 GA 0,037–0,052).
- Test PR-AUC 0,913 → 0,825.

Not anlamlı ek bilgi taşıyor, ama model yalnızca başvuranın kendi bilgisiyle de 0,90'ın üstünde kalıyor. Bu, notun kendisinin büyük ölçüde aynı başvuru bilgilerinden türetildiğini düşündürüyor.

---

## 11. Sınırlılıklar (rapor §10 için)

- **Simüle veri izleri:** A/B notunda hiç geçmiş temerrüt kaydı yok; `loan_percent_income` 429 satırda hedefe bağlı sapma içeriyor (ham sütun kullanılmadı).
- **Eksiklik bayrağı:** kaldırıldı (katkı gürültü düzeyinde). SMOTE denendi, kullanılmadı; SMOTENC denenmedi.
- **HPO iyimserliği:** aynı katlar hem seçim hem raporlama için kullanıldı. Testte görünmedi (bkz. §5); iç içe CV yapılmadı.
- **Kalibrasyon:** sınıf ağırlıkları skorları kaydırıyor; ham skor olasılık gibi okunmamalı (Karar 5).
- **Kaçırılan temerrütler:** düşük oranlı, iyi notlu başvurular; veri setinde onları ayıracak bilgi yok.
- **Arama uzayının sınırı:** KNN'nin en iyi k'sı ızgaranın sınırında (31); XGBoost'un en iyi iki adayı ≈ 1000 ağaç. Daha geniş uzay biraz daha iyi sonuç verebilirdi.
- **Zaman boyutu yok:** veri tek kesit; ekonomik koşullar değişince başarının korunup korunmayacağı test edilemedi.
