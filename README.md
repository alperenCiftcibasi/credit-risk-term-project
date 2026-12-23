# KrediRisk: Makine Öğrenmesi ile Kredi Temerrüt Riski Tahmini

**Hazırlayan:** Alperen Çiftcibaşı (bireysel) · **Ders:** Introduction to Machine Learning, dönem projesi

- **Canlı demo:** [credit-risk-term-project.streamlit.app](https://credit-risk-term-project.streamlit.app/)
- **Rapor:** [`reports/rapor.pdf`](reports/rapor.pdf)
- **Veri seti:** [Kaggle: Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (CC0). Ayrıntılar: [`data/README.md`](data/README.md)

> Canlı uygulama bir süre kullanılmadığında uyku moduna geçer. Açılışta çıkan düğmeyle uyandırılır.

## Problem

Bir kredi başvurusunun temerrüde düşüp düşmeyeceği (`loan_status`), başvuru anında bilinen 11 özellikten
tahmin edilir: yaş, gelir, konut durumu, çalışma süresi, kredi amacı, notu, tutarı, faizi, kredi/gelir oranı,
geçmiş temerrüt kaydı ve kredi geçmişi. Veri 32.581 başvurudan oluşur ve temerrüt oranı %21,8'dir. Dengesiz
sınıflar yüzünden ana metrik accuracy değil **ROC-AUC**'dir.

## Sonuçlar

Test seti: 6.482 başvuru. Her model kendi F1 eşiğiyle değerlendirildi. Model, hiperparametre ve eşik seçimi
yalnızca eğitim verisindeki 5 katlı çapraz doğrulamayla yapıldı.

| Model | ROC-AUC [%95 GA] | PR-AUC | Precision | Recall | F1 | Brier |
|---|---|---|---|---|---|---|
| Dummy (hep "sorunsuz") | 0,500 | 0,219 | 0,000 | 0,000 | 0,000 | 0,219 |
| Lojistik Regresyon | 0,876 [0,866–0,886] | 0,707 | 0,642 | 0,669 | 0,655 | 0,105 |
| KNN | 0,912 [0,903–0,922] | 0,846 | 0,851 | 0,703 | 0,770 | 0,079 |
| Random Forest | 0,942 [0,934–0,949] | 0,900 | **0,962** | 0,741 | 0,837 | 0,053 |
| **XGBoost** | **0,954 [0,947–0,960]** | **0,913** | 0,953 | **0,751** | **0,840** | **0,050** |

XGBoost ile Random Forest arasındaki ROC-AUC farkı +0,012'dir (eşleşik bootstrap, %95 GA [+0,008, +0,015]).

## Uygulama

| Tahmin sonucu ve nedenleri | Eşik gezgini |
|---|---|
| ![Kredi Risk Tahmini sayfası: olasılık, karar ve SHAP açıklaması](reports/figures/app_tahmin_sonuc.png) | ![Model Karşılaştırma sayfası: eşik gezgini](reports/figures/app_esik_gezgini.png) |

![Veri Keşfi sayfası: özet kartlar, filtreler ve EDA bulguları](reports/figures/app_veri_kesfi.png)

- **Ana Sayfa:** problem, ana sonuçlar, kullanım rehberi.
- **Veri Keşfi:** filtreler, dağılımlar, kategori başına temerrüt oranları, not × konut ısı haritası.
- **Model Karşılaştırma:** test metrikleri, ROC/PR eğrileri, eşik gezgini, kalibrasyon, SHAP özeti.
- **Kredi Risk Tahmini:** başvuru formu, temerrüt olasılığı, dört modelin kararı, kararın SHAP açıklaması.

## Kullanılan yöntemler

- **Temizlik:** 165 tekrarlı satır ve 7 imkânsız değer silindi (%0,53).
- **Sızıntı önleme:** öğrenilen her dönüşüm scikit-learn `Pipeline` içinde, yalnızca eğitim katlarına uydurulur.
  Hedefe bağlı iz taşıyan `loan_percent_income` sütunu kullanılmaz; oran tutar ÷ gelir olarak hesaplanır.
- **Eksik değer:** faiz, aynı kredi notunun medyanıyla; çalışma süresi genel medyanla doldurulur.
- **Modeller:** Lojistik Regresyon, KNN, Random Forest, XGBoost ve referans olarak Dummy.
- **Hiperparametre araması:** `GridSearchCV` ve `RandomizedSearchCV`, 5 katlı stratified CV, 710 eğitim.
- **Eşik seçimi:** out-of-fold tahminlerde F1 (temkinli) ve F2 (riski kaçırmama) eşikleri.
- **Kalibrasyon:** sınıf ağırlığı kullanan üç modelde Platt yöntemi.
- **Açıklanabilirlik:** SHAP ve permutation importance.

## Kurulum

Python 3.12 ile test edildi. Repo kökünde:

```bash
# 1) Sanal ortam
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\activate
# Windows (Git Bash):    source .venv/Scripts/activate
# Linux / macOS:         source .venv/bin/activate

# 2) Paketler (uygulama + eğitim + geliştirme araçları)
pip install -r requirements-dev.txt

# 3) Uygulama: http://localhost:8501
streamlit run app/Home.py
```

Yalnızca uygulamayı çalıştırmak için `pip install -r requirements.txt` yeterlidir. Eğitilmiş modeller repoda
olduğundan önce eğitim yapmak gerekmez. Sürümler `==` ile sabittir; farklı bir scikit-learn sürümü kayıtlı
modelleri açamayabilir.

## Sonuçları yeniden üretme

| Komut | Ne yapar | Süre |
|---|---|---|
| `python -m src.download_data --force` | Veriyi Kaggle'dan yeniden indirir (CSV zaten repoda) | |
| `python -m src.data` | Temizlik ve eğitim/test ayrımı özeti | |
| `python -m src.baseline` | Varsayılan modeller, eksiklik bayrağı ve dengeleme deneyleri | |
| `python -m src.train` | Hiperparametre araması, eşikler, kalibrasyon, model kaydı | ≈ 11 dk |
| `python -m src.evaluate` | Test metrikleri, grafikler, `models/metrics.json` | ≈ 2 dk |
| `python -m src.build_report` | `reports/rapor.html` dosyasını PDF'e çevirir (Edge ya da Chrome gerekir) | |
| `pytest -q` | 159 test | ≈ 1 dk |

## Proje yapısı

```
app/            Streamlit uygulaması (giriş: Home.py, sayfalar: app_pages/)
data/raw/       Veri seti (CSV)
models/         Eğitilmiş modeller (.joblib), eşikler, metrikler, en iyi parametreler
notebooks/      01_eda.ipynb, 02_modeling.ipynb (çıktılarıyla)
reports/        rapor.pdf, grafikler, CV ve test sonuç tabloları
src/            Veri, ön işleme, eğitim, kalibrasyon, değerlendirme, açıklama kodu
tests/          Birim testleri ve uygulama testleri
PLAN.md         Yol haritası ve gerekçeli kararlar
```

## Deploy (Streamlit Community Cloud)

[share.streamlit.io](https://share.streamlit.io) → **Create app** → bu repo, dal `main`, giriş dosyası `app/Home.py`,
**Advanced settings** altında Python 3.12. Paketler `requirements.txt`'ten kurulur; secret gerekmez.

## Yapay zeka araçları beyanı

Projenin geliştirilmesinde ve raporun hazırlanmasında Claude / Claude Code kullanıldı. Yöntem seçimleri ve kodun
mantığı öğrenci tarafından anlaşılmış ve doğrulanmıştır.

> Eğitim amaçlı bir projedir; gerçek kredi kararı için kullanılmamalıdır.
