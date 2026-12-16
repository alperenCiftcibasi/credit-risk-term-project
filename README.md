# KrediRisk: Makine Öğrenmesi ile Kredi Temerrüt Riski Tahmini

Introduction to Machine Learning dersi dönem projesi. Kredi başvuru bilgilerinden
temerrüt (`loan_status`) olasılığını tahmin eden modeller ve bir Streamlit web uygulaması.

- **Veri seti:** [Kaggle: Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (CC0). Ayrıntılar: [`data/README.md`](data/README.md)
- **Yol haritası:** [`PLAN.md`](PLAN.md)

> Bu README proje ilerledikçe tamamlanacak (sonuçlar, canlı demo linki, ekran görüntüleri).

## Kurulum

Python 3.12 ile test edildi. Repo kökünde:

```bash
# 1) Sanal ortam
python -m venv .venv
# Windows (PowerShell):  .venv\Scripts\activate
# Windows (Git Bash):    source .venv/Scripts/activate
# Linux / macOS:         source .venv/bin/activate

# 2) Paketler: tek komut (uygulama + eğitim + geliştirme araçları)
pip install -r requirements-dev.txt
```

| Dosya | İçerik | Ne zaman |
|---|---|---|
| `requirements.txt` | Uygulama ve eğitim paketleri (pandas, scikit-learn, xgboost, streamlit, ...) | Sadece uygulamayı çalıştırmak / deploy (Streamlit Cloud bunu kurar) |
| `requirements-dev.txt` | `-r requirements.txt` + pytest, ipykernel, nbconvert | Lokal geliştirme: test, notebook |

Tüm sürümler sabittir (`==`). Eğitimde ve uygulamada aynı scikit-learn sürümü kullanılmalıdır;
aksi halde kaydedilmiş model dosyaları açılmayabilir.

## Veri

CSV repoda bulunur (`data/raw/credit_risk_dataset.csv`). Kaggle'dan yeniden indirmek ve doğrulamak için:

```bash
python -m src.download_data --force
```
