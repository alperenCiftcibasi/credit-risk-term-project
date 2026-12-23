# KrediRisk: Makine Öğrenmesi ile Kredi Temerrüt Riski Tahmini

Introduction to Machine Learning dersi dönem projesi. Kredi başvuru bilgilerinden
temerrüt (`loan_status`) olasılığını tahmin eden modeller ve bir Streamlit web uygulaması.

- **Veri seti:** [Kaggle: Credit Risk Dataset](https://www.kaggle.com/datasets/laotse/credit-risk-dataset) (CC0). Ayrıntılar: [`data/README.md`](data/README.md)
- **Yol haritası:** [`PLAN.md`](PLAN.md)
- **Canlı demo:** [credit-risk-term-project.streamlit.app](https://credit-risk-term-project.streamlit.app/)

> Bu README proje ilerledikçe tamamlanacak (sonuçlar, ekran görüntüleri).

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

## Uygulamayı çalıştırma

Repo kökünde, sanal ortam etkinken:

```bash
streamlit run app/Home.py
```

Tarayıcıda `http://localhost:8501` açılır. Uygulama eğitim yapmaz; `models/` altındaki kayıtlı
modelleri ve `models/metrics.json`'u okur. Streamlit Community Cloud'da da giriş dosyası `app/Home.py`'dir.

- `app/Home.py`: yalnızca yönlendirici (`st.navigation`, Türkçe sayfa başlıkları).
- `app/app_pages/`: sayfalar: **Ana Sayfa**, **Veri Keşfi**, **Model Karşılaştırma**, **Kredi Risk Tahmini**.
- `app/utils.py`: önbellekli yükleme, form doğrulama, risk bantları (eşiklerden), hazır profiller.
- Model Karşılaştırma sayfası eğri ve olasılıkları hesaplamaz; `python -m src.evaluate`'in yazdığı
  `reports/evaluation/roc_curves.csv`, `pr_curves.csv` ve `test_probabilities.csv` dosyalarını okur.

### Streamlit Community Cloud'a deploy

Uygulama yalnızca repodaki dosyaları okur (`models/*.joblib`, `models/*.json`, `reports/`,
`data/raw/credit_risk_dataset.csv`); Cloud'da eğitim ya da Kaggle indirmesi gerekmez, secret gerekmez.

1. Değişiklikleri `main` dalına push edin (`models/` ve `reports/` dahil; en büyük dosya `models/rf.joblib` ≈ 20 MB).
2. [share.streamlit.io](https://share.streamlit.io) → **Create app** → GitHub reposu `credit-risk-term-project`, dal `main`.
3. **Main file path:** `app/Home.py`.
4. **Advanced settings → Python version:** 3.12 (yerel ortamla aynı). Bağımlılıklar kökteki
   `requirements.txt`'ten kurulur (yalnızca uygulama/eğitim paketleri, `==` ile sabit).
5. **Deploy**. Açılan adresi yukarıdaki "Canlı demo" satırına yazın.

Deploy öncesi yerel kontrol (Aşama 7): yalnızca `requirements.txt` kurulu temiz bir venv'de uygulama
headless başlatıldı, `/_stcore/health` 200 döndü ve dört sayfa hatasız açıldı; eksik paket çıkmadı.

> Eğitim amaçlı bir projedir; gerçek kredi kararı için kullanılmamalıdır.
