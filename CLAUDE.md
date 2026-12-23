# CLAUDE.md — KrediRisk (ML Dönem Projesi)

## Bağlam
- Introduction to Machine Learning dersi dönem projesi, bireysel. Son teslim **25 Aralık 2026, 14.00**.
- Kaggle `laotse/credit-risk-dataset` ile kredi temerrüt (`loan_status`) tahmini, ardından Streamlit web uygulaması.
- **Tüm yol haritası `PLAN.md` dosyasında.** Aşamaları sırayla uygula; her aşama bitince `PLAN.md`'deki "Çıktılar" listesini kontrol et.
- Değerlendirmede 15 puan "teknik hakimiyet": öğrenci her yöntemi açıklayabilmeli. Her aşamanın sonunda ne yaptığını ve **neden** öyle yaptığını 3–5 maddede özetle. Alternatifi olan kararları (ör. imputation yöntemi) kısaca gerekçelendir.

## Ortam
- Windows 11, Python 3.12 (`C:\Python312\python.exe`), sanal ortam `.venv`
  - Etkinleştirme: PowerShell'de `.venv\Scripts\activate`, Git Bash'te `source .venv/Scripts/activate`
  - venv'i `C:\Python312\python.exe -m venv .venv` (ya da `py -3.12 -m venv .venv`) ile kur. Windows'ta çıplak `python3` MSYS2/MinGW Python'una gidiyor, onu kullanma.
- Deploy hedefi Streamlit Community Cloud (Linux): kod ve `requirements.txt` hem Windows'ta hem Linux'ta çalışmalı.
- Veri: `data/raw/credit_risk_dataset.csv` (`kagglehub` ile indirilir, lisans CC0 olduğu için repoda). Kaggle kimliği Windows'taki `KAGGLE_API_TOKEN` ortam değişkeninden okunuyor.

## Komutlar
- Kurulum (uygulama + geliştirme araçları): `pip install -r requirements-dev.txt`
- Veri indirme / doğrulama: `python -m src.download_data` (`--force` ile yeniden indirir)
- Temizlik + split özeti (`reports/cleaning_log.json` yazar): `python -m src.data`
- Baseline CV + bayrak/dengesizlik deneyleri (`reports/*_cv.csv`, boxplot): `python -m src.baseline`
- Eğitim (tüm modeller + HPO + kayıt + kalibrasyon, ≈ 11 dk, ilerleme `reports/logs/hpo.log`): `python -m src.train`
- HPO tabloları/grafikleri (yeniden eğitmeden): `python -m src.hpo_report`
- Kalibrasyon (Karar 5, yalnızca train, ≈ 1 dk; `src.train` sonunda da çalışır): `python -m src.calibration`
- Değerlendirme (test seti tek seferlik, ≈ 2 dk; `models/metrics.json`, `reports/evaluation/`, grafikler): `python -m src.evaluate` (`--skip-ablation` ile daha kısa)
- Rapor PDF'i (`reports/rapor.html` → `reports/rapor.pdf`, Edge/Chrome gerekir): `python -m src.build_report`
- Uygulama: `streamlit run app/Home.py`
- Test: `pytest -q`

## Kurallar
- `RANDOM_STATE = 42` her yerde (`src/config.py`).
- Öğrenilen her dönüşüm (imputer, scaler, encoder) **sklearn `Pipeline` / `ColumnTransformer` içinde** olacak. Pipeline dışında `fit` yok. Test seti sadece final değerlendirmede bir kez kullanılır.
- Model seçimi ve eşik seçimi train üzerindeki CV / out-of-fold tahminlerle yapılır, asla test setiyle yapılmaz.
- Kaydedilen modeller ön işleme dahil tam pipeline'dır: `models/<ad>.joblib` (`compress=3`). Dosya başına **< 50 MB**.
- Streamlit uygulaması **eğitim yapmaz**; `models/` ve `reports/figures/` altındakileri okur.
- Yollar **her yerde** `pathlib` ile `__file__`'a göre kurulur (ortak yollar `src/config.py`'de). Windows'a özgü yol yazımı (`\` ayracı, `C:\...` gibi mutlak yollar) kodda kullanılmaz.
- İsimlendirme: kod, değişken ve dosya adları İngilizce. Docstring/yorumlar ve **tüm arayüz metinleri Türkçe**.
- Grafikler `reports/figures/` altına PNG olarak kaydedilir, başlık ve eksen etiketleri Türkçe olur.
- Notebook'lar çıktılarıyla birlikte kaydedilir. Ağır mantık `src/` içinde durur, notebook'lar oradan çağırır.
- Paket sürümleri `==` ile sabit tutulur ve yalnızca **doğrudan kullanılan** paketler yazılır (`pip freeze` ile üretilmez; Windows'a özgü alt bağımlılıklar Linux kurulumunu bozar). Uygulama/eğitim paketleri `requirements.txt`'e, geliştirme araçları (pytest, ipykernel, nbconvert) `requirements-dev.txt`'e eklenir. `requirements-dev.txt` ilk satırda `-r requirements.txt` ile uygulama paketlerini de içerir.
- Büyük veya üretilen gereksiz dosyalar (`.venv`, `__pycache__`, `.ipynb_checkpoints`) commit edilmez.

## Bitti tanımı (her aşama için)
1. Kod hatasız çalışıyor; ilgili komut baştan sona koşuyor.
2. PLAN.md'deki çıktılar oluşmuş.
3. Kullanıcıya kısa "ne / neden" özeti verilmiş.
4. Anlamlı bir mesajla commit atılmış.
