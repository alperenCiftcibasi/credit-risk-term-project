# CLAUDE.md — KrediRisk (ML Dönem Projesi)

## Bağlam
- Introduction to Machine Learning dersi dönem projesi, bireysel. Son teslim **25 Aralık 2026, 14.00**.
- Kaggle `laotse/credit-risk-dataset` ile kredi temerrüt (`loan_status`) tahmini, ardından Streamlit web uygulaması.
- **Tüm yol haritası `PLAN.md` dosyasında.** Aşamaları sırayla uygula; her aşama bitince `PLAN.md`'deki "Çıktılar" listesini kontrol et.
- Değerlendirmede 15 puan "teknik hakimiyet": öğrenci her yöntemi açıklayabilmeli. Her aşamanın sonunda ne yaptığını ve **neden** öyle yaptığını 3–5 maddede özetle. Alternatifi olan kararları (ör. imputation yöntemi) kısaca gerekçelendir.

## Ortam
- WSL2 Ubuntu, Python 3.11, sanal ortam `.venv` (`source .venv/bin/activate`)
- Veri: `data/raw/credit_risk_dataset.csv` (`kagglehub` ile indirilir; `~/.kaggle` hazır)

## Komutlar
- Eğitim (tüm modeller + HPO + kayıt): `python -m src.train`
- Değerlendirme / grafikler: `python -m src.evaluate`
- Uygulama: `streamlit run app/Home.py`
- Test: `pytest -q`

## Kurallar
- `RANDOM_STATE = 42` her yerde (`src/config.py`).
- Öğrenilen her dönüşüm (imputer, scaler, encoder) **sklearn `Pipeline` / `ColumnTransformer` içinde** olacak. Pipeline dışında `fit` yok. Test seti sadece final değerlendirmede bir kez kullanılır.
- Model seçimi ve eşik seçimi train üzerindeki CV / out-of-fold tahminlerle yapılır, asla test setiyle yapılmaz.
- Kaydedilen modeller ön işleme dahil tam pipeline'dır: `models/<ad>.joblib` (`compress=3`). Dosya başına **< 50 MB**.
- Streamlit uygulaması **eğitim yapmaz**; `models/` ve `reports/figures/` altındakileri okur. Yollar `pathlib` ile `__file__`'a göre kurulur.
- İsimlendirme: kod, değişken ve dosya adları İngilizce. Docstring/yorumlar ve **tüm arayüz metinleri Türkçe**.
- Grafikler `reports/figures/` altına PNG olarak kaydedilir, başlık ve eksen etiketleri Türkçe olur.
- Notebook'lar çıktılarıyla birlikte kaydedilir. Ağır mantık `src/` içinde durur, notebook'lar oradan çağırır.
- `requirements.txt` sürümleri sabit tutulur. Yeni paket eklenirse oraya da eklenir.
- Büyük veya üretilen gereksiz dosyalar (`.venv`, `__pycache__`, `.ipynb_checkpoints`) commit edilmez.

## Bitti tanımı (her aşama için)
1. Kod hatasız çalışıyor; ilgili komut baştan sona koşuyor.
2. PLAN.md'deki çıktılar oluşmuş.
3. Kullanıcıya kısa "ne / neden" özeti verilmiş.
4. Anlamlı bir mesajla commit atılmış.
