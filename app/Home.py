"""KrediRisk Streamlit uygulamasının giriş noktası: yalnızca yönlendirici.

Çalıştırma (repo kökünden):  streamlit run app/Home.py
Streamlit Community Cloud giriş dosyası da budur.

Neden yönlendirici (``st.navigation``)?
- Eski ``pages/`` klasörü yönteminde Streamlit menüde ana dosyanın adını gösterir ("Home").
  ``st.navigation`` ile her sayfanın menü başlığı Türkçe verilir ("Ana Sayfa").
- Sayfa dosyaları ``app/app_pages/`` altında. Klasör bilerek ``pages/`` adında DEĞİL: Streamlit o
  adı eski otomatik keşif için ayırır; ``st.navigation`` ile birlikte kullanılırsa çakışır.
- Bu dosya her çalıştırmada önce çalışır, sonra seçilen sayfayı çalıştırır (``pg.run()``).
  Burada ağır iş yapılmaz; yükleme önbellekli olarak sayfalarda (``app/utils.py``) yapılır.
"""

from pathlib import Path

import streamlit as st

PAGES_DIR = Path(__file__).resolve().parent / "app_pages"

st.set_page_config(page_title="KrediRisk", page_icon=":material/credit_score:", layout="wide")

# "Veri Keşfi" ve "Model Karşılaştırma" sayfaları yazılınca bu listeye, Ana Sayfa ile Kredi Risk
# Tahmini arasına eklenecek.
pg = st.navigation([
    st.Page(PAGES_DIR / "ana_sayfa.py", title="Ana Sayfa", icon=":material/home:", default=True),
    st.Page(PAGES_DIR / "kredi_risk_tahmini.py", title="Kredi Risk Tahmini", icon=":material/calculate:"),
])
pg.run()
