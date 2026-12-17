"""Ana Sayfa: problem, veri seti, en iyi modelin test sonuçları ve kullanım rehberi.

Metrik kartlarındaki sayılar ``models/metrics.json``'dan okunur (Aşama 6, test seti, tek seferlik
değerlendirme); burada hesaplanmaz ve elle yazılmaz.
"""

import streamlit as st

from utils import (
    KAGGLE_URL,
    MODEL_LABELS,
    PAGES_DIR,
    fmt_dec,
    fmt_int,
    footer,
    load_metrics,
    main_model_name,
)

metrics = load_metrics()
best = main_model_name()
result = metrics["models"][best]
at_threshold = result["at_threshold"]
ci_low, ci_high = result["roc_auc_ci95"]

st.title("KrediRisk: Kredi Temerrüt Riski Tahmini")
st.markdown(
    "Bir kredi başvurusunun, başvuru anındaki bilgilere (yaş, gelir, konut durumu, kredi notu, tutar, "
    "faiz…) bakarak **temerrüde düşüp düşmeyeceğini** (`loan_status` = 1) tahmin ediyoruz. "
    "Model bir olasılık üretir; bu olasılık train verisinden seçilen bir eşikle "
    "\"Onay önerilir\" ya da \"Riskli\" kararına çevrilir. "
    f"Veri seti: [Kaggle: Credit Risk Dataset]({KAGGLE_URL}) (32.581 başvuru, CC0 lisans)."
)

st.subheader("Test sonuçları")
cards = st.columns(5)
cards[0].metric("En iyi model", MODEL_LABELS[best], border=True,
                help="Aşama 5'te tuned CV ROC-AUC'si en yüksek model (seçimde test seti kullanılmadı). "
                     "Olasılıkları Platt ile kalibre edildi.")
cards[1].metric("Test ROC-AUC", fmt_dec(result["roc_auc"], 3), border=True,
                help=f"%95 güven aralığı (bootstrap): {fmt_dec(ci_low, 3)}–{fmt_dec(ci_high, 3)}. "
                     "Rastgele seçilen bir temerrüdün, rastgele seçilen sorunsuz bir başvurudan daha yüksek "
                     "olasılık alma şansı.")
cards[2].metric("Test PR-AUC", fmt_dec(result["pr_auc"], 3), border=True,
                help="Precision–recall eğrisinin altındaki alan. Dengesiz veride ROC-AUC'den daha katıdır: "
                     f"rastgele tahmin, temerrüt oranı kadar ({fmt_dec(metrics['test_positive_rate'], 3)}) alır.")
cards[3].metric("Precision (eşikte)", fmt_dec(at_threshold["precision"], 3), border=True,
                help=f"Seçilen eşikte ({fmt_dec(result['threshold'], 3)}) \"Riskli\" denen başvuruların gerçekten "
                     "temerrüde düşen payı.")
cards[4].metric("Recall (eşikte)", fmt_dec(at_threshold["recall"], 3), border=True,
                help=f"Seçilen eşikte ({fmt_dec(result['threshold'], 3)}) gerçek temerrütlerin \"Riskli\" diye "
                     "yakalanan payı.")
st.caption(
    f"Test seti: {fmt_int(metrics['test_rows'])} başvuru; model seçiminde ve eşik seçiminde hiç kullanılmadı, "
    f"yalnızca bu sonuçları raporlamak için bir kez kullanıldı. Seçilen eşik {fmt_dec(result['threshold'], 3)} "
    "(temkinli, F1 eşiği) train verisinin çapraz doğrulama (OOF) tahminlerinden seçildi."
)

st.subheader("Nasıl kullanılır?")
st.page_link(PAGES_DIR / "kredi_risk_tahmini.py", label="Kredi Risk Tahmini", icon=":material/calculate:")
st.markdown(
    "- Başvuru bilgilerini girin ya da üstteki **hazır profillerden** birini seçin; "
    "\"Tahmin et\" ile sonuç gelir.\n"
    f"- **Sonuç:** {MODEL_LABELS[best]} modelinin temerrüt olasılığı, risk seviyesi (Düşük / Orta / Yüksek) "
    "ve seçtiğiniz eşiğe göre karar. **Temkinli** eşik iyi müşteriyi nadiren reddeder; "
    "**riski kaçırmama** eşiği daha çok temerrüt yakalar.\n"
    "- **Dört model yan yana:** aynı başvuruya Lojistik Regresyon, KNN, Random Forest ve XGBoost ne diyor.\n"
    "- **Bu karar neden?** Başvurudaki her özelliğin riski ne kadar artırdığı ya da azalttığı (SHAP).\n"
    "- Bir değer eğitim verisinin olağan aralığı dışındaysa sarı bir uyarı çıkar; tahmin yine yapılır "
    "ama daha az güvenilirdir.\n"
    "- **Veri Keşfi** (değişkenlerin dağılımı ve temerrüt oranları) ve **Model Karşılaştırma** "
    "(metrikler, ROC/PR eğrileri) sayfaları bir sonraki adımda eklenecek."
)

footer()
