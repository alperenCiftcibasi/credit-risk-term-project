"""Kredi Risk Tahmini: başvuru formu → kalibre XGBoost olasılığı, risk seviyesi, karar,
dört modelin kararı ve "Bu karar neden?" açıklaması.

Akış (Streamlit her etkileşimde bu betiği baştan çalıştırır):
1. Hazır profil butonu ya da "Tahmin et" bir CALLBACK çalıştırır. Callback'ler betikten ÖNCE çalışır:
   başvuruyu doğrular ve geçerliyse ``st.session_state[APPLICATION_KEY]``'e yazar.
2. Betik formu çizer; session state'te geçerli bir başvuru varsa sonucu çizer. Sonuç formun dışında
   tutulduğu için eşik seçimi (radio) değişince form yeniden gönderilmeden karar güncellenir.

Kredi notu neden formun dışında?
- ``st.form`` içindeki alanlar form gönderilene kadar betiği yeniden çalıştırmaz ve form içinde
  ``on_change`` callback'i yasaktır. Not değişince faiz alanının o notun train medyanıyla dolması
  için not, formun hemen üstünde ve ``on_change`` callback'li bir selectbox. Callback, faiz
  alanının KEY'ine yazar: key'li bir widget'ın değeri session state'tedir; yalnızca ``value=``
  varsayılanını değiştirmek onu güncellemez.

Model girdisi = formdaki 10 ham alan. ``loan_percent_income`` sorulmaz: pipeline'ın ilk adımı
tutar ÷ gelir olarak hesaplar (Karar 1); ekrandaki oran da aynı fonksiyondan gelir.
"""

import pandas as pd
import streamlit as st

from src.baseline import fmt_signed
from src.explain import explain_row
from src.preprocessing import compute_loan_percent_income
from utils import (
    APPLICATION_KEY,
    DEFAULT_APPLICATION,
    ERRORS_KEY,
    GRADE_ORDER,
    HOME_OPTIONS,
    INTENT_OPTIONS,
    LABELS_TR,
    MODEL_LABELS,
    PROFILE_KEY,
    PROFILES,
    RAW_FEATURES,
    THRESHOLD_CHOICES,
    THRESHOLD_KEY,
    TOP_CONTRIBUTIONS,
    TUNED_MODELS,
    UNCALIBRATED_NOTE,
    application_frame,
    category_label,
    contribution_figure,
    decision_label,
    expected_defaults_sentence,
    fmt_dec,
    fmt_pct,
    footer,
    format_feature_value,
    gauge_figure,
    grade_rate_medians,
    load_explainer,
    load_metrics,
    load_models,
    load_thresholds,
    main_model_name,
    model_threshold,
    out_of_range,
    risk_bands,
    risk_level,
    train_ranges,
    validate_application,
)

models = load_models()
metrics = load_metrics()
thresholds = load_thresholds()
best = main_model_name()
medians = grade_rate_medians()
ranges = train_ranges()

THRESHOLD_SHORT = {"f1": "temkinli, F1", "f2": "riski kaçırmama, F2"}  # tablo notu için kısa ad


# ---------------------------------------------------------------------------
# Session state ve callback'ler
# ---------------------------------------------------------------------------
def init_form_state() -> None:
    """İlk açılışta form alanlarının değerleri (key'ler özellik adlarının kendisi)."""
    for key, value in DEFAULT_APPLICATION.items():
        st.session_state.setdefault(key, value)
    st.session_state.setdefault("loan_int_rate", medians[st.session_state["loan_grade"]])
    st.session_state.setdefault(THRESHOLD_KEY, "f1")


def on_grade_change() -> None:
    """Not değişti: faiz alanına o notun train medyanını yaz (kullanıcı sonra değiştirebilir)."""
    st.session_state["loan_int_rate"] = medians[st.session_state["loan_grade"]]


def load_profile(key: str) -> None:
    """Hazır profili forma yükle ve tahmini hemen göster.

    Not ve faiz session state'e BİRLİKTE yazılır: profilin gerçek faizi notun medyanından farklı
    olabilir; ikisi aynı callback'te yazıldığı için formda tutarlı görünürler (on_change çalışmaz,
    çünkü o yalnızca kullanıcı etkileşiminde tetiklenir).
    """
    values = PROFILES[key]["values"]
    for col, value in values.items():
        st.session_state[col] = value
    st.session_state[APPLICATION_KEY] = dict(values)
    st.session_state[PROFILE_KEY] = key
    st.session_state[ERRORS_KEY] = []


def submit_application() -> None:
    """"Tahmin et": formdaki değerleri doğrula; geçerliyse sonucu göstermek üzere sakla."""
    application = {col: st.session_state[col] for col in RAW_FEATURES}
    errors = validate_application(application)
    st.session_state[ERRORS_KEY] = errors
    if errors:
        st.session_state.pop(APPLICATION_KEY, None)  # hatalı başvuruya eski sonuç gösterilmez
        return
    st.session_state[APPLICATION_KEY] = application
    profile = st.session_state.get(PROFILE_KEY)
    if profile and application != PROFILES[profile]["values"]:
        st.session_state[PROFILE_KEY] = None  # kullanıcı profili değiştirdi: artık "gerçek satır" değil


def fmt_minus(value: float) -> str:
    """İki ondalıklı Türkçe sayı, negatifte tire yerine eksi işareti (−)."""
    return fmt_dec(value, 2).replace("-", "−")


def range_help(col: str) -> str:
    low, high = ranges[col]
    return f"Eğitim verisinin %1–%99 aralığı: {format_feature_value(col, low)}–{format_feature_value(col, high)}."


# ---------------------------------------------------------------------------
# Sonuç bölümü
# ---------------------------------------------------------------------------
def threshold_sentence() -> str:
    """İki eşiğin farkı (ana model, train OOF değerleri threshold.json'dan)."""
    entry = thresholds[best]
    f1, f2 = entry["at_f1_threshold"], entry["at_f2_threshold"]
    return (
        f"Temkinli eşik ({fmt_pct(f1['threshold'])}) yalnızca güçlü sinyalde \"Riskli\" der ve iyi müşteriyi "
        f"nadiren reddeder (train OOF: precision {fmt_dec(f1['precision'], 2)}, recall {fmt_dec(f1['recall'], 2)}); "
        f"riski kaçırmama eşiği ({fmt_pct(f2['threshold'])}) kaçırılan temerrüdü daha pahalı sayar, daha çok "
        f"temerrüt yakalar ama daha çok iyi müşteriyi de riskli işaretler (recall {fmt_dec(f2['recall'], 2)}, "
        f"precision {fmt_dec(f2['precision'], 2)})."
    )


def show_results(application: dict) -> None:
    row = application_frame(application)
    probs = {name: float(model.predict_proba(row)[0, 1]) for name, model in models.items()}
    p = probs[best]
    kind = st.session_state[THRESHOLD_KEY]
    threshold = model_threshold(thresholds[best], kind)
    bands = risk_bands(thresholds[best])

    st.subheader("Sonuç")
    profile = st.session_state.get(PROFILE_KEY)
    if profile:
        info = PROFILES[profile]
        st.caption(
            f"Hazır profil \"{info['label']}\": test setindeki gerçek bir başvuru (ham CSV satırı {info['row']}). "
            f"Gerçek sonuç: {'temerrüt' if info['actual'] else 'sorunsuz ödeme'}."
        )
    flags = out_of_range(application, ranges)
    if flags:
        lines = "\n".join(
            f"- {LABELS_TR[f['feature']]}: {format_feature_value(f['feature'], f['value'])} "
            f"(eğitim verisinin %1–%99 aralığı {format_feature_value(f['feature'], f['low'])}–"
            f"{format_feature_value(f['feature'], f['high'])})"
            for f in flags
        )
        st.warning(f"**Eğitim verisinin dışında, tahmin daha az güvenilir.**\n{lines}", icon=":material/warning:")

    left, right = st.columns(2, gap="large")
    with left:
        st.plotly_chart(gauge_figure(p, threshold, bands), key="gauge", config={"displayModeBar": False})
        st.markdown(f"**{expected_defaults_sentence(p)}**")
        st.caption(
            f"Temerrüt olasılığı: {MODEL_LABELS[best]} (Platt ile kalibre). Renkli bantlar risk seviyeleri, "
            "sınırları iki eşiğin kendisi (Düşük: iki eşik de onaylar, Yüksek: ikisi de reddeder); ince çizgi seçilen eşik."
        )
    with right:
        label, color, icon = risk_level(p, bands)
        st.markdown("**Risk seviyesi**")
        st.badge(label, icon=icon, color=color)
        st.radio("Eşik", options=list(THRESHOLD_CHOICES), format_func=THRESHOLD_CHOICES.get,
                 key=THRESHOLD_KEY, horizontal=True)
        decision = decision_label(p, threshold)
        relation = "≥" if p >= threshold else "<"
        message = f"**Karar: {decision}** (olasılık {fmt_pct(p)} {relation} eşik {fmt_pct(threshold)})"
        if decision == "Riskli":
            st.error(message, icon=":material/block:")
        else:
            st.success(message, icon=":material/task_alt:")
        st.caption(threshold_sentence())
        ratio = compute_loan_percent_income(application["loan_amnt"], application["person_income"])
        st.metric("Kredi / gelir oranı", fmt_dec(ratio, 2),
                  help="Formda sorulmaz: pipeline'ın ilk adımı kredi tutarı ÷ yıllık gelir olarak hesaplar "
                       "(Karar 1). Burada gösterilen değer de aynı fonksiyondan gelir.")

    st.subheader("Dört modelin kararı")
    table = pd.DataFrame([
        {
            "Model": MODEL_LABELS[name] + (" (ana model)" if name == best else ""),
            "Temerrüt olasılığı": fmt_pct(probs[name]),
            "Eşik": fmt_pct(model_threshold(thresholds[name], kind)),
            "Karar": decision_label(probs[name], model_threshold(thresholds[name], kind)),
            "Not": "Kalibre (Platt)" if metrics["models"][name]["calibrated"] else UNCALIBRATED_NOTE,
        }
        for name in TUNED_MODELS
    ])
    st.dataframe(table, hide_index=True, key="model_table")
    st.caption(
        f"Her model kendi eşiğiyle karar verir: seçilen eşik türünün ({THRESHOLD_SHORT[kind]}) o model için "
        "train OOF tahminlerinden seçilmiş değeri. Kalibre modellerin olasılığı "
        "\"100 benzer başvurudan kaçı\" diye okunabilir."
    )

    st.subheader("Bu karar neden?")
    explanation = explain_row(models[best], row, load_explainer())
    st.plotly_chart(contribution_figure(explanation.contributions), key="contributions",
                    config={"displayModeBar": False})
    hidden = explanation.contributions.iloc[TOP_CONTRIBUTIONS:]
    st.caption(
        "Katkıların birimi log-odds'tur (XGBoost'un kalibre edilmemiş ham skoru); kalibrasyon bu skorun artan "
        "bir fonksiyonu olduğu için bir katkının yönü (riski artırır / azaltır) kalibre olasılık için de geçerlidir."
    )
    st.caption(
        f"Ortalama başvurunun ham skoru {fmt_minus(explanation.base_value)}, bu başvurununki "
        f"{fmt_minus(explanation.margin)}; aradaki fark 11 özelliğin katkılarının toplamıdır (SHAP). "
        f"Grafikte en büyük {TOP_CONTRIBUTIONS} katkı var; gösterilmeyen {len(hidden)} özelliğin toplamı "
        f"{fmt_signed(hidden['shap'].sum(), 3)}."
    )


# ---------------------------------------------------------------------------
# Sayfa
# ---------------------------------------------------------------------------
init_form_state()
st.title("Kredi Risk Tahmini")
st.caption(
    f"Ana model: {MODEL_LABELS[best]} (Platt ile kalibre). Başvuru bilgilerini girip \"Tahmin et\"e basın "
    "ya da hazır profillerden birini seçin."
)

st.markdown("**Hazır profiller** (test setindeki gerçek başvurular)")
for column, (key, profile) in zip(st.columns(len(PROFILES)), PROFILES.items()):
    column.button(profile["label"], key=f"profile_{key}", on_click=load_profile, args=(key,), width="stretch")

st.subheader("Başvuru bilgileri")
grade_column, _ = st.columns(2)
grade_column.selectbox(
    LABELS_TR["loan_grade"], options=GRADE_ORDER, key="loan_grade", on_change=on_grade_change,
    help="A en düşük, G en yüksek risk. Not değişince aşağıdaki faiz alanı o notun eğitim verisindeki "
         "medyan faiziyle dolar.",
)
with st.form("application_form"):
    person, loan = st.columns(2, gap="large")
    with person:
        st.markdown("**Başvuran**")
        st.number_input(LABELS_TR["person_age"], min_value=0, step=1, key="person_age",
                        help=f"{range_help('person_age')} Kabul edilen: 18–100.")
        st.number_input("Yıllık gelir (para birimi belirsiz)", min_value=0, step=1000, key="person_income",
                        help="Veri seti para birimini belirtmiyor; değeri eğitim verisinin ölçeğinde girin. "
                             + range_help("person_income"))
        st.selectbox(LABELS_TR["person_home_ownership"], options=HOME_OPTIONS,
                     format_func=lambda v: category_label("person_home_ownership", v), key="person_home_ownership")
        st.number_input(LABELS_TR["person_emp_length"], min_value=0, step=1, key="person_emp_length",
                        help=f"{range_help('person_emp_length')} Kabul edilen: 0–60 ve yaş − 14'ten fazla değil.")
        st.number_input(LABELS_TR["cb_person_cred_hist_length"], min_value=0, step=1,
                        key="cb_person_cred_hist_length",
                        help=f"Kredi bürosundaki geçmişin uzunluğu. {range_help('cb_person_cred_hist_length')}")
        st.radio(LABELS_TR["cb_person_default_on_file"], options=["N", "Y"],
                 format_func=lambda v: category_label("cb_person_default_on_file", v),
                 key="cb_person_default_on_file", horizontal=True)
    with loan:
        st.markdown("**Kredi**")
        st.selectbox(LABELS_TR["loan_intent"], options=INTENT_OPTIONS,
                     format_func=lambda v: category_label("loan_intent", v), key="loan_intent")
        st.number_input("Kredi tutarı (para birimi belirsiz)", min_value=0, step=500, key="loan_amnt",
                        help="Veri seti para birimini belirtmiyor; değeri eğitim verisinin ölçeğinde girin. "
                             + range_help("loan_amnt"))
        st.number_input(LABELS_TR["loan_int_rate"], min_value=0.0, step=0.01, format="%.2f",
                        key="loan_int_rate", help=range_help("loan_int_rate"))
        grade = st.session_state["loan_grade"]  # not formun dışında: değeri her çalıştırmada günceldir
        st.caption(f"{grade} notunun eğitim verisindeki medyan faizi: %{fmt_dec(medians[grade], 2)}. "
                   "Alandaki değeri değiştirebilirsiniz.")
        st.caption(
            f"{LABELS_TR['loan_percent_income']} formda sorulmaz: model kredi tutarı ÷ yıllık gelir olarak "
            "kendisi hesaplar; değer sonuçta gösterilir."
        )
    st.form_submit_button("Tahmin et", type="primary", icon=":material/query_stats:", key="submit",
                          on_click=submit_application)

errors = st.session_state.get(ERRORS_KEY) or []
if errors:
    st.error("**Başvuru doğrulanamadı:**\n" + "\n".join(f"- {e}" for e in errors), icon=":material/error:")

application = st.session_state.get(APPLICATION_KEY)
if application:
    show_results(application)
elif not errors:
    st.info("Sonuç için formu doldurup \"Tahmin et\"e basın ya da hazır profillerden birini seçin.",
            icon=":material/arrow_upward:")

footer()
