"""Model Karşılaştırma: dört modelin test sonuçları, eğrileri, eşik gezgini ve Aşama 5–6 çıktıları.

Önemli ayrım (sızıntı önleme):
- Model seçimi (en iyi model = en yüksek CV ROC-AUC), hiperparametreler, eşikler ve kalibrasyon
  TRAIN üzerindeki çapraz doğrulama / out-of-fold tahminlerle belirlendi. Bu sayfadaki test sonuçları
  yalnızca RAPORLAMA içindir; eşik gezgininde testte "daha iyi görünen" bir eşik bulmak, o eşiği
  seçmek için gerekçe DEĞİLDİR (test setine göre ayar yapmak testi iyimser yapar).
- Uygulama hiçbir şey eğitmez ya da eğri hesaplamaz: metrikler ``models/metrics.json``'dan, eğriler ve
  test olasılıkları ``reports/evaluation/`` altındaki dosyalardan (``python -m src.evaluate`` yazar)
  okunur. Eşik gezgini yalnızca kaydedilmiş olasılıklarda "p ≥ eşik" sayımı yapar.
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import TARGET
from utils import (
    FIGURES_DIR,
    MODEL_LABELS,
    confusion_at,
    fmt_dec,
    fmt_int,
    fmt_pct,
    footer,
    load_best_params,
    load_metrics,
    load_test_curves,
    load_thresholds,
    model_threshold,
    theme_colors,
)

MODELS = ["logreg", "knn", "rf", "xgb"]
EXPLORER_KEY = "explorer_threshold"
EXPLORER_MODEL_KEY = "explorer_model"
THRESHOLD_VIEW_KEY = "threshold_view"
THRESHOLD_VIEWS = {"selected": "Seçilen eşik (F1, train OOF)", "half": "0,5 eşiği"}
# (sütun, metrics.json anahtarı, daha büyük mü daha iyi)
SCORE_COLUMNS = [("ROC-AUC", "roc_auc", True), ("PR-AUC", "pr_auc", True), ("Brier", "brier", False)]
THRESHOLD_COLUMNS = [("Accuracy", "accuracy", True), ("Precision", "precision", True), ("Recall", "recall", True),
                     ("F1", "f1", True)]
GRID = np.round(np.arange(0.0, 1.0001, 0.005), 3)  # metrik–eşik grafiği için eşik ızgarası

metrics = load_metrics()
thresholds = load_thresholds()
curves = load_test_curves()
colors = theme_colors()
best = metrics["best_model"]
probabilities = curves["probabilities"]
y_test = probabilities[TARGET].to_numpy()


def layout(fig: go.Figure, height: int = 420, **kwargs) -> go.Figure:
    fig.update_layout(separators=",.", height=height, margin={"l": 10, "r": 10, "t": 30, "b": 10},
                      legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "title": None},
                      hovermode="closest", **kwargs)
    return fig


def metric_table(view: str) -> pd.DataFrame:
    """Test metrik tablosu (sayısal). Eşik metrikleri seçilen görünüme göre (F1 eşiği ya da 0,5)."""
    rows = []
    for name in ["dummy", *MODELS]:
        entry = metrics["models"][name]
        # Dummy'nin seçilmiş eşiği yok (olasılığı sabit): iki görünümde de 0,5 değerleri
        at = entry["at_threshold"] if view == "selected" and entry["at_threshold"] else entry["at_0_5"]
        rows.append({"Model": entry["label"], "Eşik": at["threshold"],
                     **{col: entry[key] for col, key, _ in SCORE_COLUMNS},
                     **{col: at[key] for col, key, _ in THRESHOLD_COLUMNS},
                     "TP": at["tp"], "FP": at["fp"], "FN": at["fn"], "TN": at["tn"]})
    return pd.DataFrame(rows)


def styled_table(table: pd.DataFrame):
    """En iyi değerleri (Dummy hariç, yalnızca dört model arasında) yeşil zeminle vurgular."""
    tint = colors["tints"]["low"]
    models_only = table.index[table["Model"] != metrics["models"]["dummy"]["label"]]

    def highlight(col: pd.Series) -> list[str]:
        spec = {c: hib for c, _, hib in SCORE_COLUMNS + THRESHOLD_COLUMNS}
        if col.name not in spec:
            return [""] * len(col)
        target = col[models_only].max() if spec[col.name] else col[models_only].min()
        return [f"background-color: {tint}; font-weight: 600" if i in models_only and np.isclose(v, target) else ""
                for i, v in col.items()]

    formats = {c: (lambda v: fmt_dec(v, 3)) for c, _, _ in SCORE_COLUMNS + THRESHOLD_COLUMNS}
    formats.update({"Eşik": lambda v: fmt_dec(v, 3), **{c: fmt_int for c in ("TP", "FP", "FN", "TN")}})
    return table.style.apply(highlight).format(formats)


# ---------------------------------------------------------------------------
# Başlık ve metrik tablosu
# ---------------------------------------------------------------------------
st.title("Model Karşılaştırma")
st.info("Model seçimi CV'ye göre yapıldı; bu sayfadaki test sonuçları yalnızca raporlama içindir.",
        icon=":material/info:")
st.caption(f"Test seti: {fmt_int(metrics['test_rows'])} başvuru, temerrüt oranı {fmt_pct(metrics['test_positive_rate'])}. "
           f"En iyi model {MODEL_LABELS[best]} ({metrics['best_model_criterion']}). LogReg, RF ve XGBoost Platt ile "
           "kalibre; KNN ham olasılık.")

st.subheader("Test metrikleri")
view = st.segmented_control("Eşik", list(THRESHOLD_VIEWS), format_func=THRESHOLD_VIEWS.get, key=THRESHOLD_VIEW_KEY,
                            default="selected", selection_mode="single") or "selected"
table = metric_table(view)
st.dataframe(styled_table(table), hide_index=True, key="metric_table")
st.caption(
    "Yeşil zemin: dört model arasında en iyi değer (Brier'de en düşük). ROC-AUC, PR-AUC ve Brier eşikten "
    "bağımsızdır; Accuracy, Precision, Recall, F1 ve karışıklık matrisi seçilen eşikte. "
    + ("Seçilen eşik her modelin train OOF'ta F1'i en büyük yapan eşiği (kalibre modellerde kalibre ölçekte)."
       if view == "selected" else
       "0,5 eşiği karşılaştırma içindir: sınıf ağırlıklı modellerde ve kalibrasyonsuz KNN'de en iyi eşik değildir.")
    + " Dummy (hep \"sorunsuz\" der) alt sınır referansıdır."
)

# ---------------------------------------------------------------------------
# ROC ve PR eğrileri
# ---------------------------------------------------------------------------
st.subheader("ROC ve PR eğrileri (test)")
left, right = st.columns(2)
roc_fig, pr_fig = go.Figure(), go.Figure()
for name in MODELS:
    entry, color = metrics["models"][name], colors["models"][name]
    at = entry["at_threshold"]
    roc = curves["roc"][curves["roc"]["model"] == name]
    pr = curves["pr"][curves["pr"]["model"] == name]
    label = MODEL_LABELS[name]
    roc_fig.add_scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line={"color": color, "width": 2},
                        name=f"{label} ({fmt_dec(entry['roc_auc'], 3)})", legendgroup=name,
                        customdata=roc["threshold"],
                        hovertemplate=f"<b>{label}</b><br>FPR %{{x:.3f}} · TPR %{{y:.3f}}<br>Eşik %{{customdata:.3f}}<extra></extra>")
    pr_fig.add_scatter(x=pr["recall"], y=pr["precision"], mode="lines", line={"color": color, "width": 2},
                       name=f"{label} ({fmt_dec(entry['pr_auc'], 3)})", legendgroup=name,
                       customdata=pr["threshold"],
                       hovertemplate=f"<b>{label}</b><br>Recall %{{x:.3f}} · Precision %{{y:.3f}}<br>Eşik %{{customdata:.3f}}<extra></extra>")
    # Seçilen (F1) eşiğin eğri üzerindeki yeri: halkalı nokta
    marker = {"color": color, "size": 10, "line": {"color": colors["ink"], "width": 1.5}}
    fpr = at["fp"] / (at["fp"] + at["tn"])
    roc_fig.add_scatter(x=[fpr], y=[at["recall"]], mode="markers", marker=marker, legendgroup=name, showlegend=False,
                        hovertemplate=f"<b>{label}</b> F1 eşiği {fmt_dec(at['threshold'], 3)}<br>FPR %{{x:.3f}} · TPR %{{y:.3f}}<extra></extra>")
    pr_fig.add_scatter(x=[at["recall"]], y=[at["precision"]], mode="markers", marker=marker, legendgroup=name,
                       showlegend=False,
                       hovertemplate=f"<b>{label}</b> F1 eşiği {fmt_dec(at['threshold'], 3)}<br>Recall %{{x:.3f}} · Precision %{{y:.3f}}<extra></extra>")
reference = {"color": colors["axis"], "dash": "dash", "width": 1}
roc_fig.add_scatter(x=[0, 1], y=[0, 1], mode="lines", line=reference, name="Rastgele (0,5)", hoverinfo="skip")
pr_fig.add_hline(y=metrics["test_positive_rate"], line=reference,
                 annotation_text=f"Rastgele ({fmt_dec(metrics['test_positive_rate'], 3)})", annotation_position="bottom left")
roc_fig.update_layout(xaxis={"title": "Yanlış pozitif oranı (FPR)", "range": [0, 1]},
                      yaxis={"title": "Doğru pozitif oranı (Recall)", "range": [0, 1.02]})
pr_fig.update_layout(xaxis={"title": "Recall", "range": [0, 1]}, yaxis={"title": "Precision", "range": [0, 1.02]})
left.plotly_chart(layout(roc_fig), key="roc_chart")
right.plotly_chart(layout(pr_fig), key="pr_chart")
st.caption("Parantez içinde eğri altı alan (ROC-AUC / PR-AUC). Halkalı nokta her modelin seçilen (F1) eşiği. "
           "Sınıflar dengesiz (%22 temerrüt) olduğu için PR eğrisi farkları ROC'tan daha açık gösterir. "
           "Lejanttaki bir modele tıklayarak gizleyebilirsiniz.")

# ---------------------------------------------------------------------------
# Eşik gezgini
# ---------------------------------------------------------------------------
st.subheader("Eşik gezgini (test)")
st.caption("Eşik değişince metrikler kaydedilmiş test olasılıklarından anında yeniden sayılır (p ≥ eşik → "
           "\"Riskli\"). Eşikler train OOF'ta seçildi; burada testte iyi görünen bir eşiği seçmek sızıntı olur.")


def reset_explorer_threshold() -> None:
    """Model değişince kaydırıcı o modelin F1 eşiğine döner."""
    st.session_state[EXPLORER_KEY] = float(model_threshold(thresholds[st.session_state[EXPLORER_MODEL_KEY]], "f1"))


def jump_to(kind: str) -> None:
    st.session_state[EXPLORER_KEY] = float(model_threshold(thresholds[st.session_state[EXPLORER_MODEL_KEY]], kind))


if EXPLORER_MODEL_KEY not in st.session_state:
    st.session_state[EXPLORER_MODEL_KEY] = best
    reset_explorer_threshold()

# Üst sıra: model + kaydırıcı + iki düğme; orta sıra: metrik kartları; alt sıra: grafik | matris.
top = st.columns([1.2, 2.6, 1.2], vertical_alignment="bottom")
model = top[0].selectbox("Model", MODELS, key=EXPLORER_MODEL_KEY, format_func=MODEL_LABELS.get,
                         on_change=reset_explorer_threshold)
f1_t, f2_t = model_threshold(thresholds[model], "f1"), model_threshold(thresholds[model], "f2")
# Kaydırıcı adımı 0,001; F1/F2 düğmeleri eşiği tam değerine (ör. 0,50579) koyar.
threshold = top[1].slider("Eşik", 0.0, 1.0, step=0.001, format="%.3f", key=EXPLORER_KEY,
                          help=f"F2 eşiği {fmt_dec(f2_t, 3)} · F1 eşiği {fmt_dec(f1_t, 3)} (grafikte kesikli çizgiler).")
with top[2]:
    jump = st.columns(2)
    jump[0].button("F2", key="jump_f2", on_click=jump_to, args=("f2",),
                   width="stretch", help=f"Kaydırıcıyı F2 (riski kaçırmama) eşiğine getirir: {fmt_dec(f2_t, 3)}")
    jump[1].button("F1", key="jump_f1", on_click=jump_to, args=("f1",),
                   width="stretch", help=f"Kaydırıcıyı F1 (temkinli) eşiğine getirir: {fmt_dec(f1_t, 3)}")

result = confusion_at(y_test, probabilities[model].to_numpy(), threshold)
cards = st.columns(4)
cards[0].metric("Precision", fmt_dec(result["precision"], 3), border=True,
                help="\"Riskli\" denenlerin ne kadarı gerçekten temerrüde düştü.")
cards[1].metric("Recall", fmt_dec(result["recall"], 3), border=True, help="Temerrütlerin ne kadarı yakalandı.")
cards[2].metric("F1", fmt_dec(result["f1"], 3), border=True, help="Precision ile recall'un harmonik ortalaması.")
cards[3].metric("Riskli denen", fmt_int(result["tp"] + result["fp"]), border=True,
                help=f"{fmt_int(metrics['test_rows'])} test başvurusundan.")

chart_col, matrix_col = st.columns([3, 2], gap="large")
with chart_col:
    p_model = probabilities[model].to_numpy()
    sweep = pd.DataFrame([confusion_at(y_test, p_model, t) for t in GRID], index=GRID)
    fig = go.Figure()
    for key_name, label, color in (("precision", "Precision", colors["models"]["logreg"]),
                                   ("recall", "Recall", colors["models"]["knn"]),
                                   ("f1", "F1", colors["models"]["rf"])):
        fig.add_scatter(x=GRID, y=sweep[key_name], mode="lines", name=label, line={"color": color, "width": 2},
                        hovertemplate=f"{label} %{{y:.3f}}<extra></extra>")
    for t, label in ((f2_t, "F2"), (f1_t, "F1")):
        fig.add_vline(x=t, line={"color": colors["axis"], "dash": "dash", "width": 1},
                      annotation_text=f"{label} {fmt_dec(t, 3)}", annotation_position="bottom right")
    fig.add_vline(x=threshold, line={"color": colors["ink"], "width": 2})
    fig.update_layout(xaxis={"title": "Eşik", "range": [0, 1]}, yaxis={"title": "Değer (test)", "range": [0, 1.02]},
                      hovermode="x unified")
    st.plotly_chart(layout(fig, height=380), key="explorer_chart")
    st.caption("Kesikli çizgiler train OOF'ta seçilen F2 (riski kaçırmama) ve F1 (temkinli) eşikleri; kalın çizgi "
               "kaydırıcıdaki eşik.")
with matrix_col:
    matrix = pd.DataFrame(
        {"Tahmin: Onay": [fmt_int(result["tn"]), fmt_int(result["fn"])],
         "Tahmin: Riskli": [fmt_int(result["fp"]), fmt_int(result["tp"])]},
        index=["Gerçek: Sorunsuz", "Gerçek: Temerrüt"],
    )
    st.markdown(f"**Karışıklık matrisi** (eşik {fmt_dec(threshold, 3)})")
    st.dataframe(matrix, key="explorer_matrix")
    st.caption(f"Kaçırılan temerrüt (FN) {fmt_int(result['fn'])}, gereksiz ret (FP) {fmt_int(result['fp'])}. "
               "Eşik düşerse FN azalır, FP artar.")


# ---------------------------------------------------------------------------
# Aşama 5–6 çıktıları
# ---------------------------------------------------------------------------
st.subheader("Ayar, belirsizlik ve açıklanabilirlik")
tabs = st.tabs(["HPO öncesi / sonrası", "En iyi parametreler", "Bootstrap güven aralıkları", "Kalibrasyon",
                "SHAP özeti"])

with tabs[0]:
    hpo = curves["hpo"]
    hpo_view = hpo.assign(
        Model=hpo["model"].map(MODEL_LABELS),
        Metrik=hpo["metric"].map({"roc_auc": "ROC-AUC", "average_precision": "PR-AUC", "f1": "F1", "recall": "Recall"}),
        **{"Önce (CV)": [f"{fmt_dec(m, 4)} ± {fmt_dec(s, 4)}" for m, s in zip(hpo["baseline_mean"], hpo["baseline_std"])],
           "Sonra (CV)": [f"{fmt_dec(m, 4)} ± {fmt_dec(s, 4)}" for m, s in zip(hpo["tuned_mean"], hpo["tuned_std"])],
           "Fark": [fmt_dec(g, 4) for g in hpo["gain"]],
           "İyileşen kat": [f"{k}/5" for k in hpo["folds_improved"]],
           "Yorum": hpo["verdict"]},
    )[["Model", "Metrik", "Önce (CV)", "Sonra (CV)", "Fark", "İyileşen kat", "Yorum"]]
    st.dataframe(hpo_view, hide_index=True, key="hpo_table")
    st.caption("Train 5 katlı CV (test değil). Fark katlar arası standart sapmadan küçükse gürültü düzeyinde sayıldı. "
               "F1 ve Recall 0,5 eşiğinde; sınıf ağırlığı recall'u artırır, eşik seçimi sonradan yapılır.")
    st.image(str(FIGURES_DIR / "hpo_before_after.png"), width="stretch")

with tabs[1]:
    params = load_best_params()
    for name in MODELS:
        entry = params[name]
        rows = [{"Parametre": k, "Değer": fmt_dec(v, 4) if isinstance(v, float) else str(v)}
                for k, v in entry["params"].items()]
        with st.expander(f"{MODEL_LABELS[name]}: CV ROC-AUC {fmt_dec(entry['cv']['roc_auc']['mean'], 4)} "
                         f"± {fmt_dec(entry['cv']['roc_auc']['std'], 4)} ({entry['search']})",
                         expanded=name == best):
            st.dataframe(pd.DataFrame(rows), hide_index=True, key=f"params_{name}")

with tabs[2]:
    diffs = metrics["bootstrap"]["differences_vs_best"]
    rows = []
    for name in MODELS:
        entry = metrics["models"][name]
        low, high = entry["roc_auc_ci95"]
        diff = diffs.get(name)
        rows.append({"Model": MODEL_LABELS[name], "Test ROC-AUC": fmt_dec(entry["roc_auc"], 4),
                     "%95 GA": f"[{fmt_dec(low, 4)}, {fmt_dec(high, 4)}]",
                     f"{MODEL_LABELS[best]} − model": "—" if diff is None else fmt_dec(diff["mean"], 4),
                     "Farkın %95 GA'sı": "—" if diff is None else f"[{fmt_dec(diff['ci95'][0], 4)}, {fmt_dec(diff['ci95'][1], 4)}]"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, key="bootstrap_table")
    st.caption(f"{fmt_int(metrics['bootstrap']['n'])} eşleşik bootstrap örneği ({metrics['bootstrap']['method']}). "
               "Farkın aralığı 0'ı içermiyorsa fark tek bir test bölünmesinin şansı değildir.")
    st.image(str(FIGURES_DIR / "test_roc_auc_ci.png"), width="stretch")

with tabs[3]:
    rows = []
    for name in MODELS:
        entry = metrics["calibration"]["models"][name]
        test = entry["test"]
        if entry["calibrated"]:
            rows.append({"Model": MODEL_LABELS[name], "Kalibre": "Evet",
                         "Brier önce → sonra": f"{fmt_dec(test['brier_before'], 4)} → {fmt_dec(test['brier_after'], 4)}",
                         "Ortalama tahmin önce → sonra": f"{fmt_pct(test['mean_predicted_before'])} → {fmt_pct(test['mean_predicted_after'])}",
                         "En büyük kova farkı önce → sonra": f"{fmt_dec(test['max_bin_gap_before'], 3)} → {fmt_dec(test['max_bin_gap_after'], 3)}"})
        else:
            rows.append({"Model": MODEL_LABELS[name], "Kalibre": "Hayır (ham)",
                         "Brier önce → sonra": fmt_dec(test["brier"], 4),
                         "Ortalama tahmin önce → sonra": fmt_pct(test["mean_predicted"]),
                         "En büyük kova farkı önce → sonra": fmt_dec(test["max_bin_gap"], 3)})
    st.dataframe(pd.DataFrame(rows), hide_index=True, key="calibration_table")
    st.caption(f"Test temerrüt oranı {fmt_pct(metrics['test_positive_rate'])}. {metrics['calibration']['rule']} "
               "Kalibrasyon sıralamayı (ROC-AUC) değiştirmez; olasılığı \"100 benzer başvurudan kaçı\" diye okunur yapar.")
    st.image(str(FIGURES_DIR / "calibration_before_after.png"), width="stretch")

with tabs[4]:
    st.image(str(FIGURES_DIR / f"shap_beeswarm_{best}.png"), width="stretch")
    st.caption(f"{MODEL_LABELS[best]} için test setinde SHAP değerleri (log-odds). Her nokta bir başvuru; sağa "
               "kayan noktalar riski artırır, renk özelliğin değeri. Tek bir başvurunun açıklaması Kredi Risk "
               "Tahmini sayfasında.")

footer()
