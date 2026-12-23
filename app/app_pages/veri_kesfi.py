"""Veri Keşfi: temizlenmiş verinin interaktif betimlemesi (Aşama 2 EDA'nın uygulamadaki karşılığı).

- Veri: temizlenmiş verinin TAMAMI (train + test, 32.409 başvuru). Bu sayfa yalnızca betimler;
  model ya da eşik seçimi burada yapılmaz, test seti hiçbir karar için kullanılmaz.
- Kenar çubuğundaki filtreler (yaş, kredi amacı, konut durumu) sayfadaki TÜM grafiklere uygulanır.
- Temerrüt oranları kalibre değil, gözlenen orandır: "bu gruptaki başvuruların yüzde kaçı temerrüde düştü".
- Kredi/gelir oranı ham sütundan değil, tutar ÷ gelir olarak hesaplanır (Karar 1).
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.config import GRADE_ORDER, PERCENT_INCOME_COL, TARGET
from src.eda import wilson_interval
from utils import (
    HOME_OPTIONS,
    INTENT_OPTIONS,
    LABELS_TR,
    category_label,
    fmt_dec,
    fmt_int,
    fmt_pct,
    footer,
    format_feature_value,
    load_clean_data,
    load_cleaning_log,
    theme_colors,
)

NUMERIC_VARIABLES = ["person_age", "person_income", "person_emp_length", "loan_amnt", "loan_int_rate",
                     PERCENT_INCOME_COL, "cb_person_cred_hist_length"]
CATEGORICAL_VARIABLES = ["loan_grade", "person_home_ownership", "loan_intent", "cb_person_default_on_file"]
CATEGORY_ORDER = {"loan_grade": GRADE_ORDER, "person_home_ownership": HOME_OPTIONS, "loan_intent": INTENT_OPTIONS,
                  "cb_person_default_on_file": ["N", "Y"]}
# Kredi/gelir oranı aralıkları (EDA ile aynı sınırlar); 0,30 sınırı EDA'daki eşik bulgusu.
RATIO_EDGES = [0, 0.1, 0.2, 0.3, 0.4, 0.5, np.inf]
RATIO_LABELS = ["0–0,1", "0,1–0,2", "0,2–0,3", "0,3–0,4", "0,4–0,5", "> 0,5"]
RATIO_THRESHOLD = 0.30
MIN_CELL = 30  # ısı haritasında bundan az başvurulu hücrelerin oranı gürültülü: metin gösterilmez

colors = theme_colors()
data = load_clean_data()
log = load_cleaning_log()


def rate_table(df: pd.DataFrame, col: str, order: list) -> pd.DataFrame:
    """Kategori başına başvuru sayısı, temerrüt oranı ve %95 Wilson güven aralığı."""
    grouped = df.groupby(col, observed=True)[TARGET].agg(["sum", "size"]).reindex(order).dropna()
    low, high = wilson_interval(grouped["sum"].to_numpy(), grouped["size"].to_numpy())
    return grouped.assign(rate=grouped["sum"] / grouped["size"], low=low, high=high)


def layout(fig: go.Figure, height: int = 380, **kwargs) -> go.Figure:
    fig.update_layout(separators=",.", height=height, margin={"l": 10, "r": 10, "t": 40, "b": 10},
                      legend={"orientation": "h", "x": 0, "y": 1.02, "yanchor": "bottom", "title": None}, **kwargs)
    return fig


# ---------------------------------------------------------------------------
# Kenar çubuğu: filtreler
# ---------------------------------------------------------------------------
age_min, age_max = int(data["person_age"].min()), int(data["person_age"].max())
st.sidebar.header("Filtreler")
ages = st.sidebar.slider("Yaş aralığı", age_min, age_max, (age_min, age_max), key="filter_age")
intents = st.sidebar.multiselect("Kredi amacı", INTENT_OPTIONS, default=INTENT_OPTIONS, key="filter_intent",
                                 format_func=lambda v: category_label("loan_intent", v))
homes = st.sidebar.multiselect("Konut durumu", HOME_OPTIONS, default=HOME_OPTIONS, key="filter_home",
                               format_func=lambda v: category_label("person_home_ownership", v))
mask = data["person_age"].between(*ages) & data["loan_intent"].isin(intents) & data["person_home_ownership"].isin(homes)
df = data[mask]
st.sidebar.metric("Filtrelenen başvuru", fmt_int(len(df)), help=f"Toplam {fmt_int(len(data))} temiz başvurudan.")

# ---------------------------------------------------------------------------
# Özet ve EDA bulguları
# ---------------------------------------------------------------------------
st.title("Veri Keşfi")
st.caption(
    "Temizlenmiş verinin tamamı (train + test). Sayfa yalnızca betimleyicidir; model ve eşik seçimi train "
    "verisinin çapraz doğrulamasıyla yapıldı. Kenar çubuğundaki filtreler tüm grafiklere uygulanır."
)
cards = st.columns(4)
cards[0].metric("Ham veri", fmt_int(log["rows_before"]), border=True, help="Kaggle CSV'sindeki satır sayısı.")
cards[1].metric("Temizlenmiş", fmt_int(log["rows_after"]), delta=f"−{fmt_int(log['removed_total'])} satır",
                delta_color="off", delta_arrow="off", border=True,
                help="Tekrarlı satırlar, yaş > 100, çalışma süresi > 60 yıl ve çalışma süresi > yaş − 14 kuralları.")
cards[2].metric("Temerrüt oranı", fmt_pct(log["default_rate_after"]), border=True,
                help=f"Temizlenmiş verinin tamamında (ham veride {fmt_pct(log['default_rate_before'])}).")
cards[3].metric("Filtrelenen", fmt_int(len(df)),
                delta=f"temerrüt {fmt_pct(df[TARGET].mean())}" if len(df) else None, delta_color="off", delta_arrow="off", border=True)

st.markdown(
    "**EDA'nın ana bulguları** (ham verinin tamamı; `reports/rapor_notlari.md` §1)\n"
    "- **Kredi notu** en güçlü kategorik sinyal: temerrüt A'da %10,0, G'de %98,4. Faiz notla sıkı bağlı (ρ = 0,93).\n"
    "- **Kredi/gelir oranı** 0,30'da belirgin bir eşik var: temerrüt 0,2–0,3 aralığında %21,9, 0,3–0,4 aralığında %68,7.\n"
    "- **Konut × not etkileşimi:** D notlu kiracılarda temerrüt %74, D notlu ev sahiplerinde %6. Bu doğrusal "
    "olmayan yapı ağaç modellerini öne çıkarıyor.\n"
    "- **Hedefe bağlı veri izi:** 429 satırda kayıtlı kredi/gelir oranı hesaplananın ≈ 0,85 katı ve hepsi "
    "temerrüt; ham sütun kullanılmadı, oran tutar ÷ gelir olarak hesaplanıyor (Karar 1).\n"
    "- **Çalışma süresi eksik** olanlarda temerrüt %31,5, dolu olanlarda %21,5; eksiklik bayrağı CV'de gürültü "
    "düzeyinde kaldı (Karar 3)."
)

if df.empty:
    st.warning("Filtrelerle eşleşen başvuru yok; kenar çubuğundan filtreleri genişletin.", icon=":material/filter_alt_off:")
    footer()
    st.stop()

# ---------------------------------------------------------------------------
# Değişkenin hedefe göre dağılımı
# ---------------------------------------------------------------------------
st.subheader("Değişken ve temerrüt")
variable = st.selectbox("Değişken", NUMERIC_VARIABLES + CATEGORICAL_VARIABLES, key="variable",
                        format_func=lambda v: LABELS_TR[v])
if variable in NUMERIC_VARIABLES:
    cap = float(data[variable].quantile(0.99))  # uzun kuyruk: eksen %99'da kesilir (tüm veriden, sabit)
    fig = go.Figure()
    for target, name in ((0, "Sorunsuz"), (1, "Temerrüt")):
        values = df.loc[(df[TARGET] == target), variable].dropna()
        fig.add_histogram(x=values.clip(upper=cap), name=f"{name} (n = {fmt_int(len(values))})", histnorm="percent",
                          nbinsx=40, opacity=0.6, marker={"color": colors["target"][target]},
                          hovertemplate="Aralık: %{x}<br>Sınıfın yüzdesi: %{y:.1f}<extra>" + name + "</extra>")
    fig.update_layout(barmode="overlay", bargap=0.05,
                      xaxis={"title": LABELS_TR[variable]}, yaxis={"title": "Sınıf içindeki pay", "tickprefix": "%"})
    st.plotly_chart(layout(fig), key="distribution")
    medians = df.groupby(TARGET)[variable].median()
    st.caption(
        "Her sınıf kendi içinde yüzde olarak gösterilir (sınıf büyüklükleri farklı). Uzun kuyruk tüm verinin %99 "
        f"değerinde ({format_feature_value(variable, cap)}) kesildi; üstündeki değerler son çubukta. Medyan: sorunsuz "
        f"{format_feature_value(variable, medians.get(0, np.nan))}, temerrüt {format_feature_value(variable, medians.get(1, np.nan))}."
    )
else:
    table = rate_table(df, variable, CATEGORY_ORDER[variable])
    labels = [f"{category_label(variable, c)}<br>n = {fmt_int(n)}" for c, n in zip(table.index, table["size"])]
    fig = go.Figure(go.Bar(
        x=labels, y=table["rate"] * 100, marker={"color": colors["target"][1], "cornerradius": 4},
        error_y={"type": "data", "symmetric": False, "array": (table["high"] - table["rate"]) * 100,
                 "arrayminus": (table["rate"] - table["low"]) * 100, "color": colors["ink"], "thickness": 1},
        customdata=np.column_stack([[fmt_pct(r) for r in table["rate"]], [fmt_int(n) for n in table["size"]],
                                    [f"{fmt_pct(lo)}–{fmt_pct(hi)}" for lo, hi in zip(table["low"], table["high"])]]),
        hovertemplate="<b>%{x}</b><br>Temerrüt oranı: %{customdata[0]}<br>%95 GA: %{customdata[2]}"
                      "<br>Başvuru: %{customdata[1]}<extra></extra>",
        name="Temerrüt oranı",
    ))
    overall = df[TARGET].mean() * 100
    fig.add_hline(y=overall, line={"color": colors["ink"], "dash": "dash", "width": 1},
                  annotation_text=f"Ortalama {fmt_pct(overall / 100)}", annotation_position="top left")
    fig.update_layout(yaxis={"title": "Temerrüt oranı", "tickprefix": "%", "rangemode": "tozero"},
                      xaxis={"title": None}, showlegend=False)
    st.plotly_chart(layout(fig), key="category_rates")
    st.caption("Çubuk: kategorideki temerrüt oranı; ince çizgi %95 güven aralığı (Wilson). Kategori altında "
               "başvuru sayısı (n): küçük kategorilerde oran daha belirsiz.")

# ---------------------------------------------------------------------------
# Kredi notu × konut durumu
# ---------------------------------------------------------------------------
st.subheader("Kredi notu × konut durumu")
pivot = df.groupby(["person_home_ownership", "loan_grade"], observed=True)[TARGET].agg(["mean", "size"])
rate = pivot["mean"].unstack().reindex(index=HOME_OPTIONS, columns=GRADE_ORDER)
size = pivot["size"].unstack().reindex(index=HOME_OPTIONS, columns=GRADE_ORDER).fillna(0).astype(int)
text = np.where(size >= MIN_CELL, (rate * 100).round(0).astype("Int64").astype(str).radd("%"), "")
hover = np.where(size > 0, [[f"{fmt_pct(r)} · {fmt_int(n)} başvuru" if n else "başvuru yok"
                             for r, n in zip(rate_row, size_row)] for rate_row, size_row in zip(rate.to_numpy(), size.to_numpy())],
                 "başvuru yok")
fig = go.Figure(go.Heatmap(
    z=rate.to_numpy() * 100, x=GRADE_ORDER, y=[category_label("person_home_ownership", h) for h in HOME_OPTIONS],
    colorscale=colors["sequential"], zmin=0, zmax=100, text=text, texttemplate="%{text}", customdata=hover,
    hovertemplate="Not %{x} · %{y}<br>%{customdata}<extra></extra>", xgap=2, ygap=2,
    colorbar={"title": "Temerrüt", "tickprefix": "%"},
))
fig.update_layout(xaxis={"title": "Kredi notu"}, yaxis={"title": None, "autorange": "reversed"})
st.plotly_chart(layout(fig, height=320), key="grade_home_heatmap")
d_rent, d_own = rate.loc["RENT", "D"], rate.loc["OWN", "D"]
st.caption(
    f"Hücre: o not ve konut durumundaki temerrüt oranı ({MIN_CELL}'dan az başvurulu hücrelerde sayı yazılmaz). "
    + (f"Seçili veride D notlu kiracılarda {fmt_pct(d_rent)}, D notlu ev sahiplerinde {fmt_pct(d_own)}: aynı not, "
       "çok farklı risk; tek başına not ya da konut bunu açıklamaz (etkileşim)."
       if pd.notna(d_rent) and pd.notna(d_own) else "")
)

# ---------------------------------------------------------------------------
# Kredi / gelir oranı aralıkları
# ---------------------------------------------------------------------------
st.subheader("Kredi / gelir oranı ve temerrüt")
bins = pd.cut(df[PERCENT_INCOME_COL], RATIO_EDGES, labels=RATIO_LABELS, right=True, include_lowest=True)
table = df.assign(_bin=bins).groupby("_bin", observed=False)[TARGET].agg(["sum", "size"])
table["rate"] = table["sum"] / table["size"].where(table["size"] > 0)
above = [label for label, low in zip(RATIO_LABELS, RATIO_EDGES[:-1]) if low >= RATIO_THRESHOLD]
fig = go.Figure(go.Bar(
    x=[f"{label}<br>n = {fmt_int(n)}" for label, n in zip(RATIO_LABELS, table["size"])], y=table["rate"] * 100,
    marker={"color": [colors["target"][1] if label in above else colors["target"][0] for label in RATIO_LABELS],
            "cornerradius": 4},
    customdata=np.column_stack([[fmt_pct(r) if pd.notna(r) else "—" for r in table["rate"]],
                                [fmt_int(n) for n in table["size"]]]),
    hovertemplate="Oran %{x}<br>Temerrüt oranı: %{customdata[0]}<br>Başvuru: %{customdata[1]}<extra></extra>",
))
fig.add_vline(x=len(RATIO_LABELS) - len(above) - 0.5, line={"color": colors["ink"], "dash": "dash", "width": 1.5},
              annotation_text=f"{fmt_dec(RATIO_THRESHOLD, 2)} eşiği", annotation_position="top")
fig.update_layout(yaxis={"title": "Temerrüt oranı", "tickprefix": "%", "rangemode": "tozero"},
                  xaxis={"title": "Kredi / gelir oranı (tutar ÷ gelir)"}, showlegend=False)
st.plotly_chart(layout(fig), key="ratio_bins")
below_mask = df[PERCENT_INCOME_COL] <= RATIO_THRESHOLD
st.caption(
    f"Oran ≤ {fmt_dec(RATIO_THRESHOLD, 2)}: temerrüt {fmt_pct(df.loc[below_mask, TARGET].mean())} "
    f"({fmt_int(below_mask.sum())} başvuru); > {fmt_dec(RATIO_THRESHOLD, 2)}: "
    + (f"{fmt_pct(df.loc[~below_mask, TARGET].mean())} ({fmt_int((~below_mask).sum())} başvuru)."
       if (~below_mask).any() else "başvuru yok.")
    + " Turuncu çubuklar eşiğin üstü. Oran tutar ÷ gelir olarak hesaplandığı için EDA'daki (ham sütun) "
    "sayılardan biraz farklı olabilir."
)

footer()
