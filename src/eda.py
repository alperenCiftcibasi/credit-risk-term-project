"""Keşifsel veri analizi (EDA) yardımcıları: özet tablolar ve grafikler.

``notebooks/01_eda.ipynb`` bu fonksiyonları çağırır. Streamlit'teki "Veri Keşfi"
sayfası da aynı tablo fonksiyonlarını (ör. ``default_rate_by``) kullanabilir;
böylece rapordaki sayı ile uygulamadaki sayı aynı koddan gelir.

Önemli: Bu modül veriyi DEĞİŞTİRMEZ ve model için hiçbir şey "öğrenmez".
Sadece ölçer ve çizer. Temizlik kararları Aşama 3'te ``src/data.py`` içinde,
öğrenilen dönüşümler ise yalnızca train'e fit edilen Pipeline içinde uygulanır.

Grafik kuralları (tüm EDA grafiklerinde ortak):
- Başlık ve eksen etiketleri Türkçe; PNG olarak ``reports/figures/eda_*.png``.
- Hedef sınıfları her grafikte aynı renkte: mavi = sorunsuz (0), turuncu = temerrüt (1).
  Renk sınıfın kimliğini taşır, sıralamasını değil (renk körlüğü açısından
  doğrulanmış kategorik paletin ilk iki rengi).
- Tek seri olan grafiklerde tek renk; ısı haritalarında tek tonlu (sıralı) ya da
  gri orta noktalı iki tonlu (ayrışan) renk skalası.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from src.config import FIGURES_DIR, RAW_DATA_PATH, TARGET

# ---------------------------------------------------------------------------
# Sütun grupları ve Türkçe etiketler
# ---------------------------------------------------------------------------
NUMERIC_COLS = [
    "person_age",
    "person_income",
    "person_emp_length",
    "loan_amnt",
    "loan_int_rate",
    "loan_percent_income",
    "cb_person_cred_hist_length",
]
CATEGORICAL_COLS = [
    "loan_grade",
    "loan_intent",
    "person_home_ownership",
    "cb_person_default_on_file",
]
# Tam sayı değerli sütunlar: histogramda her değer kendi çubuğunu alır (discrete),
# aksi halde bölme sınırları değerlerin arasına düşüp "dikenli" görüntü oluşur.
INTEGER_VALUED_COLS = ["person_age", "person_emp_length", "cb_person_cred_hist_length"]
GRADE_ORDER = list("ABCDEFG")

LABELS_TR = {
    "person_age": "Yaş",
    "person_income": "Yıllık gelir",
    "person_home_ownership": "Konut durumu",
    "person_emp_length": "Çalışma süresi (yıl)",
    "loan_intent": "Kredi amacı",
    "loan_grade": "Kredi notu",
    "loan_amnt": "Kredi tutarı",
    "loan_int_rate": "Faiz oranı (%)",
    "loan_status": "Temerrüt",
    "loan_percent_income": "Kredi / gelir oranı",
    "cb_person_default_on_file": "Geçmiş temerrüt kaydı",
    "cb_person_cred_hist_length": "Kredi geçmişi (yıl)",
}
CATEGORY_LABELS_TR = {
    "person_home_ownership": {
        "RENT": "Kiracı",
        "OWN": "Ev sahibi",
        "MORTGAGE": "Konut kredili",
        "OTHER": "Diğer",
    },
    "loan_intent": {
        "EDUCATION": "Eğitim",
        "MEDICAL": "Sağlık",
        "VENTURE": "Girişim",
        "PERSONAL": "Kişisel",
        "DEBTCONSOLIDATION": "Borç birleştirme",
        "HOMEIMPROVEMENT": "Ev tadilatı",
    },
    "cb_person_default_on_file": {"N": "Yok (N)", "Y": "Var (Y)"},
    "loan_grade": {g: g for g in GRADE_ORDER},
}
TARGET_LABELS_TR = {0: "Sorunsuz (0)", 1: "Temerrüt (1)"}

# ---------------------------------------------------------------------------
# Renkler (doğrulanmış referans palet)
# ---------------------------------------------------------------------------
COLORS = {
    "series_1": "#257de0",  # kategorik 1. renk (mavi)
    "series_2": "#f47230",  # kategorik 2. renk (turuncu)
    "text": "#191919",
    "text_secondary": "#666666",
    "grid": "#e7e7e7",
    "axis": "#c2c2c2",
    "neutral": "#efefef",
}
TARGET_COLORS = {0: COLORS["series_1"], 1: COLORS["series_2"]}
# Sıralı (büyüklük): tek ton, açıktan koyuya.
SEQUENTIAL_CMAP = LinearSegmentedColormap.from_list(
    "seq_blue", ["#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
# Ayrışan (işaret): mavi <-> kırmızı, ortada nötr gri (0 = "ilişki yok").
DIVERGING_CMAP = LinearSegmentedColormap.from_list(
    "div_blue_red", ["#0f4a96", "#6aabf1", "#efefef", "#f08a8a", "#b3282a"]
)

# loan_percent_income kontrolünde yuvarlama payı: kayıtlı değer 2 basamağa
# yuvarlandığı için gerçek orandan en fazla 0,005 sapabilir. Bunun üstü "gerçek fark".
ROUNDING_TOLERANCE = 0.0051


# ---------------------------------------------------------------------------
# Biçimlendirme yardımcıları (Türkçe sayı yazımı: 32.581 ve %21,8)
# ---------------------------------------------------------------------------
def fmt_int(n: float) -> str:
    """Tam sayıyı binlik nokta ile yazar: 32581 -> '32.581'."""
    return f"{int(round(n)):,}".replace(",", ".")


def fmt_pct(x: float, digits: int = 1) -> str:
    """Oranı Türkçe yüzde olarak yazar: 0.2182 -> '%21,8'."""
    return "%" + f"{x * 100:.{digits}f}".replace(".", ",")


def fmt_num(v: float) -> str:
    """Eksen sayıları için Türkçe yazım: 10000 -> '10.000', 0.25 -> '0,25', 5.0 -> '5'."""
    if abs(v) >= 1000:
        return fmt_int(v)
    if float(v).is_integer():
        return str(int(v))
    return f"{v:.10g}".replace(".", ",")


PCT_FORMATTER = FuncFormatter(lambda v, _: fmt_pct(v, 0))
INT_FORMATTER = FuncFormatter(lambda v, _: fmt_int(v))
NUM_FORMATTER = FuncFormatter(lambda v, _: fmt_num(v))


def _tr_axis(ax: plt.Axes, x: bool = True, y: bool = True) -> None:
    """Eksen sayılarını Türkçe biçime çevirir (ondalık virgül, binlik nokta)."""
    if x:
        ax.xaxis.set_major_formatter(NUM_FORMATTER)
    if y:
        ax.yaxis.set_major_formatter(NUM_FORMATTER)


def set_plot_style() -> None:
    """Tüm EDA grafikleri için ortak görünüm: ince çizgiler, silik ızgara, Türkçe karakter destekli yazı tipi."""
    sns.set_theme(style="whitegrid")
    mpl.rcParams.update(
        {
            # Segoe UI (Windows) ve DejaVu Sans (Linux) Türkçe karakterleri (ğ, ş, ı, İ) destekler.
            "font.family": "sans-serif",
            "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
            "axes.edgecolor": COLORS["axis"],
            "axes.labelcolor": COLORS["text_secondary"],
            "axes.titlecolor": COLORS["text"],
            "axes.titlesize": 11,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": COLORS["text_secondary"],
            "ytick.color": COLORS["text_secondary"],
            "grid.color": COLORS["grid"],
            "grid.linewidth": 0.8,
            "grid.linestyle": "-",
            "legend.frameon": False,
            "figure.facecolor": "white",
            "figure.titlesize": 13,
            "figure.titleweight": "semibold",
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
        }
    )


def save_figure(fig: plt.Figure, name: str) -> Path:
    """Grafiği ``reports/figures/eda_<name>.png`` olarak kaydeder ve yolu döndürür.

    Figür kapatılmaz; böylece notebook hücresinin çıktısında da görünür.
    """
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / f"eda_{name}.png"
    fig.savefig(path, facecolor="white")
    return path


# ---------------------------------------------------------------------------
# Veri yükleme ve özet tablolar
# ---------------------------------------------------------------------------
def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Ham CSV'yi olduğu gibi okur (temizlik yok)."""
    return pd.read_csv(path)


def wilson_interval(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    """Bir oran için %95 Wilson güven aralığı.

    Neden Wilson? Basit "p ± 1,96·SE" (Wald) aralığı, oran 0 ya da 1'e yakınken
    ve grup küçükken (ör. G notu: 64 başvuru, %98 temerrüt) [0, 1] dışına taşar
    ve güvenilmez olur. Wilson aralığı bu durumda da geçerli kalır.
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = k / n
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return center - half, center + half


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Eksik değer içeren sütunlar: sayı ve yüzde."""
    n_missing = df.isna().sum()
    table = pd.DataFrame(
        {"Eksik sayısı": n_missing, "Eksik (%)": (n_missing / len(df) * 100).round(2)}
    )
    return table[table["Eksik sayısı"] > 0].sort_values("Eksik sayısı", ascending=False)


def duplicate_summary(df: pd.DataFrame) -> pd.Series:
    """Tekrarlı satır özeti.

    "Aynı özellik, farklı etiket" sayısı önemlidir: sıfırsa tekrarlar gerçek
    kopyadır ve silinmeleri bilgi kaybettirmez; sıfır değilse veri çelişkilidir.
    """
    features = [c for c in df.columns if c != TARGET]
    same_x = df[df.duplicated(subset=features, keep=False)]
    n_conflict = int((same_x.groupby(features, dropna=False)[TARGET].nunique() > 1).sum())
    dup_mask = df.duplicated()
    return pd.Series(
        {
            "Tekrarlı satır (ilk kopya hariç)": int(dup_mask.sum()),
            "Tekrardan etkilenen toplam satır": int(df.duplicated(keep=False).sum()),
            "Aynı özellik + farklı etiket (çelişki)": n_conflict,
            "Tekrarlılarda temerrüt sayısı": int(df.loc[dup_mask, TARGET].sum()),
        },
        name="Değer",
    )


def outlier_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Alan bilgisine dayalı aykırı değer kuralları: kaç satır, hangi değerler."""
    credit_start_age = df["person_age"] - df["cb_person_cred_hist_length"]
    rules = {
        "Yaş > 100": (df["person_age"] > 100, "person_age"),
        "Çalışma süresi > 60 yıl": (df["person_emp_length"] > 60, "person_emp_length"),
        "Çalışma süresi > yaş − 14": (
            df["person_emp_length"] > df["person_age"] - 14,
            "person_emp_length",
        ),
        "Gelir ≥ 1.000.000": (df["person_income"] >= 1_000_000, "person_income"),
        "Kredi geçmişi 18 yaşından önce başlamış": (credit_start_age < 18, None),
    }
    rows = []
    for name, (mask, col) in rules.items():
        if col is not None:
            values = sorted(df.loc[mask, col].tolist(), reverse=True)
            examples = ", ".join(fmt_int(v) for v in values[:6]) + (" …" if len(values) > 6 else "")
        else:
            examples = f"en erken başlangıç yaşı: {int(credit_start_age.min())}"
        rows.append(
            {
                "Kural": name,
                "Satır sayısı": int(mask.sum()),
                "Değerler (büyükten küçüğe)": examples,
                "Bu satırlarda temerrüt oranı": fmt_pct(df.loc[mask, TARGET].mean()) if mask.any() else "-",
            }
        )
    return pd.DataFrame(rows).set_index("Kural")


def default_rate_by(df: pd.DataFrame, col: str, order: list | None = None) -> pd.DataFrame:
    """Bir kategorik değişkenin her kategorisi için başvuru sayısı, temerrüt oranı ve %95 güven aralığı."""
    grouped = df.groupby(col, observed=True)[TARGET].agg(["sum", "size"])
    grouped = grouped.reindex(order) if order is not None else grouped.sort_values("size", ascending=False)
    low, high = wilson_interval(grouped["sum"], grouped["size"])
    return pd.DataFrame(
        {
            "Başvuru sayısı": grouped["size"],
            "Temerrüt sayısı": grouped["sum"],
            "Temerrüt oranı": grouped["sum"] / grouped["size"],
            "GA alt (%95)": low,
            "GA üst (%95)": high,
        }
    )


def as_display(table: pd.DataFrame) -> pd.DataFrame:
    """Oran tablosunu okunur hale getirir: oranlar '%21,8', sayılar '32.581' biçiminde (yalnızca gösterim için)."""
    out = table.copy()
    for col in out.columns:
        if col in ("Temerrüt oranı", "GA alt (%95)", "GA üst (%95)"):
            out[col] = out[col].map(fmt_pct)
        elif col in ("Başvuru sayısı", "Temerrüt sayısı"):
            out[col] = out[col].map(fmt_int)
    return out


def missingness_vs_target(df: pd.DataFrame, cols: tuple[str, ...] = ("loan_int_rate", "person_emp_length")) -> pd.DataFrame:
    """Değeri eksik olan ve olmayan satırlarda temerrüt oranı.

    Eksiklik hedefle ilişkiliyse ("eksik olması bir şey söylüyor"), medyanla
    doldurmak bu bilgiyi siler; ``add_indicator=True`` ile "eksikti" bayrağı eklenir.
    """
    frames = []
    for col in cols:
        status = np.where(df[col].isna(), "Eksik", "Dolu")
        table = default_rate_by(df.assign(_status=status), "_status", order=["Dolu", "Eksik"])
        table.index = pd.MultiIndex.from_product([[col], table.index], names=["Sütun", "Durum"])
        frames.append(table)
    return pd.concat(frames)


def int_rate_imputation_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Faiz oranını genel medyanla mı, kredi notu grubunun medyanıyla mı doldurmalı?

    Deney: Faiz oranı BİLİNEN satırlarda, değeri bilmiyormuş gibi davranıp iki
    yöntemle tahmin ederiz ve ortalama mutlak hatayı (MAE, yüzde puan) ölçeriz.
    Hatası küçük olan yöntem, gerçekten eksik olan değerleri de daha doğru doldurur.

    Not: Burada medyanlar tüm veriden hesaplanır çünkü amaç sadece yöntemi
    karşılaştırmaktır. Modelde (Aşama 3) medyanlar YALNIZCA train'den öğrenilecek.
    """
    observed = df.dropna(subset=["loan_int_rate"])
    overall = observed["loan_int_rate"].median()
    by_grade = observed.groupby("loan_grade")["loan_int_rate"].transform("median")
    mae_overall = (observed["loan_int_rate"] - overall).abs().mean()
    mae_grade = (observed["loan_int_rate"] - by_grade).abs().mean()
    return pd.DataFrame(
        {
            "Doldurma yöntemi": ["Genel medyan", "Kredi notu grubunun medyanı"],
            "Ortalama mutlak hata (yüzde puan)": [round(mae_overall, 3), round(mae_grade, 3)],
        }
    ).set_index("Doldurma yöntemi")


def percent_income_gap(df: pd.DataFrame) -> pd.Series:
    """Hesaplanan oran ile kayıtlı oran arasındaki fark: loan_amnt / person_income − loan_percent_income."""
    return df["loan_amnt"] / df["person_income"] - df["loan_percent_income"]


def percent_income_check(df: pd.DataFrame) -> pd.DataFrame:
    """``loan_percent_income`` gerçekten ``round(loan_amnt / person_income, 2)`` mi?

    Satırları farkın büyüklüğüne göre gruplar ve her grupta temerrüt oranını verir.
    Yuvarlama payının üstündeki farklar rastgele olsaydı temerrüt oranı genel
    ortalamaya (~%22) yakın çıkardı.
    """
    gap = percent_income_gap(df)
    groups = pd.Series(
        np.select(
            [gap.abs() <= ROUNDING_TOLERANCE, gap > ROUNDING_TOLERANCE],
            ["Yuvarlama payı içinde (|fark| ≤ 0,005)", "Kayıtlı oran belirgin DÜŞÜK (fark > 0,005)"],
            default="Kayıtlı oran belirgin YÜKSEK (fark < −0,005)",
        ),
        index=df.index,
    )
    table = default_rate_by(df.assign(_gap_group=groups), "_gap_group")
    table.index.name = "Fark grubu"
    return table


def expectation_checks(df: pd.DataFrame) -> pd.DataFrame:
    """PLAN.md'deki "EDA'da doğrulanacak beklenen durumlar" listesi: beklenen ve gerçek değer."""
    n = len(df)
    miss = df.isna().sum()
    dups = duplicate_summary(df)
    ages_over_100 = sorted(df.loc[df["person_age"] > 100, "person_age"].tolist())
    emp_over_60 = df.loc[df["person_emp_length"] > 60, "person_emp_length"].tolist()
    rich = df["person_income"] >= 1_000_000
    share = df[TARGET].value_counts(normalize=True).sort_index()
    exact = np.isclose((df["loan_amnt"] / df["person_income"]).round(2), df["loan_percent_income"])
    beyond = percent_income_gap(df).abs() > ROUNDING_TOLERANCE

    rows = [
        ("Eksik değer: loan_int_rate", "≈ 3.100", f"{fmt_int(miss['loan_int_rate'])} ({fmt_pct(miss['loan_int_rate'] / n, 2)})"),
        ("Eksik değer: person_emp_length", "≈ 900", f"{fmt_int(miss['person_emp_length'])} ({fmt_pct(miss['person_emp_length'] / n, 2)})"),
        (
            "Tekrarlı satır",
            "≈ 165",
            f"{fmt_int(dups.iloc[0])}; çelişkili etiket: {dups.iloc[2]}",
        ),
        (
            "Aykırı: yaş",
            "Yaşı 120+ olan birkaç kayıt",
            f"Yaş > 100: {len(ages_over_100)} satır ({', '.join(map(str, ages_over_100))})",
        ),
        (
            "Aykırı: çalışma süresi",
            "123 yıl gibi kayıtlar",
            f"> 60 yıl: {len(emp_over_60)} satır ({', '.join(fmt_int(v) for v in emp_over_60)} yıl)",
        ),
        (
            "Aykırı: gelir",
            "Milyonlarca gelir",
            f"≥ 1 milyon: {int(rich.sum())} satır, en yüksek {fmt_int(df['person_income'].max())}",
        ),
        (
            "Sınıf dağılımı (0 / 1)",
            "≈ %78 / %22",
            f"{fmt_pct(share[0], 2)} / {fmt_pct(share[1], 2)}",
        ),
        (
            "Herkese 0 diyen modelin doğruluğu",
            "≈ %78",
            f"{fmt_pct(share.max(), 2)} (ama hiçbir temerrüdü yakalamaz)",
        ),
        (
            "loan_percent_income = round(loan_amnt / person_income, 2)?",
            "Eşit mi? Kontrol et",
            f"{fmt_pct(exact.mean(), 1)} birebir eşit; {fmt_int(beyond.sum())} satırda yuvarlamayla "
            f"açıklanamayan fark var (bu satırlarda temerrüt oranı: {fmt_pct(df.loc[beyond, TARGET].mean(), 0)})",
        ),
    ]
    return pd.DataFrame(rows, columns=["Durum", "Beklenen (PLAN.md)", "Gerçek"]).set_index("Durum")


# ---------------------------------------------------------------------------
# Grafikler
# ---------------------------------------------------------------------------
def _tr_category(col: str, values) -> list[str]:
    mapping = CATEGORY_LABELS_TR.get(col, {})
    return [mapping.get(v, str(v)) for v in values]


def _reference_line(ax: plt.Axes, value: float, label: str, orientation: str = "v") -> None:
    """Genel ortalama için ince, düz referans çizgisi ve doğrudan etiket."""
    line_kw = dict(color=COLORS["text_secondary"], linewidth=1, zorder=1)
    if orientation == "v":
        ax.axvline(value, **line_kw)
        ax.annotate(label, xy=(value, 1.0), xycoords=("data", "axes fraction"), xytext=(3, -2),
                    textcoords="offset points", ha="left", va="top", fontsize=8, color=COLORS["text_secondary"])
    else:
        # Yatay çizginin etiketi sol üstte küçük bir lejantta: çubuklarla ve yan panellerle çakışmaz.
        ax.axhline(value, label=label, **line_kw)
        ax.legend(loc="upper left", fontsize=8, handlelength=1.5, labelcolor=COLORS["text_secondary"])


def plot_target_distribution(df: pd.DataFrame) -> plt.Figure:
    """Hedef değişkenin dağılımı: sayı ve oran."""
    counts = df[TARGET].value_counts().sort_index()
    shares = counts / counts.sum()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        [TARGET_LABELS_TR[i] for i in counts.index],
        counts.values,
        color=[TARGET_COLORS[i] for i in counts.index],
        width=0.55,
    )
    for bar, c, s in zip(bars, counts.values, shares.values):
        ax.annotate(f"{fmt_int(c)}  ({fmt_pct(s)})", xy=(bar.get_x() + bar.get_width() / 2, c),
                    xytext=(0, 4), textcoords="offset points", ha="center", va="bottom",
                    fontsize=10, color=COLORS["text"])
    ax.yaxis.set_major_formatter(INT_FORMATTER)
    ax.set_ylabel("Başvuru sayısı")
    ax.set_xlabel("")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set_title("Hedef değişken dağılımı: kredi temerrüdü (loan_status)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_numeric_histograms(df: pd.DataFrame) -> plt.Figure:
    """Sayısal değişkenlerin histogramları (gelir log ölçekte, aksi halde tek çubuk görünür)."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, col in zip(axes.flat, NUMERIC_COLS):
        log_scale = col == "person_income"
        bin_kw = dict(discrete=True) if col in INTEGER_VALUED_COLS else dict(bins=50)
        sns.histplot(df[col].dropna(), log_scale=log_scale, color=COLORS["series_1"],
                     edgecolor="white", linewidth=0.3, ax=ax, **bin_kw)
        ax.set_title(LABELS_TR[col] + (" — log ölçek" if log_scale else ""))
        ax.set_xlabel("")
        ax.set_ylabel("Başvuru sayısı")
        _tr_axis(ax)
        if log_scale:
            ax.tick_params(axis="x", labelrotation=30)
    axes.flat[-1].set_visible(False)
    fig.suptitle("Sayısal değişkenlerin dağılımı")
    fig.tight_layout()
    return fig


def plot_numeric_boxplots(df: pd.DataFrame) -> plt.Figure:
    """Kutu grafikleri: noktalar 1,5·IQR dışındaki değerler (olası aykırılar)."""
    fig, axes = plt.subplots(2, 4, figsize=(15, 5.5))
    flier = dict(marker="o", markersize=3, markerfacecolor=COLORS["series_2"],
                 markeredgecolor="white", markeredgewidth=0.4, alpha=0.8)
    for ax, col in zip(axes.flat, NUMERIC_COLS):
        sns.boxplot(x=df[col].dropna(), ax=ax, color=COLORS["neutral"], linewidth=1, flierprops=flier,
                    medianprops=dict(color=COLORS["series_1"], linewidth=2), width=0.5)
        if col == "person_income":
            ax.set_xscale("log")
            ax.tick_params(axis="x", labelrotation=30)
        _tr_axis(ax, y=False)
        ax.set_title(LABELS_TR[col] + (" — log ölçek" if col == "person_income" else ""))
        ax.set_xlabel("")
        # En uç değeri doğrudan etiketle (aykırılığın büyüklüğü bir bakışta görünsün).
        # Etiket çizim alanının üst kenarında durur; kutu ve bıyıklarla çakışmaz.
        max_val = df[col].max()
        ax.annotate(f"maks: {fmt_num(max_val)}", xy=(max_val, 1.0), xycoords=("data", "axes fraction"),
                    xytext=(0, -2), textcoords="offset points", ha="right", va="top", fontsize=8,
                    color=COLORS["text_secondary"])
    axes.flat[-1].set_visible(False)
    fig.suptitle("Sayısal değişkenler: kutu grafikleri (turuncu noktalar = 1,5·IQR dışındaki değerler)")
    fig.tight_layout()
    return fig


def plot_numeric_by_target(df: pd.DataFrame, clip_quantile: float = 0.99) -> plt.Figure:
    """Her sayısal değişkenin sorunsuz/temerrüt gruplarındaki dağılımı (yoğunluk, gruplar ayrı ölçeklenir).

    Okunabilirlik için yalnızca çizimde değerler 99. yüzdelikte kesilir (gelir log
    ölçekte gösterilir); veri değişmez.
    """
    fig, axes = plt.subplots(2, 4, figsize=(15, 6.5))
    for ax, col in zip(axes.flat, NUMERIC_COLS):
        log_scale = col == "person_income"
        data = df[[col, TARGET]].dropna()
        if not log_scale:
            data = data[data[col] <= data[col].quantile(clip_quantile)]
        bin_kw = dict(discrete=True) if col in INTEGER_VALUED_COLS else dict(bins=40)
        sns.histplot(data=data, x=col, hue=TARGET, palette=TARGET_COLORS, stat="density",
                     common_norm=False, element="step", fill=True, alpha=0.25,
                     linewidth=1.2, log_scale=log_scale, ax=ax, legend=False, **bin_kw)
        ax.set_title(LABELS_TR[col] + (" — log ölçek" if log_scale else ""))
        ax.set_xlabel("")
        # Yoğunluğun mutlak değeri yorumlanmaz (birimi x'e bağlı); önemli olan iki eğrinin
        # birbirine göre konumu. Bu yüzden y ekseni sayıları gizlenir.
        ax.set_ylabel("Yoğunluk")
        ax.tick_params(axis="y", labelleft=False)
        _tr_axis(ax, y=False)
        if log_scale:
            ax.tick_params(axis="x", labelrotation=30)
    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    handles = [Patch(facecolor=TARGET_COLORS[k], alpha=0.6, label=v) for k, v in TARGET_LABELS_TR.items()]
    legend_ax.legend(handles=handles, loc="center", title="Hedef (loan_status)", fontsize=10)
    fig.suptitle("Sayısal değişkenler: sorunsuz ve temerrüt gruplarının dağılımı")
    fig.tight_layout()
    return fig


def _rate_barh(ax: plt.Axes, table: pd.DataFrame, labels: list[str], overall: float, title: str) -> None:
    """Yatay çubuk: temerrüt oranı + %95 güven aralığı + genel oran çizgisi."""
    y = np.arange(len(table))
    rate = table["Temerrüt oranı"].to_numpy()
    err = np.vstack([rate - table["GA alt (%95)"], table["GA üst (%95)"] - rate])
    # Az kategoride çubuklar inceltilir; aksi halde paneli dolduran kalın bloklar oluşur.
    height = 0.6 if len(table) >= 4 else 0.35
    ax.barh(y, rate, color=COLORS["series_1"], height=height, xerr=err,
            error_kw=dict(ecolor=COLORS["text_secondary"], elinewidth=1, capsize=2))
    # Etiket, güven aralığının sağ ucundan sonra yazılır; hata çizgisiyle çakışmaz.
    # Beyaz zemin, referans çizgisinin yazının içinden geçmesini engeller.
    for yi, r, upper, n in zip(y, rate, table["GA üst (%95)"], table["Başvuru sayısı"]):
        ax.annotate(f"{fmt_pct(r)}  (n={fmt_int(n)})", xy=(upper + 0.015, yi), va="center",
                    fontsize=8, color=COLORS["text"],
                    bbox=dict(boxstyle="square,pad=0.15", facecolor="white", edgecolor="none"))
    ax.set_yticks(y, labels)
    # Ters eksen: ilk kategori üstte. Az kategoride üst/alt boşluk bırakılır.
    pad = 0.5 if len(table) < 4 else 0.0
    ax.set_ylim(len(table) - 0.5 + pad, -0.5 - pad)
    ax.set_xlim(0, 1.25)
    ax.xaxis.set_major_formatter(PCT_FORMATTER)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel("Temerrüt oranı")
    ax.set_title(title)
    _reference_line(ax, overall, f"genel {fmt_pct(overall)}")


def plot_default_rate_by_category(df: pd.DataFrame) -> plt.Figure:
    """Her kategorik değişken için kategorilere göre temerrüt oranı (çubuk) ve %95 güven aralığı (çizgi)."""
    overall = df[TARGET].mean()
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))
    for ax, col in zip(axes.flat, CATEGORICAL_COLS):
        if col == "loan_grade":
            table = default_rate_by(df, col, order=GRADE_ORDER)
        else:
            table = default_rate_by(df, col).sort_values("Temerrüt oranı")
        _rate_barh(ax, table, _tr_category(col, table.index), overall, LABELS_TR[col])
    fig.suptitle("Kategorik değişkenlere göre temerrüt oranı (hata çizgisi: %95 güven aralığı)")
    fig.tight_layout()
    return fig


def plot_rate_heatmap(df: pd.DataFrame, row: str = "person_home_ownership", col: str = "loan_grade",
                      min_count: int = 20) -> plt.Figure:
    """İki kategorinin kesişiminde temerrüt oranı. ``min_count``'tan az başvurulu hücreler gösterilmez."""
    rate = pd.crosstab(df[row], df[col], values=df[TARGET], aggfunc="mean")
    count = pd.crosstab(df[row], df[col])
    rate = rate.where(count >= min_count)
    row_order = default_rate_by(df, row).sort_values("Temerrüt oranı").index
    col_order = GRADE_ORDER if col == "loan_grade" else rate.columns
    rate = rate.reindex(index=row_order, columns=col_order)
    annot = rate.map(lambda v: "" if pd.isna(v) else fmt_pct(v, 0))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    sns.heatmap(rate, annot=annot, fmt="", cmap=SEQUENTIAL_CMAP, vmin=0, vmax=1, linewidths=2,
                linecolor="white", cbar_kws=dict(format=PCT_FORMATTER, label="Temerrüt oranı"),
                annot_kws=dict(fontsize=9), ax=ax)
    ax.set_yticklabels(_tr_category(row, rate.index), rotation=0)
    ax.grid(False)  # boş (maskeli) hücrelerin arkasında ızgara görünmesin
    ax.set_xlabel(LABELS_TR[col])
    ax.set_ylabel(LABELS_TR[row])
    ax.set_title(f"{LABELS_TR[row]} × {LABELS_TR[col]}: temerrüt oranı (boş hücre: < {min_count} başvuru)")
    fig.tight_layout()
    return fig


def plot_int_rate_by_grade(df: pd.DataFrame) -> plt.Figure:
    """Kredi notuna göre faiz oranı dağılımı: gruplu medyan imputasyonunun gerekçesi."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    sns.boxplot(data=df, x="loan_grade", y="loan_int_rate", order=GRADE_ORDER, color=COLORS["neutral"],
                linewidth=1, width=0.55, medianprops=dict(color=COLORS["series_1"], linewidth=2),
                flierprops=dict(marker="o", markersize=2.5, markerfacecolor=COLORS["text_secondary"],
                                markeredgecolor="white", markeredgewidth=0.3), ax=ax)
    overall = df["loan_int_rate"].median()
    _reference_line(ax, overall, f"genel medyan %{overall:.2f}".replace(".", ","), orientation="h")
    # Medyan değeri kutunun sağına yazılır (kutu genişliği 0,55 -> yarısı 0,275).
    for i, g in enumerate(GRADE_ORDER):
        med = df.loc[df["loan_grade"] == g, "loan_int_rate"].median()
        ax.annotate(f"{med:.2f}".replace(".", ","), xy=(i + 0.3, med), ha="left", va="center",
                    fontsize=8, color=COLORS["text"])
    _tr_axis(ax, x=False)
    ax.set_xlabel(LABELS_TR["loan_grade"] + " (A en iyi → G en kötü)")
    ax.set_ylabel(LABELS_TR["loan_int_rate"])
    ax.set_title("Kredi notuna göre faiz oranı (mavi çizgi ve sayı: grup medyanı)", pad=12)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def plot_missingness_vs_target(df: pd.DataFrame) -> plt.Figure:
    """Eksik değeri olan / olmayan satırlarda temerrüt oranı."""
    table = missingness_vs_target(df)
    overall = df[TARGET].mean()
    cols = table.index.get_level_values(0).unique()
    fig, axes = plt.subplots(1, len(cols), figsize=(12, 3.2))
    for ax, col in zip(np.atleast_1d(axes), cols):
        sub = table.loc[col]
        labels = [f"{s}" for s in sub.index]
        _rate_barh(ax, sub, labels, overall, f"{LABELS_TR[col]} ({col})")
    fig.suptitle("Değerin eksik olması temerrütle ilişkili mi? (hata çizgisi: %95 güven aralığı)")
    fig.tight_layout()
    return fig


BINNED_TITLES = {
    "loan_percent_income": "Kredi / gelir oranı",
    "person_income": "Yıllık gelir (beşte birlik dilimler)",
    "person_emp_length": "Çalışma süresi (yıl)",
}


def binned_default_rates(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Sayısal değişkenleri aralıklara bölüp her aralıkta temerrüt oranını verir (eşik etkilerini görmek için).

    Gelir eşit genişlikte değil, eşit sayıda başvuru içeren beş dilime (quintile) bölünür;
    çok çarpık olduğu için eşit genişlikte aralıklar neredeyse tüm veriyi ilk aralığa koyardı.
    """
    binned = {
        "loan_percent_income": pd.cut(df["loan_percent_income"], [-0.01, 0.1, 0.2, 0.3, 0.4, 0.5, 1.0],
                                      labels=["0–0,1", "0,1–0,2", "0,2–0,3", "0,3–0,4", "0,4–0,5", "> 0,5"]),
        "person_income": pd.qcut(df["person_income"], 5,
                                 labels=["1. dilim\n(en düşük)", "2.", "3.", "4.", "5. dilim\n(en yüksek)"]),
        "person_emp_length": pd.cut(df["person_emp_length"], [-0.1, 0, 1, 2, 4, 7, 10, 200],
                                    labels=["0", "1", "2", "3–4", "5–7", "8–10", "> 10"]),
    }
    return {
        col: default_rate_by(df.assign(_bin=bins), "_bin", order=list(bins.cat.categories)).rename_axis(col)
        for col, bins in binned.items()
    }


def plot_default_rate_by_bins(df: pd.DataFrame) -> plt.Figure:
    """Sayısal değişkenlerin aralıklarına göre temerrüt oranı (çubuk) ve %95 güven aralığı."""
    overall = df[TARGET].mean()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (col, table) in zip(axes, binned_default_rates(df).items()):
        x = np.arange(len(table))
        rate = table["Temerrüt oranı"].to_numpy()
        err = np.vstack([rate - table["GA alt (%95)"], table["GA üst (%95)"] - rate])
        ax.bar(x, rate, color=COLORS["series_1"], width=0.6, yerr=err,
               error_kw=dict(ecolor=COLORS["text_secondary"], elinewidth=1, capsize=2))
        ax.set_xticks(x, table.index)
        ax.yaxis.set_major_formatter(PCT_FORMATTER)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Temerrüt oranı")
        ax.set_title(BINNED_TITLES[col])
        ax.grid(axis="x", visible=False)
        _reference_line(ax, overall, f"genel {fmt_pct(overall)}", orientation="h")
    fig.suptitle("Sayısal değişkenlerin aralıklarına göre temerrüt oranı (hata çizgisi: %95 güven aralığı)")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(df: pd.DataFrame) -> plt.Figure:
    """Sayısal değişkenler + hedef arasında Spearman sıra korelasyonu (alt üçgen).

    Neden Spearman? Pearson doğrusal ilişkiyi ölçer ve aykırı değerlere çok
    duyarlıdır (gelirde 6 milyonluk tek kayıt sonucu bozabilir). Spearman
    sıralamalar üzerinden çalışır; tekdüze (monoton) ilişkileri yakalar ve
    çarpık dağılımlara dayanıklıdır.
    """
    cols = NUMERIC_COLS + [TARGET]
    corr = df[cols].corr(method="spearman")
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)
    labels = [LABELS_TR[c] for c in cols]
    annot = corr.map(lambda v: f"{v:.2f}".replace(".", ","))
    fig, ax = plt.subplots(figsize=(8.5, 7))
    sns.heatmap(corr, mask=mask, annot=annot, fmt="", cmap=DIVERGING_CMAP, vmin=-1, vmax=1,
                linewidths=2, linecolor="white", square=True, annot_kws=dict(fontsize=9),
                cbar_kws=dict(label="Spearman korelasyonu", shrink=0.8, format=NUM_FORMATTER),
                xticklabels=labels, yticklabels=labels, ax=ax)
    ax.grid(False)
    ax.set_title("Sayısal değişkenler ve hedef: Spearman korelasyon matrisi")
    ax.tick_params(axis="x", labelrotation=40)
    plt.setp(ax.get_xticklabels(), ha="right")
    fig.tight_layout()
    return fig


def plot_percent_income_check(df: pd.DataFrame) -> plt.Figure:
    """Kayıtlı ``loan_percent_income`` ile ``loan_amnt / person_income`` karşılaştırması."""
    ratio = df["loan_amnt"] / df["person_income"]
    gap = percent_income_gap(df)
    beyond = gap.abs() > ROUNDING_TOLERANCE
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Sol: her satır bir nokta. Köşegen üzerindekiler "kayıtlı = hesaplanan".
    for label, mask, color, size in [
        ("Fark yuvarlama payı içinde", ~beyond, COLORS["series_1"], 6),
        (f"Fark > 0,005 (n={fmt_int(beyond.sum())})", beyond, COLORS["series_2"], 12),
    ]:
        ax1.scatter(ratio[mask], df.loc[mask, "loan_percent_income"], s=size, color=color, alpha=0.6,
                    edgecolors="white", linewidths=0.3, label=label)
    lim = [0, 0.85]
    ax1.plot(lim, lim, color=COLORS["text_secondary"], linewidth=1)
    ax1.plot(lim, [v * 0.85 for v in lim], color=COLORS["series_2"], linewidth=1)
    ax1.annotate("kayıtlı = hesaplanan", xy=(0.62, 0.62), xytext=(-6, 4), textcoords="offset points",
                 ha="right", fontsize=8, color=COLORS["text_secondary"], rotation=35)
    ax1.annotate("kayıtlı ≈ 0,85 × hesaplanan", xy=(0.75, 0.6375), xytext=(4, -10), textcoords="offset points",
                 ha="left", fontsize=8, color=COLORS["series_2"], rotation=30)
    ax1.set_xlim(lim)
    ax1.set_ylim(lim)
    _tr_axis(ax1)
    ax1.set_xlabel("Hesaplanan: loan_amnt / person_income")
    ax1.set_ylabel("Kayıtlı: loan_percent_income")
    ax1.set_title("Kayıtlı oran ile hesaplanan oran")
    ax1.legend(loc="upper left", markerscale=2)

    # Sağ: fark grubuna göre temerrüt oranı.
    table = percent_income_check(df)
    table = table[table["Başvuru sayısı"] > 0].sort_values("Başvuru sayısı", ascending=False)
    short = {
        "Yuvarlama payı içinde (|fark| ≤ 0,005)": "Yuvarlama payı içinde\n(|fark| ≤ 0,005)",
        "Kayıtlı oran belirgin DÜŞÜK (fark > 0,005)": "Kayıtlı oran belirgin düşük\n(fark > 0,005)",
        "Kayıtlı oran belirgin YÜKSEK (fark < −0,005)": "Kayıtlı oran belirgin yüksek\n(fark < −0,005)",
    }
    _rate_barh(ax2, table, [short.get(i, i) for i in table.index], df[TARGET].mean(),
               "Fark grubuna göre temerrüt oranı")
    fig.suptitle("loan_percent_income kontrolü: kayıtlı oran = kredi tutarı / gelir mi?")
    fig.tight_layout()
    return fig
