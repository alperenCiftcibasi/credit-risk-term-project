"""Aşama 4: baseline çapraz doğrulama, eksiklik bayrağı deneyi ve dengesizlik deneyi.

Kullanım (repo kökünden):
    python -m src.baseline

Ne yapar?
1. Beş model (Dummy, LogReg, KNN, RF, XGBoost) kütüphane varsayılanlarıyla ve dengeleme
   olmadan 5 katlı stratified CV'de çalışır; çalışma süresi eksiklik bayrağı açık ve kapalı.
2. Bayrak kararı verilir (kural: ``decide_missing_indicator``). Seçilen ayarla baseline
   tablosu, aşırı öğrenme (train − doğrulama) tablosu ve boxplot üretilir.
3. Dengesizlik deneyi: LogReg ve XGBoost için dengeleme yok / sınıf ağırlığı / SMOTE.

Sızıntı önleme: yalnızca ``X_train, y_train`` kullanılır, test seti bu dosyada hiç açılmaz.
Tüm karşılaştırmalar AYNI 5 katla yapılır; fark kat seçiminden değil yöntemden gelir.

Çıktılar (``reports/``): baseline_cv.csv, baseline_cv_folds.csv, missing_indicator_cv.csv,
overfitting_cv.csv, imbalance_cv.csv, imbalance_cv_folds.csv, baseline_summary.json,
figures/baseline_cv_boxplot.png
"""

from __future__ import annotations

import json
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter
from sklearn.model_selection import cross_validate

from src.config import CV_FOLDS, FIGURES_DIR, RANDOM_STATE, REPORTS_DIR, USE_MISSING_INDICATOR
from src.data import load_clean_split
from src.eda import COLORS, set_plot_style
from src.models import (
    BALANCING_LABELS,
    BALANCING_METHODS,
    METRIC_LABELS,
    MODEL_LABELS,
    MODEL_NAMES,
    SCORING,
    make_cv,
    make_model_pipeline,
    negative_positive_ratio,
)

METRICS = list(SCORING)
IMBALANCE_MODELS = ("logreg", "xgb")
IMBALANCE_METRICS = ("roc_auc", "average_precision", "recall", "precision", "f1")

BASELINE_CSV = REPORTS_DIR / "baseline_cv.csv"
BASELINE_FOLDS_CSV = REPORTS_DIR / "baseline_cv_folds.csv"
INDICATOR_CSV = REPORTS_DIR / "missing_indicator_cv.csv"
OVERFIT_CSV = REPORTS_DIR / "overfitting_cv.csv"
IMBALANCE_CSV = REPORTS_DIR / "imbalance_cv.csv"
IMBALANCE_FOLDS_CSV = REPORTS_DIR / "imbalance_cv_folds.csv"
SUMMARY_JSON = REPORTS_DIR / "baseline_summary.json"
BOXPLOT_PATH = FIGURES_DIR / "baseline_cv_boxplot.png"


# ---------------------------------------------------------------------------
# Türkçe sayı biçimi (konsol tabloları ve grafik için)
# ---------------------------------------------------------------------------
def fmt_dec(v: float, digits: int = 3) -> str:
    """0.93512 → '0,935'. (+0.0: yuvarlanınca −0,000 yazılmasın.)"""
    return f"{round(float(v), digits) + 0.0:.{digits}f}".replace(".", ",")


def fmt_mean_std(mean: float, std: float, digits: int = 3) -> str:
    """Ortalama ± standart sapma: '0,935 ± 0,004'."""
    return f"{fmt_dec(mean, digits)} ± {fmt_dec(std, digits)}"


def fmt_signed(v: float, digits: int = 4) -> str:
    """İşaretli fark: '+0,0012' / '−0,0008'."""
    sign = "+" if v >= 0 else "−"
    return sign + fmt_dec(abs(v), digits)


# ---------------------------------------------------------------------------
# CV çekirdeği
# ---------------------------------------------------------------------------
def run_cv(pipeline, X: pd.DataFrame, y: pd.Series, cv) -> pd.DataFrame:
    """Bir pipeline'ı CV'de çalıştırır; kat başına skorları tablo olarak döndürür.

    ``cross_validate`` her katta pipeline'ın TAZE bir kopyasını (``clone``) eğitim kısmına fit
    eder ve doğrulama kısmında skorlar. Ön işleme pipeline içinde olduğu için medyanlar,
    ölçekleme ve SMOTE her katta yalnızca o katın eğitim kısmından öğrenilir.
    ``return_train_score=True``: aynı metrikler eğitim kısmında da ölçülür (aşırı öğrenme tablosu).
    ``n_jobs=-1``: 5 kat ayrı işlemlerde paralel eğitilir (modelin kendisi n_jobs=1).
    """
    res = cross_validate(pipeline, X, y, cv=cv, scoring=SCORING, return_train_score=True, n_jobs=-1)
    folds = pd.DataFrame(
        {
            "fold": np.arange(1, len(res["fit_time"]) + 1),
            "fit_time": res["fit_time"],
            "score_time": res["score_time"],
        }
    )
    for m in METRICS:
        folds[f"val_{m}"] = res[f"test_{m}"]
        folds[f"train_{m}"] = res[f"train_{m}"]
    return folds


def summarize(folds: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Kat skorlarını ortalama ve standart sapmaya (ddof=1, 5 kat) indirger."""
    value_cols = [c for c in folds.columns if c.startswith(("val_", "train_")) or c == "fit_time"]
    agg = folds.groupby(by, sort=False)[value_cols].agg(["mean", "std"])
    agg.columns = [f"{col}_{stat}" for col, stat in agg.columns]
    return agg.reset_index()


# ---------------------------------------------------------------------------
# 1) Baseline + eksiklik bayrağı deneyi
# ---------------------------------------------------------------------------
def run_baseline(X: pd.DataFrame, y: pd.Series, cv) -> pd.DataFrame:
    """Beş model × bayrak (kapalı, açık). Dengeleme yok, kütüphane varsayılanları."""
    parts = []
    for flag in (False, True):
        for name in MODEL_NAMES:
            start = time.perf_counter()
            folds = run_cv(make_model_pipeline(name, use_missing_indicator=flag), X, y, cv)
            folds.insert(0, "model", name)
            folds.insert(1, "use_missing_indicator", flag)
            parts.append(folds)
            print(
                f"  {MODEL_LABELS[name]:<22} bayrak {'açık  ' if flag else 'kapalı'}  "
                f"ROC-AUC {fmt_mean_std(folds['val_roc_auc'].mean(), folds['val_roc_auc'].std())}"
                f"  ({time.perf_counter() - start:.0f} sn)"
            )
    return pd.concat(parts, ignore_index=True)


def missing_indicator_table(folds: pd.DataFrame) -> pd.DataFrame:
    """Model başına bayraksız / bayraklı ROC-AUC ve farkları (aynı katlar → kat kat eşleşik fark)."""
    rows = []
    for name in MODEL_NAMES:
        sel = folds[folds["model"] == name].sort_values("fold")
        off = sel.loc[~sel["use_missing_indicator"], "val_roc_auc"].to_numpy()
        on = sel.loc[sel["use_missing_indicator"], "val_roc_auc"].to_numpy()
        diff = on - off
        rows.append(
            {
                "model": name,
                "auc_without_mean": off.mean(),
                "auc_without_std": off.std(ddof=1),
                "auc_with_mean": on.mean(),
                "auc_with_std": on.std(ddof=1),
                "diff_mean": diff.mean(),
                "diff_std_paired": diff.std(ddof=1),
                "folds_improved": int((diff > 0).sum()),
            }
        )
    table = pd.DataFrame(rows)
    table["diff_exceeds_std"] = table["diff_mean"] > table["auc_without_std"]
    return table


def decide_missing_indicator(table: pd.DataFrame) -> tuple[bool, str]:
    """Bayrak kararı (kullanıcıyla kararlaştırılan kural, yalnızca train CV'ye bakar).

    Bayrak TUTULUR ancak gerçek modellerin (Dummy hariç) HEPSİNDE:
      1. ortalama ROC-AUC farkı (bayraklı − bayraksız) > 0   → modeller arasında tutarlı,
      2. bu fark, bayraksız ROC-AUC'nin kat std'sinden büyük → gürültü düzeyinin üstünde.
    Biri bile sağlanmazsa bayrak kaldırılır (daha basit model tercih edilir).
    """
    real = table[table["model"] != "dummy"]
    n = len(real)
    n_positive = int((real["diff_mean"] > 0).sum())
    n_exceeds = int(real["diff_exceeds_std"].sum())
    keep = n_positive == n and n_exceeds == n
    reason = (
        f"ROC-AUC farkı {n_positive}/{n} modelde pozitif, {n_exceeds}/{n} modelde kat std'sini aşıyor "
        f"(en büyük |fark| {fmt_dec(real['diff_mean'].abs().max(), 4)}, "
        f"en küçük std {fmt_dec(real['auc_without_std'].min(), 4)}). "
        + ("Bayrak tutuldu." if keep else "Bayrak kaldırıldı: iyileşme tutarlı değil ya da gürültü düzeyinde.")
    )
    return keep, reason


def overfitting_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Train ve doğrulama skorları arasındaki fark: büyük fark = ezber (aşırı öğrenme)."""
    t = summary[["model", "train_roc_auc_mean", "val_roc_auc_mean",
                 "train_average_precision_mean", "val_average_precision_mean"]].copy()
    t["roc_auc_gap"] = t["train_roc_auc_mean"] - t["val_roc_auc_mean"]
    t["pr_auc_gap"] = t["train_average_precision_mean"] - t["val_average_precision_mean"]
    return t


# ---------------------------------------------------------------------------
# 2) Dengesizlik deneyi
# ---------------------------------------------------------------------------
def run_imbalance(X: pd.DataFrame, y: pd.Series, cv, use_missing_indicator: bool) -> pd.DataFrame:
    """LogReg ve XGBoost × (yok, sınıf ağırlığı, SMOTE); diğer parametreler varsayılan."""
    parts = []
    for name in IMBALANCE_MODELS:
        for method in BALANCING_METHODS:
            start = time.perf_counter()
            pipe = make_model_pipeline(name, use_missing_indicator=use_missing_indicator, balancing=method, y=y)
            folds = run_cv(pipe, X, y, cv)
            folds.insert(0, "model", name)
            folds.insert(1, "balancing", method)
            parts.append(folds)
            print(
                f"  {MODEL_LABELS[name]:<22} {BALANCING_LABELS[method]:<15} "
                f"recall {fmt_dec(folds['val_recall'].mean())}  ({time.perf_counter() - start:.0f} sn)"
            )
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------
# Grafik
# ---------------------------------------------------------------------------
def plot_baseline_boxplot(folds: pd.DataFrame, path=BOXPLOT_PATH) -> plt.Figure:
    """Model başına 5 doğrulama katının ROC-AUC'si: kutu (dağılım) + noktalar (her kat)."""
    set_plot_style()
    dark = "#1b64be"
    models = [m for m in MODEL_NAMES if m != "dummy"]  # Dummy her katta 0,50: ölçeği bozmasın
    data = [folds.loc[folds["model"] == m, "val_roc_auc"].to_numpy() for m in models]

    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.boxplot(
        data,
        widths=0.42,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": dark, "linewidth": 2},
        boxprops={"facecolor": "#cce3fd", "edgecolor": dark, "linewidth": 1},
        whiskerprops={"color": dark, "linewidth": 1},
        capprops={"color": dark, "linewidth": 1},
    )
    rng = np.random.default_rng(RANDOM_STATE)
    for i, values in enumerate(data, start=1):
        jitter = rng.uniform(-0.07, 0.07, len(values))
        ax.scatter(i + jitter, values, s=30, color=COLORS["series_1"], edgecolor="white",
                   linewidth=1, zorder=3)
        ax.text(i + 0.27, values.mean(), f"ort. {fmt_dec(values.mean())}", va="center",
                fontsize=9, color=COLORS["text"])

    ax.set_xticks(range(1, len(models) + 1), [MODEL_LABELS[m] for m in models])
    ax.set_xlim(0.5, len(models) + 0.75)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_dec(v, 2)))
    ax.set_ylabel("ROC-AUC (doğrulama katı)")
    ax.set_title(f"Baseline modeller: {CV_FOLDS} katlı CV'de ROC-AUC (varsayılan parametreler)", loc="left")
    ax.grid(axis="x", visible=False)
    fig.text(
        0.01, -0.02,
        "Her nokta bir doğrulama katı. Dummy (en sık sınıf) her katta 0,50; ölçek için çizilmedi.",
        fontsize=8.5, color=COLORS["text_secondary"],
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    return fig


# ---------------------------------------------------------------------------
# Konsol tabloları (Türkçe)
# ---------------------------------------------------------------------------
def baseline_display(summary: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame({"Model": summary["model"].map(MODEL_LABELS)})
    for m in METRICS:
        out[METRIC_LABELS[m]] = [fmt_mean_std(a, b) for a, b in zip(summary[f"val_{m}_mean"], summary[f"val_{m}_std"])]
    out["Fit (sn)"] = [fmt_dec(v, 2) for v in summary["fit_time_mean"]]
    return out


def indicator_display(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Model": table["model"].map(MODEL_LABELS),
            "Bayraksız ROC-AUC": [fmt_mean_std(a, b, 4) for a, b in zip(table["auc_without_mean"], table["auc_without_std"])],
            "Bayraklı ROC-AUC": [fmt_mean_std(a, b, 4) for a, b in zip(table["auc_with_mean"], table["auc_with_std"])],
            "Fark": [fmt_signed(v) for v in table["diff_mean"]],
            "İyileşen kat": [f"{k}/{CV_FOLDS}" for k in table["folds_improved"]],
            "Fark > std?": ["evet" if v else "hayır" for v in table["diff_exceeds_std"]],
        }
    )


def overfitting_display(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Model": table["model"].map(MODEL_LABELS),
            "Train ROC-AUC": [fmt_dec(v) for v in table["train_roc_auc_mean"]],
            "Doğrulama ROC-AUC": [fmt_dec(v) for v in table["val_roc_auc_mean"]],
            "Fark": [fmt_dec(v) for v in table["roc_auc_gap"]],
            "Train PR-AUC": [fmt_dec(v) for v in table["train_average_precision_mean"]],
            "Doğrulama PR-AUC": [fmt_dec(v) for v in table["val_average_precision_mean"]],
            "Fark ": [fmt_dec(v) for v in table["pr_auc_gap"]],
        }
    )


def imbalance_display(summary: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(
        {
            "Model": summary["model"].map(MODEL_LABELS),
            "Yöntem": summary["balancing"].map(BALANCING_LABELS),
        }
    )
    for m in IMBALANCE_METRICS:
        out[METRIC_LABELS[m]] = [fmt_mean_std(a, b) for a, b in zip(summary[f"val_{m}_mean"], summary[f"val_{m}_std"])]
    return out


def _print_table(title: str, table: pd.DataFrame) -> None:
    print(f"\n{title}")
    print(table.to_string(index=False))


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def main() -> None:
    start = time.perf_counter()
    split, _ = load_clean_split()
    X, y = split.X_train, split.y_train  # test seti burada KULLANILMAZ
    cv = make_cv()
    print(f"Train: {len(X)} satır, {CV_FOLDS} katlı stratified CV (random_state={RANDOM_STATE})")

    print("\n[1/2] Baseline CV (bayrak kapalı ve açık)")
    baseline_folds = run_baseline(X, y, cv)
    indicator = missing_indicator_table(baseline_folds)
    keep_flag, reason = decide_missing_indicator(indicator)

    chosen = baseline_folds[baseline_folds["use_missing_indicator"] == keep_flag]
    baseline = summarize(chosen, ["model"])
    baseline.insert(1, "use_missing_indicator", keep_flag)
    overfit = overfitting_table(baseline)
    fig = plot_baseline_boxplot(chosen)
    plt.close(fig)

    print(f"\n[2/2] Dengesizlik deneyi (bayrak {'açık' if keep_flag else 'kapalı'})")
    imbalance_folds = run_imbalance(X, y, cv, keep_flag)
    imbalance = summarize(imbalance_folds, ["model", "balancing"])

    # scale_pos_weight: tüm train'in oranı ile her eğitim katının oranı
    fold_ratios = [negative_positive_ratio(y.iloc[train_idx]) for train_idx, _ in cv.split(X, y)]

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_kwargs = {"index": False, "float_format": "%.6f"}
    baseline.to_csv(BASELINE_CSV, **csv_kwargs)
    baseline_folds.to_csv(BASELINE_FOLDS_CSV, **csv_kwargs)
    indicator.to_csv(INDICATOR_CSV, **csv_kwargs)
    overfit.to_csv(OVERFIT_CSV, **csv_kwargs)
    imbalance.to_csv(IMBALANCE_CSV, **csv_kwargs)
    imbalance_folds.to_csv(IMBALANCE_FOLDS_CSV, **csv_kwargs)
    summary = {
        "train_rows": int(len(X)),
        "cv": {"n_splits": CV_FOLDS, "shuffle": True, "random_state": RANDOM_STATE},
        "threshold_for_f1_recall_precision": 0.5,
        "missing_indicator": {"use": keep_flag, "reason": reason},
        "scale_pos_weight": {
            "train": round(negative_positive_ratio(y), 4),
            "per_fold_train": [round(r, 4) for r in fold_ratios],
        },
        "best_baseline_by_val_roc_auc": baseline.loc[baseline["val_roc_auc_mean"].idxmax(), "model"],
    }
    SUMMARY_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    pd.set_option("display.width", 250)
    _print_table(f"Baseline CV — doğrulama katları, ortalama ± std (bayrak {'açık' if keep_flag else 'kapalı'})",
                 baseline_display(baseline))
    _print_table("Eksiklik bayrağı deneyi — ROC-AUC", indicator_display(indicator))
    print(f"Karar: {reason}")
    _print_table("Aşırı öğrenme — train ve doğrulama ortalamaları", overfitting_display(overfit))
    _print_table("Dengesizlik deneyi — doğrulama katları, ortalama ± std (eşik 0,5)", imbalance_display(imbalance))
    print(
        f"\nscale_pos_weight: train {fmt_dec(summary['scale_pos_weight']['train'], 4)}, "
        f"eğitim katları {', '.join(fmt_dec(r, 4) for r in fold_ratios)}"
    )
    if keep_flag != USE_MISSING_INDICATOR:
        print(f"\nUYARI: src/config.py'de USE_MISSING_INDICATOR = {keep_flag} yapılmalı (şu an {USE_MISSING_INDICATOR}).")
    print(f"\nToplam süre: {time.perf_counter() - start:.0f} sn. Çıktılar reports/ altına yazıldı.")


if __name__ == "__main__":
    main()
