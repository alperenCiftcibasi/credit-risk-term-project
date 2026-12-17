"""Aşama 5 raporu: HPO öncesi/sonrası tablosu, en iyi 10 konfigürasyon, HPO grafikleri, eşik eğrisi.

Kullanım (repo kökünden):
    python -m src.hpo_report   # HPO'yu yeniden ÇALIŞTIRMAZ; kaydedilmiş dosyalardan üretir

Girdiler: reports/baseline_cv*.csv (Aşama 4), reports/hpo/<model>_cv_results.csv,
models/best_params.json, models/threshold.json, reports/hpo/oof_probabilities.csv
Çıktılar: reports/hpo/hpo_comparison.csv, reports/hpo/<rf|xgb>_top10.csv, reports/hpo/top10.md,
reports/figures/hpo_logreg_C.png, hpo_knn_k.png, hpo_xgb_lr_n_estimators.png,
threshold_curve_<en iyi model>.png
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from src.baseline import BASELINE_CSV, BASELINE_FOLDS_CSV, fmt_dec, fmt_mean_std, fmt_signed
from src.config import CV_FOLDS, FIGURES_DIR, USE_MISSING_INDICATOR
from src.eda import COLORS, SEQUENTIAL_CMAP, fmt_num, set_plot_style
from src.models import HPO_SCORING, LOGREG_C_GRID, METRIC_LABELS, MODEL_LABELS, TUNED_MODELS
from src.train import (
    BEST_PARAMS_PATH,
    HPO_DIR,
    L1_COEF_PATH,
    L1_PATH_PATH,
    OOF_PATH,
    THRESHOLD_PATH,
    threshold_curve,
    uncalibrated_entry,
    use_utf8_stdout,
)

COMPARISON_CSV = HPO_DIR / "hpo_comparison.csv"
TOP10_MD = HPO_DIR / "top10.md"
SERIES = [COLORS["series_1"], COLORS["series_2"], "#00b894"]  # doğrulanmış paletin ilk üç rengi
INK = COLORS["text"]

TOP10_PARAMS = {
    "rf": ["n_estimators", "max_depth", "min_samples_split", "min_samples_leaf", "max_features", "class_weight"],
    "xgb": ["n_estimators", "learning_rate", "max_depth", "subsample", "colsample_bytree",
            "min_child_weight", "gamma", "reg_lambda", "scale_pos_weight"],
}


# ---------------------------------------------------------------------------
# Okuma yardımcıları
# ---------------------------------------------------------------------------
NONE_CAPABLE_PARAMS = ("class_weight", "max_depth")  # None değeri alabilen parametreler


def load_cv_results(name: str) -> pd.DataFrame:
    """``keep_default_na=False``: "None" (ör. class_weight=None) metin olarak kalsın, NaN'a dönmesin.

    Boş hücre de "None" sayılır (bu parametrelerde başka eksik değer olamaz); tam sayılar
    10.0 değil 10 olarak gösterilir.
    """
    df = pd.read_csv(HPO_DIR / f"{name}_cv_results.csv", keep_default_na=False, na_values=[""])
    for col in (c for c in NONE_CAPABLE_PARAMS if c in df.columns):
        df[col] = [
            "None" if pd.isna(v) or v == "None"
            else int(float(v)) if str(v).replace(".", "", 1).isdigit() and float(v).is_integer()
            else v
            for v in df[col]
        ]
    return df


def load_json(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _tr_ticks(ax, values, axis: str = "x") -> None:
    """Log eksende yalnızca verilen değerlere Türkçe etiket (0,001 · 0,01 · … · 100)."""
    target = ax.xaxis if axis == "x" else ax.yaxis
    target.set_major_locator(FixedLocator(values))
    target.set_minor_locator(NullLocator())
    target.set_major_formatter(FuncFormatter(lambda v, _: fmt_num(v)))


def _save(fig, filename: str):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, facecolor="white")
    return path


# ---------------------------------------------------------------------------
# HPO öncesi / sonrası
# ---------------------------------------------------------------------------
def comparison_table() -> pd.DataFrame:
    """Baseline (Aşama 4, varsayılanlar) ve tuned CV skorları; aynı 5 kat → kat kat eşleşik.

    Değerlendirme kuralı (abartmamak için): |kazanç| ≤ max(baseline std, tuned std) ise
    fark "gürültü düzeyinde" sayılır. Not: F1/recall 0,5 eşiğinde ölçülür; tuned modelin
    seçtiği class_weight bu iki metriği tek başına çok değiştirebilir.
    """
    base = pd.read_csv(BASELINE_CSV).set_index("model")
    folds = pd.read_csv(BASELINE_FOLDS_CSV)
    folds = folds[folds["use_missing_indicator"] == USE_MISSING_INDICATOR]
    best = load_json(BEST_PARAMS_PATH)
    rows = []
    for name in (m for m in TUNED_MODELS if m in best):
        base_folds = folds[folds["model"] == name].sort_values("fold")
        for metric in HPO_SCORING:
            b_mean, b_std = base.loc[name, f"val_{metric}_mean"], base.loc[name, f"val_{metric}_std"]
            tuned = best[name]["cv"][metric]
            gain = tuned["mean"] - b_mean
            noise = max(b_std, tuned["std"])
            improved = int((np.array(tuned["folds"]) > base_folds[f"val_{metric}"].to_numpy()).sum())
            if abs(gain) <= noise:
                verdict = "std'den küçük: gürültü düzeyinde"
            elif gain > 0:
                verdict = "iyileşme (std'den büyük)"
            else:
                verdict = "kötüleşme (std'den büyük)"
            rows.append(
                {
                    "model": name, "metric": metric,
                    "baseline_mean": b_mean, "baseline_std": b_std,
                    "tuned_mean": tuned["mean"], "tuned_std": tuned["std"],
                    "gain": gain, "noise_std": noise, "folds_improved": improved, "verdict": verdict,
                }
            )
    return pd.DataFrame(rows)


def comparison_display(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Model": table["model"].map(MODEL_LABELS),
            "Metrik": table["metric"].map(METRIC_LABELS),
            "Baseline": [fmt_mean_std(m, s) for m, s in zip(table["baseline_mean"], table["baseline_std"])],
            "Tuned": [fmt_mean_std(m, s) for m, s in zip(table["tuned_mean"], table["tuned_std"])],
            "Kazanç": [fmt_signed(v, 3) for v in table["gain"]],
            "İyileşen kat": [f"{k}/{CV_FOLDS}" for k in table["folds_improved"]],
            "Değerlendirme": table["verdict"],
        }
    )


# ---------------------------------------------------------------------------
# En iyi 10 konfigürasyon (RF, XGBoost)
# ---------------------------------------------------------------------------
def top10_table(name: str) -> pd.DataFrame:
    cv = load_cv_results(name).sort_values("rank_test_roc_auc", kind="stable").head(10)
    out = pd.DataFrame({"Sıra": cv["rank_test_roc_auc"].astype(int)})
    for col in TOP10_PARAMS[name]:
        values = cv[col]
        if name == "xgb" and col not in ("n_estimators", "max_depth", "min_child_weight"):
            values = [fmt_dec(float(v), 3) for v in values]
        elif col == "max_features":  # "sqrt" / "log2" metin, 0.5 sayı → Türkçe "0,5"
            values = [fmt_num(float(v)) if str(v).replace(".", "", 1).isdigit() else v for v in values]
        out[col] = list(values)
    out["CV ROC-AUC"] = [fmt_mean_std(m, s, 4) for m, s in zip(cv["mean_test_roc_auc"], cv["std_test_roc_auc"])]
    out["CV PR-AUC"] = [fmt_dec(v, 4) for v in cv["mean_test_average_precision"]]
    out["Fit (sn)"] = [fmt_dec(v, 1) for v in cv["mean_fit_time"]]
    return out


def markdown_table(df: pd.DataFrame) -> str:
    """Basit Markdown tablo (ek paket gerektirmez)."""
    head = "| " + " | ".join(map(str, df.columns)) + " |"
    sep = "|" + "|".join("---" for _ in df.columns) + "|"
    body = ["| " + " | ".join(map(str, row)) + " |" for row in df.itertuples(index=False)]
    return "\n".join([head, sep, *body])


# ---------------------------------------------------------------------------
# Grafikler
# ---------------------------------------------------------------------------
def _mark_best(ax, x, y, label: str) -> None:
    ax.scatter([x], [y], marker="*", s=260, color=INK, zorder=5)
    ax.annotate(label, (x, y), xytext=(8, 8), textcoords="offset points", fontsize=9, color=INK)


def plot_logreg_c() -> plt.Figure:
    """C'ye göre CV ROC-AUC; L1 ve L2 ayrı çizgi, class_weight ayrı panel."""
    set_plot_style()
    cv = load_cv_results("logreg")
    best = cv[cv["is_best"]].iloc[0]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, cw in zip(axes, ["None", "balanced"]):
        sub = cv[cv["class_weight"] == cw]
        # L2 kesikli ve küçük işaretle L1'in üstüne çizilir: iki ceza aynı skoru verdiğinde
        # (büyük C'de sık olur) çizgiler üst üste biner ama ikisi de görünür kalır.
        for penalty, color, style, ms in zip(("L1", "L2"), SERIES, ("-", (0, (4, 2))), (8, 5)):
            s = sub[sub["penalty"] == penalty].sort_values("C")
            ax.fill_between(s["C"], s["mean_test_roc_auc"] - s["std_test_roc_auc"],
                            s["mean_test_roc_auc"] + s["std_test_roc_auc"], color=color, alpha=0.12, lw=0)
            ax.plot(s["C"], s["mean_test_roc_auc"], marker="o", ms=ms, lw=2, color=color, label=penalty,
                    linestyle=style, markeredgecolor="white", markeredgewidth=1)
        if best["class_weight"] == cw:
            _mark_best(ax, best["C"], best["mean_test_roc_auc"], f"en iyi: {fmt_dec(best['mean_test_roc_auc'])}")
        ax.set_xscale("log")
        _tr_ticks(ax, list(LOGREG_C_GRID))
        ax.set_xlabel("C (= 1/alpha; küçük C = güçlü düzenlileştirme)")
        ax.set_title(f"class_weight = {cw}", loc="left")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_dec(v, 3)))
    axes[0].set_ylabel("CV ROC-AUC (5 kat ortalaması)")
    axes[0].legend(title="Ceza", loc="lower right")
    fig.suptitle("Lojistik Regresyon: düzenlileştirme gücüne (C) göre CV ROC-AUC", x=0.01, ha="left")
    fig.text(0.01, -0.03, "Bant: ± 1 std (5 kat). Yıldız: seçilen aday. Çizgilerin üst üste bindiği yerde L1 ve L2 aynı skoru verir.",
             fontsize=8.5, color=COLORS["text_secondary"])
    fig.tight_layout()
    _save(fig, "hpo_logreg_C.png")
    return fig


def plot_knn_k() -> plt.Figure:
    """k'ya göre CV ROC-AUC; uniform ve distance ayrı çizgi, mesafe türü (p) ayrı panel."""
    set_plot_style()
    cv = load_cv_results("knn")
    best = cv[cv["is_best"]].iloc[0]
    ks = sorted(cv["n_neighbors"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, p, title in zip(axes, [1, 2], ["p = 1 (Manhattan mesafesi)", "p = 2 (Öklid mesafesi)"]):
        sub = cv[cv["p"] == p]
        for weights, color, label in zip(("uniform", "distance"), SERIES, ("uniform (eşit oy)", "distance (yakın olan ağır)")):
            s = sub[sub["weights"] == weights].sort_values("n_neighbors")
            ax.fill_between(s["n_neighbors"], s["mean_test_roc_auc"] - s["std_test_roc_auc"],
                            s["mean_test_roc_auc"] + s["std_test_roc_auc"], color=color, alpha=0.12, lw=0)
            ax.plot(s["n_neighbors"], s["mean_test_roc_auc"], marker="o", ms=6, lw=2, color=color, label=label,
                    markeredgecolor="white", markeredgewidth=1)
        if int(best["p"]) == p:
            _mark_best(ax, best["n_neighbors"], best["mean_test_roc_auc"], f"en iyi: {fmt_dec(best['mean_test_roc_auc'])}")
        ax.set_xticks(ks)
        ax.set_xlabel("k (komşu sayısı)")
        ax.set_title(title, loc="left")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_dec(v, 3)))
    axes[0].set_ylabel("CV ROC-AUC (5 kat ortalaması)")
    axes[0].legend(title="Ağırlık", loc="lower right")
    fig.suptitle("KNN: komşu sayısına (k) göre CV ROC-AUC", x=0.01, ha="left")
    fig.text(0.01, -0.03, "Bant: ± 1 std (5 kat). Küçük k = gürültüye duyarlı (aşırı öğrenme), büyük k = daha düzgün sınır.",
             fontsize=8.5, color=COLORS["text_secondary"])
    fig.tight_layout()
    _save(fig, "hpo_knn_k.png")
    return fig


def plot_xgb_lr_n_estimators() -> plt.Figure:
    """learning_rate ile n_estimators'ın ROC-AUC'ye etkisi (RandomizedSearch'teki 50 aday)."""
    set_plot_style()
    cv = load_cv_results("xgb")
    best = cv[cv["is_best"]].iloc[0]
    fig, (left, right) = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1.2, 1]})

    sc = left.scatter(cv["learning_rate"], cv["n_estimators"], c=cv["mean_test_roc_auc"], cmap=SEQUENTIAL_CMAP,
                      s=60, edgecolor="white", linewidth=0.8, zorder=3)
    left.scatter([best["learning_rate"]], [best["n_estimators"]], marker="*", s=300, color=INK, zorder=4)
    left.set_xscale("log")
    _tr_ticks(left, [0.01, 0.02, 0.05, 0.1, 0.2, 0.3])
    left.set_xlabel("learning_rate (log ölçek)")
    left.set_ylabel("n_estimators (ağaç sayısı)")
    left.set_title("Her nokta bir aday; renk = CV ROC-AUC", loc="left")
    cbar = fig.colorbar(sc, ax=left, pad=0.02)
    cbar.set_label("CV ROC-AUC")
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_dec(v, 3)))
    cbar.outline.set_visible(False)

    steps = cv["learning_rate"] * cv["n_estimators"]
    right.scatter(steps, cv["mean_test_roc_auc"], s=45, color=COLORS["series_1"], edgecolor="white", linewidth=0.8, zorder=3)
    right.scatter([best["learning_rate"] * best["n_estimators"]], [best["mean_test_roc_auc"]], marker="*", s=300, color=INK, zorder=4)
    right.set_xscale("log")
    _tr_ticks(right, [2, 5, 10, 20, 50, 100, 200])
    right.set_xlabel("learning_rate × n_estimators (toplam öğrenme adımı)")
    right.set_ylabel("CV ROC-AUC")
    right.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_dec(v, 3)))
    right.set_title("Küçük adım × çok ağaç ≈ büyük adım × az ağaç", loc="left")

    fig.suptitle("XGBoost: learning_rate ve n_estimators'ın CV ROC-AUC'ye etkisi", x=0.01, ha="left")
    fig.text(0.01, -0.03, "Yıldız: seçilen aday. Diğer parametreler (derinlik, subsample …) da rastgele değiştiği için desen kabaca okunmalı.",
             fontsize=8.5, color=COLORS["text_secondary"])
    fig.tight_layout()
    _save(fig, "hpo_xgb_lr_n_estimators.png")
    return fig


def plot_threshold_curve(model: str) -> plt.Figure:
    """OOF olasılıklarında eşiğe göre precision / recall / F1; seçilen eşikler dikey çizgi.

    Aşama 5 grafiği: ham (kalibrasyon öncesi) skor ölçeğinde. Karar 5 eşikleri kalibre ölçeğe
    taşıdı; buradaki eşikler ``uncalibrated`` kaydından okunur.
    """
    set_plot_style()
    oof = pd.read_csv(OOF_PATH, index_col=0)
    curve = threshold_curve(oof["loan_status"], oof[model])
    info = uncalibrated_entry(load_json(THRESHOLD_PATH)["models"][model])
    t1, t2 = info["at_f1_threshold"], info["at_f2_threshold"]

    fig, ax = plt.subplots(figsize=(9, 4.8))
    for col, color, label in zip(("precision", "recall", "f1"), SERIES, ("Precision", "Recall", "F1")):
        ax.plot(curve["threshold"], curve[col], color=color, lw=2, label=label)
    for x, style, text in (
        (0.5, (0, (4, 3)), "0,5 (varsayılan)"),
        (t1["threshold"], "-", f"F1-maks {fmt_dec(t1['threshold'], 2)}"),
        (t2["threshold"], ":", f"F2-maks {fmt_dec(t2['threshold'], 2)}"),
    ):
        ax.axvline(x, color=COLORS["text_secondary"] if x == 0.5 else INK, lw=1.2, linestyle=style, zorder=1)
        ax.text(x + 0.008, 1.035, text, fontsize=8.5, color=INK, rotation=0, va="bottom")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)  # 1,0'a ulaşan precision çizgisi kesilmesin
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_dec(v, 1)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_dec(v, 1)))
    ax.set_xlabel("Eşik (olasılık bu değerin üstündeyse 'temerrüt' denir)")
    ax.set_ylabel("Skor (train, out-of-fold)")
    ax.set_title(f"{MODEL_LABELS[model]}: eşiğe göre precision, recall ve F1", loc="left", pad=22)
    ax.legend(loc="lower left")
    fig.text(
        0.01, -0.04,
        f"F1-maks eşikte precision {fmt_dec(t1['precision'], 3)}, recall {fmt_dec(t1['recall'], 3)}; "
        f"F2-maks eşikte precision {fmt_dec(t2['precision'], 3)}, recall {fmt_dec(t2['recall'], 3)}. "
        "Eşik test setinde değil, train OOF tahminlerinde seçildi.",
        fontsize=8.5, color=COLORS["text_secondary"],
    )
    fig.tight_layout()
    _save(fig, f"threshold_curve_{model}.png")
    return fig


# ---------------------------------------------------------------------------
# Konsol özetleri
# ---------------------------------------------------------------------------
def threshold_display(thresholds: dict) -> pd.DataFrame:
    """Aşama 5 eşik tablosu (ham skor ölçeği; kalibre kayıtlarda ``uncalibrated`` alanı okunur)."""
    rows = []
    for name, t in thresholds.items():
        t = uncalibrated_entry(t)
        f1, f2, half = t["at_f1_threshold"], t["at_f2_threshold"], t["at_0_5"]
        rows.append(
            {
                "Model": MODEL_LABELS[name],
                "OOF ROC-AUC": fmt_dec(t["oof_roc_auc"], 4),
                "0,5: P / R / F1": f"{fmt_dec(half['precision'], 3)} / {fmt_dec(half['recall'], 3)} / {fmt_dec(half['f1'], 3)}",
                "F1-maks eşik": fmt_dec(f1["threshold"], 2),
                "P / R / F1": f"{fmt_dec(f1['precision'], 3)} / {fmt_dec(f1['recall'], 3)} / {fmt_dec(f1['f1'], 3)}",
                "F2-maks eşik": fmt_dec(f2["threshold"], 2),
                "P / R / F2": f"{fmt_dec(f2['precision'], 3)} / {fmt_dec(f2['recall'], 3)} / {fmt_dec(f2['f2'], 3)}",
            }
        )
    return pd.DataFrame(rows)


def best_params_display(best: dict) -> pd.DataFrame:
    rows = []
    for name, entry in best.items():
        params = dict(entry["params"])
        if name == "logreg":  # C gösterimi (alpha = 1/C)
            params = {"C": entry["C"], "penalty": entry["penalty"], "class_weight": params["class_weight"]}
        text = ", ".join(f"{k}={fmt_num(round(v, 3)) if isinstance(v, float) else v}" for k, v in params.items())
        rows.append(
            {
                "Model": MODEL_LABELS[name],
                "Arama": f"{entry['search']} ({entry['n_fits']} fit, {entry['search_seconds']:.0f} sn)",
                "En iyi parametreler": text,
                "Dosya (MB)": "< 0,01" if entry["model_size_mb"] < 0.01 else fmt_dec(entry["model_size_mb"], 2),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    use_utf8_stdout()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 140)
    best = load_json(BEST_PARAMS_PATH)
    thresholds = load_json(THRESHOLD_PATH)

    comparison = comparison_table()
    comparison.to_csv(COMPARISON_CSV, index=False, float_format="%.6f")
    print("\nHPO öncesi / sonrası (CV, aynı 5 kat, ortalama ± std; F1/recall eşik 0,5)")
    print(comparison_display(comparison).to_string(index=False))

    print("\nEn iyi parametreler ve dosya boyutları")
    print(best_params_display(best).to_string(index=False))

    md_parts = []
    for name in ("rf", "xgb"):
        if name in best:
            table = top10_table(name)
            table.to_csv(HPO_DIR / f"{name}_top10.csv", index=False)
            md_parts.append(f"## {MODEL_LABELS[name]}: en iyi 10 konfigürasyon (CV ROC-AUC)\n\n{markdown_table(table)}\n")
            print(f"\n{MODEL_LABELS[name]}: en iyi 10 konfigürasyon")
            print(table.to_string(index=False))
    if md_parts:
        TOP10_MD.write_text("\n".join(md_parts), encoding="utf-8")

    print("\nEşikler (train OOF, Aşama 5 ham skor ölçeği; test kullanılmadı)")
    print(threshold_display(thresholds["models"]).to_string(index=False))

    if L1_COEF_PATH.exists():
        coef = pd.read_csv(L1_COEF_PATH)
        print(f"\nLogReg katsayıları (en iyi C): L1'de {int((coef['coef_l1'] == 0).sum())}/{len(coef)} tam sıfır, "
              f"L2'de {int((coef['coef_l2'] == 0).sum())}/{len(coef)}")
        print(coef.assign(coef_l1=coef["coef_l1"].map(lambda v: fmt_dec(v, 4)),
                          coef_l2=coef["coef_l2"].map(lambda v: fmt_dec(v, 4))).to_string(index=False))
        path = pd.read_csv(L1_PATH_PATH)
        print("L1 yolu (C → tam sıfır katsayı sayısı): "
              + ", ".join(f"{fmt_num(c)} → {z}/{n}" for c, z, n in zip(path["C"], path["zero_coefficients"], path["n_coefficients"])))

    for plot in (
        plot_logreg_c if "logreg" in best else None,
        plot_knn_k if "knn" in best else None,
        plot_xgb_lr_n_estimators if "xgb" in best else None,
    ):
        if plot is not None:
            plt.close(plot())
    plt.close(plot_threshold_curve(thresholds["best_model"]))
    print(f"\nGrafikler reports/figures/ altına yazıldı (eşik eğrisi: {MODEL_LABELS[thresholds['best_model']]}).")


if __name__ == "__main__":
    main()
