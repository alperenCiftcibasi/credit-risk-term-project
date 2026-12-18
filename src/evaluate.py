"""Aşama 6: test seti değerlendirmesi, anlamlılık, kalibrasyon, açıklanabilirlik, hata analizi.

Kullanım (repo kökünden):
    python -m src.evaluate                 # her şey (≈ 2 dk)
    python -m src.evaluate --skip-ablation # ablation analizi olmadan

TEST SETİ BURADA, PROJEDE İLK VE TEK KEZ KULLANILIR. Kurallar:
- Modeller, eşikler ve "en iyi model" Aşama 5'te yalnızca train CV / OOF ile belirlendi
  (``models/best_params.json``, ``models/threshold.json``). Burada sadece ÖLÇÜLÜR; test
  sonucuna bakıp hiçbir model yeniden eğitilmez, hiçbir eşik değiştirilmez.
- Dummy kaydedilmediği için burada train'e fit edilir (özelliklere bakmaz; referans çizgisi).
- Ablation ayrı bir analiz modelini train'de eğitir; final modeli DEĞİŞTİRMEZ.
- Permutation importance, SHAP ve hata analizi testte yapılır: bunlar modeli değiştirmez,
  yalnızca görülmemiş veride modelin neye dayandığını ve nerede yanıldığını anlatır.
- Karar 5 (kalibrasyon): sınıf ağırlığı kullanan modeller (LogReg, RF, XGBoost) Platt ile kalibre
  (``src/calibration.py``, yalnızca train); KNN ham tuned pipeline. Bu değerlendirme kalibre modellerle yeniden çalıştırıldı; kalibrasyon öncesi
  (içteki temel model) sonuçlar da yan yana raporlanır. Karar ve kalibratör testten bağımsızdır;
  test yalnızca "kalibrasyon görülmemiş veride de işe yarıyor mu?" sorusunu ölçer.

Çıktılar: models/metrics.json, reports/evaluation/*.csv|md, reports/figures/*.png
"""

from __future__ import annotations

import argparse
import json
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from matplotlib.ticker import FuncFormatter
from sklearn.calibration import calibration_curve
from sklearn.compose import ColumnTransformer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_validate
from sklearn.pipeline import Pipeline

from src.baseline import BASELINE_CSV, fmt_dec, fmt_mean_std, fmt_signed
from src.calibration import CALIBRATED_MODELS, METHOD_DESCRIPTION, base_pipeline, calibrate_scores, is_calibrated
from src.config import FIGURES_DIR, MODELS_DIR, RANDOM_STATE, REPORTS_DIR, USE_MISSING_INDICATOR
from src.data import load_clean_split
from src.eda import COLORS, DIVERGING_CMAP, SEQUENTIAL_CMAP, TARGET_LABELS_TR, fmt_int, fmt_num, fmt_pct, set_plot_style
from src.explain import feature_label, gain_importance, shap_explanation, transformed_feature_names
from src.hpo_report import COMPARISON_CSV, markdown_table
from src.models import MODEL_LABELS, TUNED_MODELS, make_cv, make_model_pipeline, make_tuning_estimator
from src.preprocessing import compute_loan_percent_income
from src.train import BEST_PARAMS_PATH, HPO_DIR, OOF_PATH, THRESHOLD_PATH, uncalibrated_entry, use_utf8_stdout

EVAL_DIR = REPORTS_DIR / "evaluation"
METRICS_PATH = MODELS_DIR / "metrics.json"
EVAL_MODELS = ("dummy", *TUNED_MODELS)

N_BOOTSTRAP = 1000          # test ROC-AUC güven aralığı için yeniden örnekleme sayısı
N_TIMING_ROWS = 1000        # tek satır tahmin süresi: 1000 ayrı çağrının medyanı
SHAP_SAMPLE_SIZE = 2000     # beeswarm için testten rastgele örnek
PERMUTATION_REPEATS = 10    # her özellik 10 kez karıştırılır (ortalama ± std)
CALIBRATION_BINS = 10       # eşit doluluklu (quantile) 10 kutu
ABLATION_DROP = ("loan_grade", "loan_int_rate")  # bankanın kendi risk değerlendirmesi

# Model renkleri sabit sırayla (kimlik); tüm Aşama 6 grafiklerinde aynı model aynı renk.
MODEL_COLORS = {"logreg": COLORS["series_1"], "knn": COLORS["series_2"], "rf": "#00b894", "xgb": "#f2a600"}
INK, INK_2 = COLORS["text"], COLORS["text_secondary"]
DEC3 = FuncFormatter(lambda v, _: fmt_dec(v, 3))
DEC1 = FuncFormatter(lambda v, _: fmt_dec(v, 1))
PCT0 = FuncFormatter(lambda v, _: fmt_pct(v, 0))


# ---------------------------------------------------------------------------
# Yükleme
# ---------------------------------------------------------------------------
def read_json(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_pipelines(X_train: pd.DataFrame, y_train: pd.Series) -> dict:
    """Kaydedilmiş 4 model + train'e fit edilen Dummy (referans).

    Karar 5'ten beri kayıtlı modeller ``CalibratedClassifierCV``: içinde Aşama 5'in tam pipeline'ı
    (ön işleme + model) ve Platt kalibratörü. ``base_pipeline(model)`` temel modeli verir.
    """
    pipelines = {"dummy": make_model_pipeline("dummy").fit(X_train, y_train)}
    for name in TUNED_MODELS:
        pipelines[name] = joblib.load(MODELS_DIR / f"{name}.joblib")
    return pipelines


# ---------------------------------------------------------------------------
# Metrikler
# ---------------------------------------------------------------------------
def threshold_metrics(y, p, threshold: float) -> dict:
    """Bir eşikte sınıflandırma metrikleri (temerrüt = pozitif sınıf). Kural: p ≥ eşik → 1."""
    pred = (np.asarray(p) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def single_row_latency_ms(pipeline: Pipeline, X: pd.DataFrame, n: int = N_TIMING_ROWS) -> dict:
    """Uygulamanın yaptığının aynısı: 1 satırlık ham DataFrame → tam pipeline → predict_proba.

    Ön işleme dahil ölçülür. Satırlar önceden ayrılır (dilimleme süresi ölçüme girmez); ilk
    çağrı ısınma için atılır. Medyan, arada bir yavaşlayan çağrılardan (GC vb.) etkilenmez.
    """
    rows = [X.iloc[[i]] for i in range(min(n, len(X)))]
    pipeline.predict_proba(rows[0])
    times = np.empty(len(rows))
    for i, row in enumerate(rows):
        start = time.perf_counter()
        pipeline.predict_proba(row)
        times[i] = time.perf_counter() - start
    return {"median": float(np.median(times) * 1000), "p95": float(np.percentile(times, 95) * 1000)}


def cv_fit_seconds(name: str) -> float:
    """Eğitim süresi: seçilen adayın CV'deki ortalama fit süresi (train'in 4/5'i, tek çekirdek)."""
    if name == "dummy":
        base = pd.read_csv(BASELINE_CSV)
        return float(base.loc[(base["model"] == "dummy") & (base["use_missing_indicator"] == USE_MISSING_INDICATOR),
                              "fit_time_mean"].iloc[0])
    cv = pd.read_csv(HPO_DIR / f"{name}_cv_results.csv")
    return float(cv.loc[cv["is_best"], "mean_fit_time"].iloc[0])


def bootstrap_roc_auc(y, probs: dict[str, np.ndarray], n: int = N_BOOTSTRAP, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Test setinden ``n`` kez yerine koyarak örnekleyip her örnekte ROC-AUC hesaplar.

    Bütün modeller AYNI örneklerde ölçülür (eşleşik bootstrap): iki modelin farkının dağılımı
    da aynı tablodan çıkar. Bu, "test seti biraz farklı olsaydı skor ne kadar oynardı?"
    sorusunun cevabıdır; modelin kendisi yeniden eğitilmez.
    """
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():  # tek sınıflı örnek: AUC tanımsız (pratikte olmaz)
            continue
        rows.append({name: roc_auc_score(y[idx], np.asarray(p)[idx]) for name, p in probs.items()})
    return pd.DataFrame(rows)


def ci95(values) -> list[float]:
    """Yüzdelik (percentile) bootstrap %95 aralığı."""
    lo, hi = np.percentile(np.asarray(values), [2.5, 97.5])
    return [float(lo), float(hi)]


def paired_differences(boot: pd.DataFrame, best: str) -> dict:
    """En iyi model − diğer model ROC-AUC farkı: ortalama, %95 aralık, farkın ≤ 0 olduğu örnek payı."""
    out = {}
    for name in (c for c in boot.columns if c != best):
        diff = boot[best] - boot[name]
        out[name] = {"mean": float(diff.mean()), "ci95": ci95(diff), "share_not_better": float((diff <= 0).mean())}
    return out


def uncalibrated_comparison(y, p_raw, p_cal, raw_threshold: float, cal_threshold: float) -> dict:
    """Kalibrasyon öncesi (içteki temel model) test metrikleri + kalibrasyonun neyi DEĞİŞTİRMEDİĞİ.

    Platt monoton olduğu için ROC-AUC / PR-AUC aynı kalmalı ve dönüştürülmüş eşikteki kararlar
    (TP/FP/FN/TN) birebir aynı olmalı. Değişen: olasılıkların ölçeği (Brier) ve 0,5'in anlamı
    (ham skorda 0,5 ile kalibre olasılıkta 0,5 farklı başvuruları ayırır).
    """
    before, after = threshold_metrics(y, p_raw, raw_threshold), threshold_metrics(y, p_cal, cal_threshold)
    roc_raw = float(roc_auc_score(y, p_raw))
    return {
        "threshold": raw_threshold,
        "roc_auc": roc_raw,
        "pr_auc": float(average_precision_score(y, p_raw)),
        "brier": float(brier_score_loss(y, p_raw)),
        "at_0_5": threshold_metrics(y, p_raw, 0.5),
        "decisions_identical_at_threshold": all(before[k] == after[k] for k in ("tp", "fp", "fn", "tn")),
        "roc_auc_abs_diff": abs(roc_raw - float(roc_auc_score(y, p_cal))),
    }


# ---------------------------------------------------------------------------
# Tablolar
# ---------------------------------------------------------------------------
def test_metrics_table(results: dict) -> pd.DataFrame:
    rows = []
    for name, r in results.items():
        for kind, key in (("0,5", "at_0_5"), ("seçilen", "at_threshold")):
            m = r[key]
            if m is None:
                continue
            rows.append({
                "model": name, "threshold_kind": kind, "threshold": m["threshold"],
                "accuracy": m["accuracy"], "precision": m["precision"], "recall": m["recall"], "f1": m["f1"],
                "roc_auc": r["roc_auc"], "roc_auc_ci_low": r["roc_auc_ci95"][0], "roc_auc_ci_high": r["roc_auc_ci95"][1],
                "pr_auc": r["pr_auc"], "brier": r["brier"], "predict_ms_median": r["predict_ms"]["median"],
                "cv_fit_seconds": r["cv_fit_seconds"],
            })
    return pd.DataFrame(rows)


def test_metrics_display(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Model": table["model"].map(MODEL_LABELS),
        "Eşik": [f"{k} ({fmt_dec(t, 3)})" if k == "seçilen" else "0,5" for k, t in zip(table["threshold_kind"], table["threshold"])],
        "Accuracy": [fmt_dec(v) for v in table["accuracy"]],
        "Precision": [fmt_dec(v) for v in table["precision"]],
        "Recall": [fmt_dec(v) for v in table["recall"]],
        "F1": [fmt_dec(v) for v in table["f1"]],
        "ROC-AUC [%95 GA]": [f"{fmt_dec(a)} [{fmt_dec(lo)}–{fmt_dec(hi)}]"
                            for a, lo, hi in zip(table["roc_auc"], table["roc_auc_ci_low"], table["roc_auc_ci_high"])],
        "PR-AUC": [fmt_dec(v) for v in table["pr_auc"]],
        "Brier": [fmt_dec(v) for v in table["brier"]],
        "Tahmin (ms)": [fmt_dec(v, 1) for v in table["predict_ms_median"]],
        "Fit (sn)": [fmt_dec(v, 2) for v in table["cv_fit_seconds"]],
    })


def cv_vs_test_table(results: dict, best_params: dict, thresholds: dict) -> pd.DataFrame:
    """Baseline CV, tuned CV, OOF ve test yan yana. ``test − tuned CV`` < 0 ise CV iyimser çıkmış.

    Seçim yanlılığı: tuned CV skoru, adaylar arasından EN İYİSİ seçildiği için biraz şişkin.
    Ancak test skorunun kendisi de örneklemeden oynar (bkz. %95 GA); fark GA içinde kalıyorsa
    iyimserlik bu test boyutuyla ayırt edilemeyecek kadar küçüktür.
    """
    base = pd.read_csv(BASELINE_CSV)
    base = base[base["use_missing_indicator"] == USE_MISSING_INDICATOR].set_index("model")
    rows = []
    for name in TUNED_MODELS:
        cv = best_params[name]["cv"]
        r = results[name]
        rows.append({
            "model": name,
            "baseline_cv_roc_auc": base.loc[name, "val_roc_auc_mean"],
            "tuned_cv_roc_auc": cv["roc_auc"]["mean"], "tuned_cv_roc_auc_std": cv["roc_auc"]["std"],
            "oof_roc_auc": thresholds[name]["oof_roc_auc"],
            "test_roc_auc": r["roc_auc"], "test_ci_low": r["roc_auc_ci95"][0], "test_ci_high": r["roc_auc_ci95"][1],
            "test_minus_tuned_cv": r["roc_auc"] - cv["roc_auc"]["mean"],
            "tuned_cv_inside_test_ci": r["roc_auc_ci95"][0] <= cv["roc_auc"]["mean"] <= r["roc_auc_ci95"][1],
            "tuned_cv_pr_auc": cv["average_precision"]["mean"], "test_pr_auc": r["pr_auc"],
            "test_minus_tuned_cv_pr_auc": r["pr_auc"] - cv["average_precision"]["mean"],
        })
    return pd.DataFrame(rows)


def cv_vs_test_display(table: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({
        "Model": table["model"].map(MODEL_LABELS),
        "Baseline CV": [fmt_dec(v) for v in table["baseline_cv_roc_auc"]],
        "Tuned CV": [fmt_mean_std(m, s) for m, s in zip(table["tuned_cv_roc_auc"], table["tuned_cv_roc_auc_std"])],
        "OOF": [fmt_dec(v) for v in table["oof_roc_auc"]],
        "Test [%95 GA]": [f"{fmt_dec(a)} [{fmt_dec(lo)}–{fmt_dec(hi)}]"
                          for a, lo, hi in zip(table["test_roc_auc"], table["test_ci_low"], table["test_ci_high"])],
        "Test − tuned CV": [fmt_signed(v, 4) for v in table["test_minus_tuned_cv"]],
        "CV, test GA içinde mi?": ["evet" if v else "hayır" for v in table["tuned_cv_inside_test_ci"]],
        "PR-AUC CV → test": [f"{fmt_dec(a)} → {fmt_dec(b)}" for a, b in zip(table["tuned_cv_pr_auc"], table["test_pr_auc"])],
    })


# ---------------------------------------------------------------------------
# Grafikler
# ---------------------------------------------------------------------------
def _save(fig: plt.Figure, filename: str) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES_DIR / filename, facecolor="white")


def _operating_point(y, p, threshold):
    """Seçilen eşikte (FPR, TPR, precision): eğrilerin üstündeki çalışma noktası."""
    m = threshold_metrics(y, p, threshold)
    return m["fp"] / (m["fp"] + m["tn"]), m["recall"], m["precision"]


def export_test_curves(y, probs: dict, index) -> dict[str, pd.DataFrame]:
    """Uygulamanın (Model Karşılaştırma) okuyacağı test eğrileri ve olasılıkları.

    Uygulama eğitim ya da değerlendirme hesabı YAPMAZ; ROC/PR eğrilerini bu dosyalardan çizer.
    Eşik gezgini, kaydedilmiş test olasılıklarından seçilen eşikte karışıklık matrisini sayar
    (yalnızca karşılaştırma; model ya da eşik seçimi değil).
    - test_probabilities.csv: satır (ham CSV indeksi), loan_status, her modelin olasılığı
    - roc_curves.csv / pr_curves.csv: model, eğri noktaları ve o noktanın eşiği
    """
    frames = {"test_probabilities": pd.DataFrame({"loan_status": np.asarray(y), **probs}, index=index)}
    frames["test_probabilities"].index.name = "row"
    roc, pr = [], []
    for name in TUNED_MODELS:
        fpr, tpr, roc_thr = roc_curve(y, probs[name])
        roc.append(pd.DataFrame({"model": name, "fpr": fpr, "tpr": tpr, "threshold": np.minimum(roc_thr, 1.0)}))
        # drop_intermediate: eğrinin şeklini değiştirmeyen ara noktalar atılır (dosya küçülür, AUC aynı)
        precision, recall, pr_thr = precision_recall_curve(y, probs[name], drop_intermediate=True)
        # precision_recall_curve son noktayı (recall 0, precision 1) eşiksiz ekler → eşiği 1 kabul edilir
        pr.append(pd.DataFrame({"model": name, "recall": recall, "precision": precision,
                                "threshold": np.append(pr_thr, 1.0)}))
    frames["roc_curves"] = pd.concat(roc, ignore_index=True)
    frames["pr_curves"] = pd.concat(pr, ignore_index=True)
    # Olasılıklar TAM hassasiyetle yazılır: yuvarlama, eşiğe çok yakın bir satırın kararını değiştirip
    # eşik gezgininin karışıklık matrisini metrics.json'dan ayırabilirdi. Eğri noktaları yalnızca çizim için.
    frames["test_probabilities"].to_csv(EVAL_DIR / "test_probabilities.csv")
    for name in ("roc_curves", "pr_curves"):
        frames[name].to_csv(EVAL_DIR / f"{name}.csv", index=False, float_format="%.6f")
    return frames


def plot_roc_curves(y, probs: dict, thresholds: dict, results: dict) -> plt.Figure:
    set_plot_style()
    fig, ax = plt.subplots(figsize=(7, 6.2))
    ax.plot([0, 1], [0, 1], color=INK_2, lw=1.2, linestyle=(0, (4, 3)), label="Dummy / rastgele (AUC 0,500)")
    for name in TUNED_MODELS:
        fpr, tpr, _ = roc_curve(y, probs[name])
        ax.plot(fpr, tpr, color=MODEL_COLORS[name], lw=2.6 if name == "xgb" else 2,
                label=f"{MODEL_LABELS[name]} (AUC {fmt_dec(results[name]['roc_auc'])})")
        x, r, _ = _operating_point(y, probs[name], thresholds[name]["threshold"])
        ax.scatter([x], [r], s=60, color=MODEL_COLORS[name], edgecolor="white", linewidth=1.5, zorder=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.xaxis.set_major_formatter(DEC1)
    ax.yaxis.set_major_formatter(DEC1)
    ax.set_xlabel("Yanlış pozitif oranı (iyi müşterinin riskli denme oranı)")
    ax.set_ylabel("Doğru pozitif oranı (recall)")
    ax.set_title("ROC eğrileri (test seti)", loc="left")
    ax.legend(loc="lower right")
    fig.text(0.01, -0.02, "Nokta: modelin seçilen (F1-maks, train OOF) eşiğindeki çalışma noktası.", fontsize=8.5, color=INK_2)
    fig.tight_layout()
    _save(fig, "roc_curves.png")
    return fig


def plot_pr_curves(y, probs: dict, thresholds: dict, results: dict) -> plt.Figure:
    set_plot_style()
    positive_rate = float(np.mean(y))
    fig, ax = plt.subplots(figsize=(7, 6.2))
    ax.axhline(positive_rate, color=INK_2, lw=1.2, linestyle=(0, (4, 3)),
               label=f"Dummy / rastgele = pozitif oran ({fmt_dec(positive_rate)})")
    for name in TUNED_MODELS:
        precision, recall, _ = precision_recall_curve(y, probs[name])
        ax.plot(recall, precision, color=MODEL_COLORS[name], lw=2.6 if name == "xgb" else 2,
                label=f"{MODEL_LABELS[name]} (PR-AUC {fmt_dec(results[name]['pr_auc'])})")
        _, r, pr = _operating_point(y, probs[name], thresholds[name]["threshold"])
        ax.scatter([r], [pr], s=60, color=MODEL_COLORS[name], edgecolor="white", linewidth=1.5, zorder=5)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.01)
    ax.xaxis.set_major_formatter(DEC1)
    ax.yaxis.set_major_formatter(DEC1)
    ax.set_xlabel("Recall (yakalanan temerrüt oranı)")
    ax.set_ylabel("Precision (riskli denenlerin gerçekten temerrüt oranı)")
    ax.set_title("Precision–recall eğrileri (test seti)", loc="left")
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, 0.26))  # kesikli referans çizgisinin üstünde boş bölge
    fig.text(0.01, -0.02, "Nokta: seçilen eşikteki çalışma noktası. Kesikli çizgi: özelliklere bakmayan modelin precision'ı.",
             fontsize=8.5, color=INK_2)
    fig.tight_layout()
    _save(fig, "pr_curves.png")
    return fig


def plot_confusion_matrices(results: dict) -> plt.Figure:
    """2×2 ızgara, seçilen eşikte. Renk = gerçek sınıf içindeki pay (satır yüzdesi)."""
    set_plot_style()
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.4))
    classes = [TARGET_LABELS_TR[0], TARGET_LABELS_TR[1]]
    for ax, name in zip(axes.ravel(), TUNED_MODELS):
        m = results[name]["at_threshold"]
        counts = np.array([[m["tn"], m["fp"]], [m["fn"], m["tp"]]])
        share = counts / counts.sum(axis=1, keepdims=True)
        ax.imshow(share, cmap=SEQUENTIAL_CMAP, vmin=0, vmax=1)
        for i in range(2):
            for j in range(2):
                color = "white" if share[i, j] > 0.55 else INK
                ax.text(j, i - 0.08, fmt_int(counts[i, j]), ha="center", va="center", fontsize=15, color=color, weight="bold")
                ax.text(j, i + 0.18, f"satırın {fmt_pct(share[i, j])}", ha="center", va="center", fontsize=9.5, color=color)
        ax.set_xticks([0, 1], classes)
        ax.set_yticks([0, 1], classes, rotation=90, va="center")
        ax.set_xlabel("Tahmin")
        ax.set_ylabel("Gerçek")
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(False)
        ax.set_title(f"{MODEL_LABELS[name]} (eşik {fmt_dec(m['threshold'], 3)})", loc="left")
    fig.suptitle("Karışıklık matrisleri (test seti, seçilen eşik; kalibre olasılık ölçeği)", x=0.01, ha="left")
    fig.text(0.01, -0.01, "Sol alt: kaçırılan temerrüt (yanlış negatif). Sağ üst: riskli denen iyi müşteri (yanlış pozitif).",
             fontsize=8.5, color=INK_2)
    fig.tight_layout()
    _save(fig, "confusion_matrices.png")
    return fig


def plot_hpo_before_after() -> plt.Figure:
    """CV ROC-AUC: baseline (varsayılan) vs tuned; sağda kazanç ve gürültü (std) çubuğu."""
    set_plot_style()
    comp = pd.read_csv(COMPARISON_CSV)
    comp = comp[comp["metric"] == "roc_auc"].set_index("model").loc[list(TUNED_MODELS)]
    labels = [MODEL_LABELS[m] for m in comp.index]
    x = np.arange(len(comp))
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.25, 1]})

    width = 0.36
    for offset, col, std_col, color, label in (
        (-width / 2, "baseline_mean", "baseline_std", "#c2c2c2", "Baseline (varsayılan parametreler)"),
        (width / 2, "tuned_mean", "tuned_std", COLORS["series_1"], "Tuned (Aşama 5 HPO)"),
    ):
        bars = left.bar(x + offset, comp[col], width=width - 0.03, color=color, label=label,
                        yerr=comp[std_col], ecolor=INK_2, capsize=3, error_kw={"lw": 1})
        for bar, value in zip(bars, comp[col]):
            left.text(bar.get_x() + bar.get_width() / 2, value + 0.015, fmt_dec(value), ha="center", fontsize=8.5, color=INK)
    left.set_xticks(x, labels)
    left.set_ylim(0, 1.2)  # üstte lejant için yer; çubuklar 0'dan başlar (kesik eksen yok)
    left.set_yticks(np.linspace(0, 1, 6))
    left.yaxis.set_major_formatter(DEC1)
    left.set_ylabel("CV ROC-AUC (5 kat ortalaması)")
    left.set_title("CV ROC-AUC: HPO öncesi ve sonrası", loc="left")
    left.legend(loc="upper left", ncol=2, fontsize=9)

    gains = comp["gain"]
    colors = [COLORS["series_1"] if abs(g) > n else "#c2c2c2" for g, n in zip(gains, comp["noise_std"])]
    right.bar(x, gains, width=0.55, color=colors, yerr=comp["noise_std"], ecolor=INK_2, capsize=4, error_kw={"lw": 1})
    right.axhline(0, color=INK, lw=1)
    for xi, g, n in zip(x, gains, comp["noise_std"]):
        right.text(xi, max(g, 0) + n + 0.0015, fmt_signed(g, 3) + ("" if abs(g) > n else "\n(gürültü)"),
                   ha="center", va="bottom", fontsize=8.5, color=INK)
    right.set_xticks(x, labels)
    right.yaxis.set_major_formatter(DEC3)
    right.set_ylim(min(0, gains.min()) - 0.005, gains.max() + comp["noise_std"].max() + 0.012)
    right.set_ylabel("Kazanç (tuned − baseline)")
    right.set_title("Kazanç ve gürültü düzeyi", loc="left")
    fig.text(0.01, -0.03, "Hata çubuğu: kat std'si (sağda: iki std'nin büyüğü). Gri kazanç: std'den küçük, gürültü düzeyinde.",
             fontsize=8.5, color=INK_2)
    fig.tight_layout()
    _save(fig, "hpo_before_after.png")
    return fig


def plot_test_auc_ci(cv_test: pd.DataFrame, differences: dict, best: str) -> plt.Figure:
    """Test ROC-AUC ve bootstrap %95 GA; yanında tuned CV ortalaması ± std.

    Not: iki aralığın biraz örtüşmesi farkın anlamsız olduğu demek değildir. İki model aynı
    başvurularda ölçüldüğü için doğru test, eşleşik farkın aralığıdır (``differences``).
    """
    set_plot_style()
    table = cv_test.sort_values("test_roc_auc")
    y = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(8.5, 3.9))
    ax.errorbar(table["test_roc_auc"], y + 0.12,
                xerr=[table["test_roc_auc"] - table["test_ci_low"], table["test_ci_high"] - table["test_roc_auc"]],
                fmt="o", ms=8, color=COLORS["series_1"], ecolor=COLORS["series_1"], elinewidth=2, capsize=4,
                markeredgecolor="white", label="Test (bootstrap %95 GA, 1000 örnek)")
    ax.errorbar(table["tuned_cv_roc_auc"], y - 0.12, xerr=table["tuned_cv_roc_auc_std"], fmt="D", ms=6.5,
                color=COLORS["series_2"], ecolor=COLORS["series_2"], elinewidth=1.5, capsize=3,
                markeredgecolor="white", label="Tuned CV (ortalama ± std)")
    for yi, (_, row) in zip(y, table.iterrows()):
        ax.text(row["test_ci_high"] + 0.002, yi + 0.12, fmt_dec(row["test_roc_auc"]), va="center", fontsize=9, color=INK)
    ax.set_yticks(y, [MODEL_LABELS[m] for m in table["model"]])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_dec(v, 2)))
    ax.set_xlabel("ROC-AUC")
    ax.set_ylim(-0.6, len(table) - 0.4)
    ax.set_title("Test ROC-AUC (%95 güven aralığı) ve tuned CV", loc="left")
    ax.legend(loc="lower right", fontsize=9)
    runner_up = max(differences, key=lambda m: -differences[m]["mean"])  # en iyiye en yakın model
    d = differences[runner_up]
    fig.text(0.01, -0.05,
             "Dummy (0,500) eksen ölçeği için gösterilmedi. Aralıkların örtüşmesi tek başına 'fark yok' demek değildir: "
             f"aynı başvurularda eşleşik fark {MODEL_LABELS[best]} − {MODEL_LABELS[runner_up]} = {fmt_signed(d['mean'], 3)}\n"
             f"(%95 GA [{fmt_signed(d['ci95'][0], 3)}, {fmt_signed(d['ci95'][1], 3)}], sıfırı içermiyor).",
             fontsize=8.5, color=INK_2)
    fig.tight_layout()
    _save(fig, "test_roc_auc_ci.png")
    return fig


# ---------------------------------------------------------------------------
# Kalibrasyon (Karar 5): öncesi / sonrası
# ---------------------------------------------------------------------------
def calibration_stats(y, p) -> tuple[dict, np.ndarray, np.ndarray]:
    """Brier, ortalama olasılık, en büyük kutu sapması ve güvenilirlik (reliability) eğrisi noktaları.

    Kalibrasyon: "olasılığı 0,30 denen başvuruların gerçekten %30'u temerrüde düşüyor mu?"
    Eşit doluluklu (quantile) kutular: her kutuda ≈ aynı sayıda başvuru (seyrek uçlar gürültülü olmaz).
    Brier = ortalama (olasılık − gerçek)²; 0 mükemmel. Hem ayırt etmeyi hem kalibrasyonu ölçer;
    kalibrasyon sıralamayı değiştirmediği için Brier'deki değişim kalibrasyondan gelir.
    """
    observed, predicted = calibration_curve(y, p, n_bins=CALIBRATION_BINS, strategy="quantile")
    stats = {
        "brier": float(brier_score_loss(y, p)),
        "mean_predicted": float(np.mean(p)),
        "max_bin_gap": float(np.max(np.abs(predicted - observed))),
    }
    return stats, predicted, observed


def calibration_before_after(y_test, raw_test: dict, cal_test: dict, y_oof, raw_oof: dict, cal_oof: dict,
                             train_positive_rate: float, best: str) -> tuple[dict, pd.DataFrame]:
    """Her model için kalibrasyon öncesi (temel model) ve sonrası, train OOF ve testte.

    ``cal_oof`` / ``cal_test`` yalnızca kalibre modelleri içerir. Kalibre edilmeyen model (KNN) için
    tek durum ("uncalibrated") raporlanır; anahtarlar soneksizdir (``brier``, ``mean_predicted`` ...).
    OOF "sonra": kalibratör bu OOF skorlarına fit edildi (2 parametre / 25.927 satır; iyimserlik
    ihmal edilebilir). Tarafsız kontrol testtir: kalibratör testi hiç görmedi.
    Brier referansı: herkese train temerrüt oranını söyleyen "bilgisiz" tahmin;
    Brier skill = 1 − Brier / referans (1 mükemmel, 0 bilgisiz tahmin kadar).
    """
    reference = float(np.mean((np.asarray(y_test) - train_positive_rate) ** 2))
    models, curves = {}, []
    for name in raw_test:
        calibrated = name in cal_oof
        models[name] = {"calibrated": calibrated}
        for source, y, raw, cal in (("oof_train", y_oof, raw_oof[name], cal_oof.get(name)),
                                    ("test", y_test, raw_test[name], cal_test.get(name))):
            entry = {}
            states = (("before", raw), ("after", cal)) if calibrated else (("uncalibrated", raw),)
            for state, p in states:
                stats, predicted, observed = calibration_stats(y, p)
                suffix = f"_{state}" if calibrated else ""
                entry.update({f"{key}{suffix}": value for key, value in stats.items()})
                curves.append(pd.DataFrame({"model": name, "source": source, "state": state,
                                            "mean_predicted": predicted, "observed_rate": observed}))
            models[name][source] = entry
        test = models[name]["test"]
        if calibrated:
            test["brier_skill_before"] = 1 - test["brier_before"] / reference
            test["brier_skill_after"] = 1 - test["brier_after"] / reference
        else:
            test["brier_skill"] = 1 - test["brier"] / reference
    summary = {
        "method": METHOD_DESCRIPTION,
        "best_model": best,
        "positive_rate_train": float(train_positive_rate),
        "positive_rate_test": float(np.mean(y_test)),
        "brier_reference_prior_test": reference,
        "bins": CALIBRATION_BINS,
        "strategy": "quantile",
        "rule": "Yalnızca sınıf ağırlığı kullanan modeller (LogReg, RF, XGBoost) kalibre edildi; KNN ham.",
        "calibrated_models": [name for name in raw_test if name in cal_oof],
        "note": "before = içteki temel model (Aşama 5), after = Platt kalibre. OOF 'after' değerleri kalibratörün "
                "fit edildiği skorlardır; tarafsız ölçüm testtir. Kalibre edilmeyen modelde tek durum (soneksiz).",
        "models": models,
    }
    return summary, pd.concat(curves, ignore_index=True)


def calibration_display(summary: dict, results: dict) -> pd.DataFrame:
    rows = []
    for name, m in summary["models"].items():
        oof, test = m["oof_train"], m["test"]
        if not m["calibrated"]:
            rows.append({
                "Model": MODEL_LABELS[name],
                "Eşik ham → kalibre": f"{fmt_dec(results[name]['threshold'], 2)} (kalibre edilmedi)",
                "Kararlar aynı": "—",
                "|Δ ROC-AUC| (test)": "—",
                "Brier OOF önce → sonra": f"{fmt_dec(oof['brier'], 4)} (ham)",
                "Brier test önce → sonra": f"{fmt_dec(test['brier'], 4)} (ham)",
                "Ort. olasılık test önce → sonra": f"{fmt_dec(test['mean_predicted'], 3)} (ham)",
                "Maks. kutu sapması test önce → sonra": f"{fmt_dec(test['max_bin_gap'], 3)} (ham)",
            })
            continue
        unc = results[name]["uncalibrated"]
        rows.append({
            "Model": MODEL_LABELS[name],
            "Eşik ham → kalibre": f"{fmt_dec(unc['threshold'], 2)} → {fmt_dec(results[name]['threshold'], 3)}",
            "Kararlar aynı": "evet" if unc["decisions_identical_at_threshold"] else "HAYIR",
            "|Δ ROC-AUC| (test)": f"{unc['roc_auc_abs_diff']:.1e}",
            "Brier OOF önce → sonra": f"{fmt_dec(oof['brier_before'], 4)} → {fmt_dec(oof['brier_after'], 4)}",
            "Brier test önce → sonra": f"{fmt_dec(test['brier_before'], 4)} → {fmt_dec(test['brier_after'], 4)}",
            "Ort. olasılık test önce → sonra": f"{fmt_dec(test['mean_predicted_before'], 3)} → {fmt_dec(test['mean_predicted_after'], 3)}",
            "Maks. kutu sapması test önce → sonra": f"{fmt_dec(test['max_bin_gap_before'], 3)} → {fmt_dec(test['max_bin_gap_after'], 3)}",
        })
    return pd.DataFrame(rows)


def plot_calibration_before_after(curve: pd.DataFrame, summary: dict) -> plt.Figure:
    """2 × 4 küçük çoklu grafik: satırlar train OOF / test, sütunlar modeller.

    Gri kesikli = kalibrasyon öncesi (temel model), renkli = sonrası (Platt). Kalibre edilmeyen modelde
    (KNN) yalnızca ham eğri çizilir. Köşegen = mükemmel kalibrasyon: kutudaki ortalama olasılık,
    kutudaki gerçek temerrüt oranına eşit.
    """
    set_plot_style()
    sources = (("oof_train", "Train OOF (5 kat)"), ("test", "Test seti"))
    fig, axes = plt.subplots(len(sources), len(TUNED_MODELS), figsize=(16, 8.8), sharex=True, sharey=True)
    for row, (source, source_label) in enumerate(sources):
        for col, name in enumerate(TUNED_MODELS):
            ax = axes[row, col]
            ax.plot([0, 1], [0, 1], color=INK_2, lw=1, linestyle=(0, (4, 3)), zorder=1)
            stats = summary["models"][name][source]
            calibrated = summary["models"][name]["calibrated"]
            lines = (
                ("before", "#9a9a9a", (0, (4, 2)), "white", f"Önce · Brier {fmt_dec(stats['brier_before'], 4)}"),
                ("after", MODEL_COLORS[name], "-", MODEL_COLORS[name], f"Sonra · Brier {fmt_dec(stats['brier_after'], 4)}"),
            ) if calibrated else (
                ("uncalibrated", MODEL_COLORS[name], "-", MODEL_COLORS[name], f"Ham · Brier {fmt_dec(stats['brier'], 4)}"),
            )
            for state, color, style, face, label in lines:
                part = curve[(curve["model"] == name) & (curve["source"] == source) & (curve["state"] == state)]
                ax.plot(part["mean_predicted"], part["observed_rate"], linestyle=style, lw=2, color=color, marker="o",
                        ms=5.5, markerfacecolor=face, markeredgecolor=color, markeredgewidth=1.4, label=label, zorder=3)
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1.01)
            ax.xaxis.set_major_formatter(DEC1)
            ax.yaxis.set_major_formatter(DEC1)
            ax.legend(loc="upper left", fontsize=8.5)
            if row == 0:
                ax.set_title(MODEL_LABELS[name] + ("" if calibrated else " (kalibre edilmedi)"), loc="left")
            if col == 0:
                ax.set_ylabel(f"{source_label}\nGerçekleşen temerrüt oranı")
            if row == len(sources) - 1:
                ax.set_xlabel("Ortalama olasılık (kutu içinde)")
    fig.suptitle("Kalibrasyon öncesi ve sonrası (Platt / sigmoid; 10 eşit doluluklu kutu)", x=0.01, ha="left")
    fig.text(0.01, -0.03,
             "Köşegen: mükemmel kalibrasyon. Köşegenin altı: model riski olduğundan yüksek söylüyor. "
             "Kalibratör yalnızca train OOF skorlarına fit edildi; tarafsız kontrol alttaki test satırı.\n"
             "Kural: yalnızca sınıf ağırlığı kullanan modeller kalibre edildi. KNN'de ağırlık yok; sigmoid train OOF "
             "Brier'i kötüleştirdiği için ham bırakıldı (Karar 5).",
             fontsize=8.5, color=INK_2)
    fig.tight_layout()
    _save(fig, "calibration_before_after.png")
    return fig


# ---------------------------------------------------------------------------
# Açıklanabilirlik (en iyi model)
# ---------------------------------------------------------------------------
def importance_analysis(pipeline: Pipeline, X_test: pd.DataFrame, y_test) -> tuple[pd.DataFrame, shap.Explanation]:
    """Üç farklı soru, üç yöntem:

    - gain (eğitimden): bölünmelerde bu özellik ortalama ne kadar iş gördü?
    - permutation (testte, ROC-AUC): bu özellik karıştırılıp bilgisi yok edilirse test ROC-AUC
      ne kadar düşer? Modelden bağımsız, görülmemiş veride ölçülür. İlişkili özellikler
      (not ↔ faiz, gelir ↔ oran) önemi paylaşır: biri karıştırılınca diğeri telafi eder.
    - SHAP (testten 2000 satır): her başvuruda her özelliğin skora katkısı ve yönü.
    Permutation dönüştürülmüş 19 sütunda yapılır (isimler get_feature_names_out'tan),
    böylece üç yöntem aynı özellik listesini kullanır.
    """
    names = transformed_feature_names(pipeline)
    Xt = pipeline[:-1].transform(X_test)
    perm = permutation_importance(pipeline[-1], Xt, y_test, scoring="roc_auc", n_repeats=PERMUTATION_REPEATS,
                                  random_state=RANDOM_STATE, n_jobs=-1)
    sample = X_test.sample(n=min(SHAP_SAMPLE_SIZE, len(X_test)), random_state=RANDOM_STATE)
    explanation = shap_explanation(pipeline, sample)
    table = pd.DataFrame({
        "feature": names,
        "label": [feature_label(n) for n in names],
        "gain_share": gain_importance(pipeline).reindex(names).to_numpy(),
        "permutation_roc_auc_drop": perm.importances_mean,
        "permutation_std": perm.importances_std,
        "mean_abs_shap": np.abs(explanation.values).mean(axis=0),
    })
    for col in ("gain_share", "permutation_roc_auc_drop", "mean_abs_shap"):
        table[f"rank_{col}"] = table[col].rank(ascending=False, method="min").astype(int)
    return table.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True), explanation


def _barh(ax, labels, values, color, xerr=None) -> None:
    y = np.arange(len(labels))[::-1]
    ax.barh(y, values, height=0.68, color=color, xerr=xerr, ecolor=INK_2, capsize=2, error_kw={"lw": 1})
    ax.set_yticks(y, labels)
    ax.grid(axis="y", visible=False)


def plot_gain_importance(table: pd.DataFrame, model: str) -> plt.Figure:
    set_plot_style()
    t = table.sort_values("gain_share", ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 6.6))
    _barh(ax, t["label"], t["gain_share"], COLORS["series_1"])
    for yi, v in zip(np.arange(len(t))[::-1], t["gain_share"]):
        ax.text(v + 0.003, yi, fmt_pct(v), va="center", fontsize=8.5, color=INK)
    ax.xaxis.set_major_formatter(PCT0)
    ax.set_xlabel("Gain payı (bölünme başına ortalama kayıp azalışı, toplam = %100)")
    ax.set_title(f"{MODEL_LABELS[model]}: gain özellik önemi", loc="left")
    fig.tight_layout()
    _save(fig, f"importance_gain_{model}.png")
    return fig


def plot_permutation_importance(table: pd.DataFrame, model: str) -> plt.Figure:
    set_plot_style()
    t = table.sort_values("permutation_roc_auc_drop", ascending=False)
    fig, ax = plt.subplots(figsize=(8.5, 6.6))
    _barh(ax, t["label"], t["permutation_roc_auc_drop"], COLORS["series_1"], xerr=t["permutation_std"])
    ax.axvline(0, color=INK, lw=1)
    ax.xaxis.set_major_formatter(DEC3)
    ax.set_xlabel("Test ROC-AUC düşüşü (özellik karıştırılınca; 10 tekrar ortalaması ± std)")
    ax.set_title(f"{MODEL_LABELS[model]}: permutation importance (test seti)", loc="left")
    fig.tight_layout()
    _save(fig, f"importance_permutation_{model}.png")
    return fig


def plot_shap_beeswarm(explanation: shap.Explanation, model: str) -> plt.Figure:
    """Her nokta bir başvuru; x = SHAP (log-odds katkısı), renk = özellik değeri (mavi düşük, kırmızı yüksek)."""
    set_plot_style()
    shap.plots.beeswarm(explanation, max_display=len(explanation.feature_names), show=False,
                        color=DIVERGING_CMAP, plot_size=(9.5, 7.5), color_bar_label="Özellik değeri", s=12)
    fig = plt.gcf()
    ax = fig.axes[0]
    ax.set_xlabel("SHAP değeri (log-odds'a katkı; + riski artırır, − azaltır)")
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: fmt_num(v)))  # "4" (Türkçe "4,000" binlik sanılmasın)
    ax.set_title(f"{MODEL_LABELS[model]}: SHAP özet grafiği (test setinden {fmt_int(len(explanation.values))} başvuru)",
                 loc="left", fontsize=12)
    for cbar_ax in fig.axes[1:]:
        cbar_ax.set_yticks([0, 1], ["Düşük", "Yüksek"])
    fig.text(0.01, 0.0, "Ev durumu / amaç gibi one-hot sütunlarda kırmızı = başvuru o kategoride (1), mavi = değil (0).",
             fontsize=8.5, color=INK_2)
    fig.tight_layout()
    _save(fig, f"shap_beeswarm_{model}.png")
    return fig


# ---------------------------------------------------------------------------
# Hata analizi: kaçırılan temerrütler (yanlış negatifler)
# ---------------------------------------------------------------------------
GRADE_GROUPS = {"A": "A", "B": "B", "C": "C", "D": "D–G", "E": "D–G", "F": "D–G", "G": "D–G"}
RATIO_BANDS = ([0, 0.20, 0.30, np.inf], ["< 0,20", "0,20–0,30", "≥ 0,30"])


def _outcome_frame(X: pd.DataFrame, y, p, threshold: float) -> pd.DataFrame:
    d = X.copy()
    d["y"], d["p"] = np.asarray(y), np.asarray(p)
    d["ratio"] = compute_loan_percent_income(d["loan_amnt"], d["person_income"])
    pred = d["p"] >= threshold
    d["outcome"] = np.select([(d["y"] == 1) & ~pred, (d["y"] == 1) & pred, (d["y"] == 0) & pred], ["FN", "TP", "FP"], "TN")
    d["grade_group"] = d["loan_grade"].map(GRADE_GROUPS)
    d["ratio_band"] = pd.cut(d["ratio"], RATIO_BANDS[0], labels=RATIO_BANDS[1], right=False).astype(str)
    return d


def error_comparison(d: pd.DataFrame) -> pd.DataFrame:
    """Kaçırılan temerrütler (FN) hangi açılardan yakalananlara (TP) değil, iyi müşterilere (TN) benziyor?"""
    rows = {
        "Başvuru sayısı": lambda s: fmt_int(len(s)),
        "Medyan gelir": lambda s: fmt_int(s["person_income"].median()),
        "Medyan kredi / gelir oranı": lambda s: fmt_dec(s["ratio"].median(), 3),
        "Medyan faiz (%)": lambda s: fmt_dec(s["loan_int_rate"].median(), 1),
        "Medyan kredi tutarı": lambda s: fmt_int(s["loan_amnt"].median()),
        "Not A veya B": lambda s: fmt_pct(s["loan_grade"].isin(["A", "B"]).mean()),
        "Kiracı (RENT)": lambda s: fmt_pct((s["person_home_ownership"] == "RENT").mean()),
        "Konut kredili (MORTGAGE)": lambda s: fmt_pct((s["person_home_ownership"] == "MORTGAGE").mean()),
        "Geçmiş temerrüt kaydı var": lambda s: fmt_pct((s["cb_person_default_on_file"] == "Y").mean()),
        "Medyan çalışma süresi (yıl)": lambda s: fmt_dec(s["person_emp_length"].median(), 1),
        "Medyan model olasılığı (kalibre)": lambda s: fmt_dec(s["p"].median(), 3),
    }
    columns = {
        "Kaçırılan temerrüt (FN)": d[d["outcome"] == "FN"],
        "Yakalanan temerrüt (TP)": d[d["outcome"] == "TP"],
        "İyi müşteri (TN)": d[d["outcome"] == "TN"],
    }
    return pd.DataFrame({col: {row: f(part) for row, f in rows.items()} for col, part in columns.items()}).rename_axis("Özellik")


def error_profiles(d: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """FN'lerde en sık 5 profil: not grubu × konut durumu × kredi/gelir oranı bandı.

    Her profil için: kaç FN, FN'lerin yüzde kaçı, o profildeki testteki tüm temerrütler içinde
    modelin yakaladığı pay (profil içi recall) ve profilin genel temerrüt oranı.
    """
    keys = ["grade_group", "person_home_ownership", "ratio_band"]
    fn = d[d["outcome"] == "FN"]
    counts = fn.groupby(keys).size().sort_values(ascending=False).head(top)
    rows = []
    for key, n_fn in counts.items():
        profile = d[(d[keys] == pd.Series(key, index=keys)).all(axis=1)]
        positives = profile[profile["y"] == 1]
        part = fn[(fn[keys] == pd.Series(key, index=keys)).all(axis=1)]
        rows.append({
            "Not": key[0], "Konut": key[1], "Kredi/gelir": key[2],
            "FN": int(n_fn), "FN payı": fmt_pct(n_fn / len(fn)),
            "Profilde başvuru": fmt_int(len(profile)), "Profil temerrüt oranı": fmt_pct(profile["y"].mean()),
            "Profil içi recall": fmt_pct((positives["outcome"] == "TP").mean()),
            "FN medyan gelir": fmt_int(part["person_income"].median()),
            "FN medyan faiz": fmt_dec(part["loan_int_rate"].median(), 1),
            "FN medyan olasılık": fmt_dec(part["p"].median(), 2),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Ablation: bankanın kendi risk değerlendirmesi olmadan
# ---------------------------------------------------------------------------
def ablation_pipeline(full_pipeline: Pipeline, params: dict) -> Pipeline:
    """Aynı ön işleme + ``loan_grade`` ve ``loan_int_rate`` sütunlarını atan bir adım + aynı XGBoost.

    Sütunlar modele girmeden hemen önce atılır; ön işlemenin geri kalanı birebir aynı kalır
    (faiz eksikleri yine nota göre doldurulur ama sonra ikisi de atıldığı için bilgi taşımaz).
    """
    keep = [n for n in transformed_feature_names(full_pipeline) if n not in ABLATION_DROP]
    selector = ColumnTransformer([("keep", "passthrough", keep)], remainder="drop", verbose_feature_names_out=False)
    model = make_tuning_estimator("xgb").set_params(**params)
    base = make_model_pipeline("xgb", estimator=model)
    return Pipeline([*base.steps[:-1], ("drop_bank_risk", selector.set_output(transform="pandas")), base.steps[-1]])


def run_ablation(full_pipeline: Pipeline, params: dict, X_train, y_train, X_test) -> tuple[dict, np.ndarray]:
    pipe = ablation_pipeline(full_pipeline, params)
    cv = cross_validate(pipe, X_train, y_train, cv=make_cv(), scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
                        n_jobs=-1)
    pipe.fit(X_train, y_train)
    p = pipe.predict_proba(X_test)[:, 1]
    result = {
        "dropped": list(ABLATION_DROP),
        "n_features": len(pipe[-1].feature_names_in_),
        "cv_roc_auc": {"mean": float(cv["test_roc_auc"].mean()), "std": float(cv["test_roc_auc"].std(ddof=1))},
        "cv_pr_auc": {"mean": float(cv["test_pr_auc"].mean()), "std": float(cv["test_pr_auc"].std(ddof=1))},
    }
    return result, p


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def _print(title: str, table: pd.DataFrame, index: bool = False) -> None:
    print(f"\n{title}")
    print(table.to_string(index=index))


def main(skip_ablation: bool = False) -> None:
    use_utf8_stdout()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    start = time.perf_counter()
    EVAL_DIR.mkdir(parents=True, exist_ok=True)

    split, _ = load_clean_split()
    X_train, X_test, y_train, y_test = split.X_train, split.X_test, split.y_train, split.y_test
    best_params = read_json(BEST_PARAMS_PATH)
    thr = read_json(THRESHOLD_PATH)
    thresholds, best = thr["models"], thr["best_model"]
    print(f"Test seti: {fmt_int(len(X_test))} satır, temerrüt oranı {fmt_pct(y_test.mean(), 2)}. "
          f"En iyi model (Aşama 5, CV ROC-AUC): {MODEL_LABELS[best]}")

    # 1) Tahminler ve metrikler ---------------------------------------------------
    pipelines = load_pipelines(X_train, y_train)
    probs = {name: pipe.predict_proba(X_test)[:, 1] for name, pipe in pipelines.items()}  # uygulamanın göreceği olasılık
    # Kalibrasyon öncesi skorlar (içteki temel model = Aşama 5 modeli; KNN'de modelin kendisi)
    raw_probs = {name: base_pipeline(pipelines[name]).predict_proba(X_test)[:, 1] for name in TUNED_MODELS}
    results = {}
    for name, pipe in pipelines.items():
        threshold = thresholds.get(name, {}).get("threshold")
        results[name] = {
            "label": MODEL_LABELS[name],
            "threshold": threshold,
            "roc_auc": float(roc_auc_score(y_test, probs[name])),
            "pr_auc": float(average_precision_score(y_test, probs[name])),
            "brier": float(brier_score_loss(y_test, probs[name])),
            "at_0_5": threshold_metrics(y_test, probs[name], 0.5),
            "at_threshold": threshold_metrics(y_test, probs[name], threshold) if threshold is not None else None,
            "predict_ms": single_row_latency_ms(pipe, X_test),
            "cv_fit_seconds": cv_fit_seconds(name),
            "calibrated": is_calibrated(pipe),
        }
        if results[name]["calibrated"]:
            results[name]["uncalibrated"] = uncalibrated_comparison(
                y_test, raw_probs[name], probs[name], uncalibrated_entry(thresholds[name])["threshold"], threshold)
            if not results[name]["uncalibrated"]["decisions_identical_at_threshold"]:
                print(f"  UYARI: {MODEL_LABELS[name]} dönüştürülmüş eşikte test kararları değişti")
        print(f"  {MODEL_LABELS[name]:<22} ROC-AUC {fmt_dec(results[name]['roc_auc'], 4)}  "
              f"tek satır {fmt_dec(results[name]['predict_ms']['median'], 1)} ms")

    export_test_curves(y_test, {name: probs[name] for name in TUNED_MODELS}, X_test.index)

    # 2) Ablation (analiz; final model değişmez) -----------------------------------
    ablation, p_ablation = None, None
    if not skip_ablation:
        print("\nAblation: XGBoost, aynı parametrelerle, loan_grade ve loan_int_rate olmadan (CV + test) ...")
        ablation, p_ablation = run_ablation(base_pipeline(pipelines[best]), best_params[best]["params"], X_train, y_train, X_test)

    # 3) Bootstrap: aynı örneklerde tüm modeller (+ ablation) ----------------------
    boot_probs = {name: probs[name] for name in TUNED_MODELS}
    if p_ablation is not None:
        boot_probs["ablation"] = p_ablation
    boot = bootstrap_roc_auc(y_test, boot_probs)
    boot.to_csv(EVAL_DIR / "bootstrap_roc_auc.csv", index=False, float_format="%.6f")
    for name in TUNED_MODELS:
        results[name]["roc_auc_ci95"] = ci95(boot[name])
    results["dummy"]["roc_auc_ci95"] = [0.5, 0.5]
    differences = paired_differences(boot[list(TUNED_MODELS)], best)

    if ablation is not None:
        p_test_full = probs[best]
        ablation.update({
            "test_roc_auc": float(roc_auc_score(y_test, p_ablation)),
            "test_pr_auc": float(average_precision_score(y_test, p_ablation)),
            "full_cv_roc_auc": best_params[best]["cv"]["roc_auc"]["mean"],
            "full_test_roc_auc": float(roc_auc_score(y_test, p_test_full)),
            "full_test_pr_auc": float(average_precision_score(y_test, p_test_full)),
            "test_roc_auc_drop_ci95": ci95(boot[best] - boot["ablation"]),
        })
        ablation["cv_roc_auc_drop"] = ablation["full_cv_roc_auc"] - ablation["cv_roc_auc"]["mean"]
        ablation["test_roc_auc_drop"] = ablation["full_test_roc_auc"] - ablation["test_roc_auc"]

    # 4) Tablolar ----------------------------------------------------------------
    metrics_table = test_metrics_table(results)
    metrics_table.to_csv(EVAL_DIR / "test_metrics.csv", index=False, float_format="%.6f")
    _print("Test seti sonuçları (tek seferlik; eşikler train OOF'tan)", test_metrics_display(metrics_table))

    cv_test = cv_vs_test_table(results, best_params, thresholds)
    cv_test.to_csv(EVAL_DIR / "cv_vs_test.csv", index=False, float_format="%.6f")
    _print("CV ve test yan yana (ROC-AUC)", cv_vs_test_display(cv_test))
    print(f"\nEşleşik bootstrap: {MODEL_LABELS[best]} − diğer model (test ROC-AUC farkı)")
    for name, diff in differences.items():
        print(f"  − {MODEL_LABELS[name]:<20} {fmt_signed(diff['mean'], 4)}  %95 GA [{fmt_signed(diff['ci95'][0], 4)}, "
              f"{fmt_signed(diff['ci95'][1], 4)}]  fark ≤ 0 olan örnek payı {fmt_pct(diff['share_not_better'])}")

    # 5) Kalibrasyon (Karar 5): öncesi / sonrası, train OOF + test --------------------
    calibrated_names = [name for name in TUNED_MODELS if results[name]["calibrated"]]
    if calibrated_names != list(CALIBRATED_MODELS):
        print(f"  UYARI: kayıtlı kalibre modeller {calibrated_names}, kural {list(CALIBRATED_MODELS)}")
    oof = pd.read_csv(OOF_PATH, index_col=0)
    raw_oof = {name: oof[name].to_numpy() for name in TUNED_MODELS}
    cal_oof = {name: calibrate_scores(pipelines[name], raw_oof[name]) for name in calibrated_names}
    calibration, curve = calibration_before_after(
        y_test, raw_probs, {name: probs[name] for name in calibrated_names}, oof["loan_status"], raw_oof, cal_oof,
        float(y_train.mean()), best)
    curve.to_csv(EVAL_DIR / "calibration_before_after.csv", index=False, float_format="%.6f")
    _print(f"Kalibrasyon öncesi → sonrası (Platt; test Brier referansı {fmt_dec(calibration['brier_reference_prior_test'], 4)}, "
           f"gerçek oran test {fmt_dec(calibration['positive_rate_test'], 3)})", calibration_display(calibration, results))
    print("Testte 0,5 eşiği, ham skor → kalibre olasılık (P / R / F1):")
    for name in calibrated_names:
        raw_half, cal_half = results[name]["uncalibrated"]["at_0_5"], results[name]["at_0_5"]
        print(f"  {MODEL_LABELS[name]:<20} {fmt_dec(raw_half['precision'], 3)} / {fmt_dec(raw_half['recall'], 3)} / "
              f"{fmt_dec(raw_half['f1'], 3)}  →  {fmt_dec(cal_half['precision'], 3)} / {fmt_dec(cal_half['recall'], 3)} / "
              f"{fmt_dec(cal_half['f1'], 3)}")

    # 6) Açıklanabilirlik ----------------------------------------------------------
    importance, explanation = importance_analysis(base_pipeline(pipelines[best]), X_test, y_test)  # SHAP: temel model
    importance.to_csv(EVAL_DIR / f"importance_{best}.csv", index=False, float_format="%.6f")
    _print(f"Özellik önemi ({MODEL_LABELS[best]}; SHAP sırasıyla)", pd.DataFrame({
        "Özellik": importance["label"],
        "Gain payı": [fmt_pct(v) for v in importance["gain_share"]],
        "Perm. ROC-AUC düşüşü": [f"{fmt_dec(m, 4)} ± {fmt_dec(s, 4)}" for m, s in
                                zip(importance["permutation_roc_auc_drop"], importance["permutation_std"])],
        "Ort. |SHAP|": [fmt_dec(v, 3) for v in importance["mean_abs_shap"]],
        "Sıra (gain/perm/SHAP)": [f"{a}/{b}/{c}" for a, b, c in zip(importance["rank_gain_share"],
                                  importance["rank_permutation_roc_auc_drop"], importance["rank_mean_abs_shap"])],
    }))

    # 7) Hata analizi (en iyi model, seçilen eşik) ---------------------------------
    outcomes = _outcome_frame(X_test, y_test, probs[best], thresholds[best]["threshold"])
    comparison = error_comparison(outcomes)
    profiles = error_profiles(outcomes)
    comparison.to_csv(EVAL_DIR / "error_comparison.csv")
    profiles.to_csv(EVAL_DIR / "error_profiles.csv", index=False)
    fn = outcomes[outcomes["outcome"] == "FN"]
    f2_threshold = thresholds[best]["at_f2_threshold"]["threshold"]
    error_summary = {
        "threshold": thresholds[best]["threshold"],
        "false_negatives": int(len(fn)),
        "top5_share_of_fn": float(profiles["FN"].sum() / len(fn)),
        "fn_share_above_f2_threshold": float((fn["p"] >= f2_threshold).mean()),
        "f2_threshold": f2_threshold,
    }
    _print("Kaçırılan temerrütler neden 'güvenli' görünüyor? (test, seçilen eşik)", comparison, index=True)
    _print(f"En tipik 5 FN profili (FN'lerin {fmt_pct(error_summary['top5_share_of_fn'])}'i)", profiles)
    print(f"FN'lerin {fmt_pct(error_summary['fn_share_above_f2_threshold'])}'inin skoru F2 eşiğinin "
          f"({fmt_dec(f2_threshold, 2)}) üstünde: daha düşük eşikle yakalanırlardı (bedeli daha çok yanlış alarm).")
    (EVAL_DIR / "error_analysis.md").write_text(
        "## Kaçırılan temerrütler neden güvenli görünüyor?\n\n" + markdown_table(comparison.reset_index())
        + "\n\n## En tipik 5 FN profili\n\n" + markdown_table(profiles) + "\n", encoding="utf-8")

    if ablation is not None:
        lo, hi = ablation["test_roc_auc_drop_ci95"]
        print(f"\nAblation ({', '.join(ABLATION_DROP)} çıkarıldı, {ablation['n_features']} özellik): "
              f"CV ROC-AUC {fmt_dec(ablation['full_cv_roc_auc'], 4)} → {fmt_mean_std(ablation['cv_roc_auc']['mean'], ablation['cv_roc_auc']['std'], 4)} "
              f"(düşüş {fmt_dec(ablation['cv_roc_auc_drop'], 4)}); test {fmt_dec(ablation['full_test_roc_auc'], 4)} → "
              f"{fmt_dec(ablation['test_roc_auc'], 4)} (düşüş {fmt_dec(ablation['test_roc_auc_drop'], 4)}, %95 GA "
              f"[{fmt_dec(lo, 4)}, {fmt_dec(hi, 4)}]); test PR-AUC {fmt_dec(ablation['full_test_pr_auc'])} → {fmt_dec(ablation['test_pr_auc'])}")

    # 8) Grafikler -----------------------------------------------------------------
    for fig in (
        plot_roc_curves(y_test, probs, thresholds, results),
        plot_pr_curves(y_test, probs, thresholds, results),
        plot_confusion_matrices(results),
        plot_hpo_before_after(),
        plot_test_auc_ci(cv_test, differences, best),
        plot_calibration_before_after(curve, calibration),
        plot_gain_importance(importance, best),
        plot_permutation_importance(importance, best),
        plot_shap_beeswarm(explanation, best),
    ):
        plt.close(fig)

    # 9) metrics.json ----------------------------------------------------------------
    metrics = {
        "source": "Test seti değerlendirmesi (Aşama 6; Karar 5 sonrası kayıtlı modellerle yeniden: LogReg, RF, XGBoost "
                  "Platt ile kalibre, KNN ham; her modelde 'calibrated' alanı). Model, eşik ve "
                  "kalibrasyon kararları train CV/OOF'a dayanır; test sonucuna göre hiçbir model/eşik değiştirilmedi. "
                  "Eşikler: kalibre modellerde Aşama 5 OOF eşiklerinin kalibre ölçeğe dönüşümü, KNN'de Aşama 5 eşiği (models/threshold.json); kalibre modellerin "
                  "'uncalibrated' alanı kalibrasyon öncesi (temel model) sonuçlarıdır.",
        "best_model": best,
        "best_model_criterion": "Aşama 5 tuned CV ROC-AUC (test değil)",
        "test_rows": int(len(X_test)),
        "test_positive_rate": float(y_test.mean()),
        "bootstrap": {"n": int(len(boot)), "seed": RANDOM_STATE, "method": "eşleşik, yüzdelik %95 aralık",
                      "differences_vs_best": differences},
        "timing": {"rows": N_TIMING_ROWS, "statistic": "medyan, tek satırlık DataFrame, ön işleme dahil (ms)"},
        "models": results,
        "calibration": calibration,
        "error_analysis": error_summary,
        "ablation": ablation,
    }
    METRICS_PATH.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nYazıldı: models/metrics.json, reports/evaluation/, reports/figures/ ({time.perf_counter() - start:.0f} sn)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Aşama 6: test seti değerlendirmesi")
    parser.add_argument("--skip-ablation", action="store_true", help="ablation analizini atla")
    main(skip_ablation=parser.parse_args().skip_ablation)
