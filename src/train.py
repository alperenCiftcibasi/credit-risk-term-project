"""Aşama 5: hiperparametre optimizasyonu (HPO), eşik seçimi ve final modellerin kaydı.

Kullanım (repo kökünden):
    python -m src.train                      # dört model, ≈ 10 dk; ilerleme reports/logs/hpo.log
    python -m src.train --models logreg knn  # yalnızca seçilen modeller (diğer kayıtlar korunur)

Her model için akış:
1. Arama: LogReg/KNN → GridSearchCV, RF/XGBoost → RandomizedSearchCV (random_state=42).
   Baseline ile AYNI 5 kat kullanılır; tüm adaylar → ``reports/hpo/<model>_cv_results.csv``.
2. En iyi aday (CV ROC-AUC) tüm train'e yeniden fit edilir → ``models/<model>.joblib``
   (``compress=3``, dosya başına < 50 MB; RF aşarsa ağaç sayısı düşürülür, PLAN önlemi).
3. Eşik: final parametrelerle ``cross_val_predict(method="predict_proba")`` → out-of-fold
   (OOF) olasılıklar. F1'i maksimize eden eşik seçilir, F2 eşiği de raporlanır.
Sonra: ``models/best_params.json``, ``models/threshold.json``,
``reports/hpo/oof_probabilities.csv`` ve ``src.hpo_report`` ile tablolar + grafikler.
4. Karar 5: ``src.calibration`` modelleri Platt (sigmoid) ile kalibre eder (yalnızca train),
   eşikleri kalibre ölçeğe dönüştürür ve ``models/<model>.joblib``'u kalibre modelle değiştirir.

Sızıntı önleme: test seti bu dosyada hiç açılmaz. Seçimler (parametre, eşik) yalnızca train
içindeki CV/OOF tahminleriyle yapılır.

Sınırlılık (rapora): aynı 5 kat hem parametre SEÇMEK hem skoru RAPORLAMAK için kullanılıyor.
En iyi aday, katlardaki şansa da uyum sağlamış olabilir; bu yüzden tuned CV skorları hafif
iyimserdir. Tarafsız tahmin Aşama 6'daki tek seferlik test seti sonucudur.
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import sys
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, ParameterGrid, cross_val_predict, cross_validate

from src.config import CV_FOLDS, MODELS_DIR, REPORTS_DIR
from src.data import load_clean_split
from src.models import (
    HPO_SCORING,
    LOGREG_ALPHA_GRID,
    MODEL_LABELS,
    TUNED_MODELS,
    make_cv,
    make_search,
)

HPO_DIR = REPORTS_DIR / "hpo"
LOG_PATH = REPORTS_DIR / "logs" / "hpo.log"
BEST_PARAMS_PATH = MODELS_DIR / "best_params.json"
THRESHOLD_PATH = MODELS_DIR / "threshold.json"
OOF_PATH = HPO_DIR / "oof_probabilities.csv"
L1_COEF_PATH = HPO_DIR / "logreg_l1_coefficients.csv"
L1_PATH_PATH = HPO_DIR / "logreg_l1_zero_path.csv"

MAX_MODEL_MB = 50.0  # GitHub (50 MB uyarı) ve Streamlit Cloud için dosya başına üst sınır
THRESHOLD_GRID = np.round(np.arange(0.01, 1.0, 0.01), 2)  # 0,01 adımlı aday eşikler


# ---------------------------------------------------------------------------
# Günlük (log) ve küçük yardımcılar
# ---------------------------------------------------------------------------
def use_utf8_stdout() -> None:
    """Konsol çıktısını UTF-8 yap.

    Windows'ta çıktı bir dosyaya yönlendirilince (arka plan çalıştırması) Python yerel kod
    sayfasını (cp1254) kullanır; "→", "−", "±" gibi karakterler UnicodeEncodeError verir.
    """
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def setup_logger() -> logging.Logger:
    """İlerleme hem konsola hem ``reports/logs/hpo.log``'a yazılır (arka planda izlemek için)."""
    use_utf8_stdout()
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("hpo")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False
    fmt = logging.Formatter("%(asctime)s | %(message)s", "%H:%M:%S")
    for handler in (logging.FileHandler(LOG_PATH, mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    return logger


def fmt_dec(v: float, digits: int = 4) -> str:
    return f"{round(float(v), digits) + 0.0:.{digits}f}".replace(".", ",")


def to_python(value):
    """numpy sayıları JSON'a yazılabilsin diye düz Python tipine çevrilir."""
    return value.item() if isinstance(value, np.generic) else value


def strip_prefix(params: dict) -> dict:
    """``model__C`` → ``C``: kayıtta pipeline önekleri gereksiz."""
    return {k.removeprefix("model__"): to_python(v) for k, v in params.items()}


def n_candidates(search) -> int:
    if isinstance(search, GridSearchCV):
        return len(ParameterGrid(search.param_grid))
    return int(search.n_iter)


def joblib_size_mb(obj) -> float:
    """Nesnenin ``compress=3`` ile kaydedildiğinde kaç MB tutacağı (diske yazmadan)."""
    buffer = io.BytesIO()
    joblib.dump(obj, buffer, compress=3)
    return buffer.tell() / 1024**2


def read_json(path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def write_json(path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 1) Arama ve sonuç tabloları
# ---------------------------------------------------------------------------
def tidy_cv_results(search, name: str) -> pd.DataFrame:
    """``cv_results_`` → okunaklı tablo: önek yok, None açıkça yazılı, en iyiden kötüye sıralı."""
    raw = search.cv_results_
    df = pd.DataFrame({k: v for k, v in raw.items() if k != "params"})
    df.columns = [c.removeprefix("param_model__") for c in df.columns]
    for key in (k for k in raw if k.startswith("param_model__")):
        # Ham diziden okunur: pandas 3 metin sütununda None'ı NaN'a çevirir, "None" kaybolurdu.
        df[key.removeprefix("param_model__")] = [
            "None" if v is None or (isinstance(v, float) and np.isnan(v)) else to_python(v) for v in raw[key]
        ]
    if name == "logreg":
        # Ders ve literatürdeki gösterim: C = 1/alpha; ceza türü l1_ratio'dan.
        df.insert(0, "C", [round(1.0 / a, 6) for a in df["alpha"]])
        df.insert(1, "penalty", ["L1" if r == 1.0 else "L2" for r in df["l1_ratio"]])
    df.insert(0, "is_best", np.arange(len(df)) == search.best_index_)
    return df.sort_values("rank_test_roc_auc", kind="stable").reset_index(drop=True)


def cv_scores_at(results: dict, index: int) -> dict:
    """Bir adayın metrik başına ortalama, std ve 5 kat skoru (öncesi/sonrası tablosu için)."""
    out = {}
    for metric in HPO_SCORING:
        folds = [float(results[f"split{i}_test_{metric}"][index]) for i in range(CV_FOLDS)]
        out[metric] = {"mean": float(np.mean(folds)), "std": float(np.std(folds, ddof=1)), "folds": folds}
    return out


def run_search(name: str, X, y, log: logging.Logger):
    search = make_search(name, y)
    n = n_candidates(search)
    log.info(f"{MODEL_LABELS[name]}: {type(search).__name__}, {n} aday × {CV_FOLDS} kat = {n * CV_FOLDS} fit başlıyor")
    start = time.perf_counter()
    search.fit(X, y)
    elapsed = time.perf_counter() - start
    i = search.best_index_
    res = search.cv_results_
    log.info(
        f"{MODEL_LABELS[name]}: arama bitti ({elapsed:.0f} sn). En iyi CV ROC-AUC "
        f"{fmt_dec(res['mean_test_roc_auc'][i])} ± {fmt_dec(res['std_test_roc_auc'][i])} | "
        f"{strip_prefix(search.best_params_)}"
    )
    HPO_DIR.mkdir(parents=True, exist_ok=True)
    tidy_cv_results(search, name).to_csv(HPO_DIR / f"{name}_cv_results.csv", index=False, float_format="%.6f")
    return search, elapsed


# ---------------------------------------------------------------------------
# 2) Dosya boyutu sınırı (PLAN: RF 50 MB'ı geçerse ağaç sayısını düşür)
# ---------------------------------------------------------------------------
def enforce_size_limit(name: str, search, X, y, log: logging.Logger):
    """Final pipeline ve CV skorlarını döndürür; gerekirse ormanı küçültür.

    Orman dosyasının boyutu ağaç sayısıyla doğru orantılıdır. Sınır aşılırsa ``n_estimators``
    orantılı olarak düşürülür (25'in katına yuvarlanır), küçültülmüş model AYNI 5 katta
    yeniden değerlendirilir ve ROC-AUC kaybı kaydedilir. Seçim yine yalnızca train CV'siyle.
    """
    final = search.best_estimator_
    params = dict(search.best_params_)
    scores = cv_scores_at(search.cv_results_, search.best_index_)
    size = joblib_size_mb(final)
    info = {"size_mb": round(size, 2), "size_constrained": False}
    if size <= MAX_MODEL_MB:
        return final, params, scores, info

    if name != "rf":
        raise RuntimeError(f"{name} modeli {size:.1f} MB > {MAX_MODEL_MB} MB; elle müdahale gerekli")
    n_old = params["model__n_estimators"]
    n_new = int(n_old * (0.9 * MAX_MODEL_MB) / size) // 25 * 25
    log.warning(f"RF {size:.1f} MB > {MAX_MODEL_MB:.0f} MB → n_estimators {n_old} → {n_new} (PLAN önlemi)")
    if n_new < 100:
        raise RuntimeError("Ağaç sayısı 100'ün altına iniyor; max_depth sınırlamak gerekir")

    params["model__n_estimators"] = n_new
    candidate = clone(search.estimator).set_params(**params)
    cv = cross_validate(candidate, X, y, cv=make_cv(), scoring=HPO_SCORING, n_jobs=-1)
    new_scores = {
        m: {"mean": float(cv[f"test_{m}"].mean()), "std": float(cv[f"test_{m}"].std(ddof=1)),
            "folds": [float(v) for v in cv[f"test_{m}"]]}
        for m in HPO_SCORING
    }
    final = candidate.fit(X, y)
    new_size = joblib_size_mb(final)
    info.update(
        {
            "size_mb": round(new_size, 2),
            "size_constrained": True,
            "original_n_estimators": n_old,
            "original_size_mb": round(size, 2),
            "original_cv_roc_auc": scores["roc_auc"]["mean"],
            "cv_roc_auc_change": new_scores["roc_auc"]["mean"] - scores["roc_auc"]["mean"],
        }
    )
    log.info(
        f"RF küçültüldü: {new_size:.1f} MB, CV ROC-AUC {fmt_dec(scores['roc_auc']['mean'])} → "
        f"{fmt_dec(new_scores['roc_auc']['mean'])} (değişim {info['cv_roc_auc_change']:+.4f})"
    )
    if new_size > MAX_MODEL_MB:
        raise RuntimeError(f"Küçültülmüş RF hâlâ {new_size:.1f} MB")
    return final, params, new_scores, info


# ---------------------------------------------------------------------------
# 3) Eşik seçimi (out-of-fold olasılıklar üzerinde)
# ---------------------------------------------------------------------------
def oof_probabilities(estimator, X, y) -> np.ndarray:
    """Her satırın olasılığı, o satırı eğitimde GÖRMEMİŞ bir kat modelinden gelir (OOF).

    Böylece eşik, eğitim verisini ezberlemiş bir modelin aşırı güvenli olasılıklarıyla değil,
    görülmemiş veriye benzeyen tahminlerle seçilir; test seti yine kullanılmaz.
    """
    proba = cross_val_predict(clone(estimator), X, y, cv=make_cv(), method="predict_proba", n_jobs=-1)
    return proba[:, 1]


def threshold_curve(y, p, grid=THRESHOLD_GRID) -> pd.DataFrame:
    """Her aday eşikte precision, recall, F1 ve F2 (temerrüt = pozitif sınıf).

    F2 = 5·P·R / (4·P + R): recall'a precision'dan 2 kat önem verir (β = 2). Bankada riskli
    krediyi kaçırmak (FN) yanlış alarmdan (FP) pahalıysa F2 eşiği daha düşük çıkar.
    """
    y = np.asarray(y).astype(bool)
    p = np.asarray(p)
    rows = []
    for t in grid:
        pred = p >= t
        tp = int((pred & y).sum())
        fp = int((pred & ~y).sum())
        fn = int((~pred & y).sum())
        precision = tp / (tp + fp) if tp + fp else np.nan  # hiç pozitif tahmin yoksa tanımsız
        recall = tp / (tp + fn)
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        f2 = 5 * tp / (5 * tp + 4 * fn + fp) if tp else 0.0
        rows.append({"threshold": float(t), "precision": precision, "recall": recall, "f1": f1, "f2": f2,
                     "predicted_positive_share": float(pred.mean())})
    return pd.DataFrame(rows)


def uncalibrated_entry(entry: dict) -> dict:
    """``threshold.json``'daki bir modelin Aşama 5 (kalibrasyon öncesi, ham skor ölçeği) eşik kaydı.

    Karar 5'ten sonra kayıtlar kalibre ölçektedir ve Aşama 5 değerleri ``uncalibrated`` alanında
    saklanır (``src/calibration.py``). OOF ham skor eğrilerini çizen kod bunu kullanır.
    """
    return entry.get("uncalibrated", entry)


def select_thresholds(y, p) -> dict:
    """F1'i maksimize eden eşik (uygulamanın kullanacağı) + F2 eşiği + 0,5 karşılaştırması."""
    curve = threshold_curve(y, p)
    f1_row = curve.loc[curve["f1"].idxmax()]
    f2_row = curve.loc[curve["f2"].idxmax()]
    half = curve.loc[np.isclose(curve["threshold"], 0.5)].iloc[0]

    def pick(row) -> dict:
        return {k: round(float(row[k]), 4) for k in ("threshold", "precision", "recall", "f1", "f2")}

    return {
        "threshold": round(float(f1_row["threshold"]), 2),
        "criterion": "f1",
        "at_f1_threshold": pick(f1_row),
        "at_f2_threshold": pick(f2_row),
        "at_0_5": pick(half),
        "oof_roc_auc": round(float(roc_auc_score(y, p)), 4),
        "oof_pr_auc": round(float(average_precision_score(y, p)), 4),
    }


# ---------------------------------------------------------------------------
# LogReg: L1'in gerçekten uygulandığının kanıtı (sıfır katsayılar)
# ---------------------------------------------------------------------------
def l1_coefficient_check(search, X, y, log: logging.Logger) -> None:
    """En iyi C'de L1 (l1_ratio=1) ve L2 (l1_ratio=0) katsayıları + C yolu boyunca sıfır sayısı.

    L1 cezası |w| toplamını küçültür; köşeli olduğu için bazı katsayıları TAM sıfıra iter
    (özellik seçimi). L2 cezası w² toplamını küçültür; katsayıları küçültür ama sıfırlamaz.
    """
    best = dict(search.best_params_)
    coefs = {}
    for l1_ratio, label in ((1.0, "l1"), (0.0, "l2")):
        pipe = clone(search.estimator).set_params(**{**best, "model__l1_ratio": l1_ratio}).fit(X, y)
        coefs[label] = pipe.named_steps["model"].coef_.ravel()
        names = pipe[:-1].get_feature_names_out()
    table = pd.DataFrame({"feature": names, "coef_l1": coefs["l1"], "coef_l2": coefs["l2"]})
    table.to_csv(L1_COEF_PATH, index=False, float_format="%.6f")

    best_c = 1.0 / best["model__alpha"]
    log.info(
        f"LogReg katsayıları (C = {best_c:g}, class_weight = {best['model__class_weight']}): "
        f"L1'de {int((table['coef_l1'] == 0).sum())}/{len(table)} katsayı tam 0, "
        f"L2'de {int((table['coef_l2'] == 0).sum())}/{len(table)}"
    )

    path = []
    for alpha in LOGREG_ALPHA_GRID:
        pipe = clone(search.estimator).set_params(**{**best, "model__alpha": alpha, "model__l1_ratio": 1.0}).fit(X, y)
        w = pipe.named_steps["model"].coef_.ravel()
        path.append({"C": round(1.0 / alpha, 6), "alpha": alpha, "zero_coefficients": int((w == 0).sum()),
                     "n_coefficients": int(w.size)})
    pd.DataFrame(path).to_csv(L1_PATH_PATH, index=False)
    log.info("L1 sıfır katsayı yolu (C: sıfır sayısı): " + ", ".join(f"{r['C']:g}: {r['zero_coefficients']}" for r in path))


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def main(models: tuple[str, ...] = TUNED_MODELS) -> None:
    log = setup_logger()
    start = time.perf_counter()
    split, _ = load_clean_split()
    X, y = split.X_train, split.y_train  # test seti burada KULLANILMAZ
    total_fits = sum(n_candidates(make_search(m, y)) * CV_FOLDS for m in models)
    log.info(
        f"Aşama 5 HPO: {len(X)} train satırı, modeller {list(models)}. "
        f"Arama {total_fits} fit + {len(models)} refit + {len(models) * CV_FOLDS} OOF fit"
    )

    best_params = read_json(BEST_PARAMS_PATH)
    thresholds = read_json(THRESHOLD_PATH).get("models", {})
    oof = pd.read_csv(OOF_PATH, index_col=0) if OOF_PATH.exists() else pd.DataFrame(index=X.index)
    oof = oof.reindex(X.index)
    oof["loan_status"] = y

    for step, name in enumerate(models, start=1):
        log.info(f"[{step}/{len(models)}] {MODEL_LABELS[name]}")
        search, search_seconds = run_search(name, X, y, log)
        if name == "logreg":
            l1_coefficient_check(search, X, y, log)

        final, params, scores, size_info = enforce_size_limit(name, search, X, y, log)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        path = MODELS_DIR / f"{name}.joblib"
        joblib.dump(final, path, compress=3)
        size_mb = path.stat().st_size / 1024**2
        log.info(f"Kaydedildi: models/{path.name} ({size_mb:.2f} MB)")

        p = oof_probabilities(final, X, y)
        oof[name] = p
        thresholds[name] = select_thresholds(y, p)
        t = thresholds[name]
        log.info(
            f"Eşik (OOF): F1-maks {fmt_dec(t['threshold'], 2)} → F1 {fmt_dec(t['at_f1_threshold']['f1'])}, "
            f"recall {fmt_dec(t['at_f1_threshold']['recall'])} | F2-maks {fmt_dec(t['at_f2_threshold']['threshold'], 2)} "
            f"| 0,5'te F1 {fmt_dec(t['at_0_5']['f1'])}"
        )

        clean = strip_prefix(params)
        entry = {
            "search": type(search).__name__,
            "n_candidates": n_candidates(search),
            "n_fits": n_candidates(search) * CV_FOLDS,
            "search_seconds": round(search_seconds, 1),
            "params": clean,
            "cv": scores,
            "model_file": f"models/{path.name}",
            "model_size_mb": round(size_mb, 2),
            **{k: v for k, v in size_info.items() if k != "size_mb"},
        }
        if name == "logreg":
            entry["C"] = round(1.0 / clean["alpha"], 6)
            entry["penalty"] = "L1" if clean["l1_ratio"] == 1.0 else "L2"
        best_params[name] = entry

    ordered = {m: best_params[m] for m in TUNED_MODELS if m in best_params}
    write_json(BEST_PARAMS_PATH, ordered)
    best_model = max(ordered, key=lambda m: ordered[m]["cv"]["roc_auc"]["mean"])
    write_json(
        THRESHOLD_PATH,
        {
            "source": "train üzerinde 5 katlı out-of-fold olasılıklar (cross_val_predict); test seti kullanılmadı",
            "criterion": "F1'i maksimize eden eşik (0,01 adımlı ızgara); F2 eşiği bilgi amaçlı",
            "best_model": best_model,
            "models": {m: thresholds[m] for m in TUNED_MODELS if m in thresholds},
        },
    )
    oof[["loan_status", *[m for m in TUNED_MODELS if m in oof.columns]]].to_csv(OOF_PATH, float_format="%.6f")
    log.info(f"Bitti: {time.perf_counter() - start:.0f} sn. En iyi model (CV ROC-AUC): {MODEL_LABELS[best_model]}")

    from src import calibration, hpo_report  # tablolar ve grafikler kaydedilmiş dosyalardan üretilir

    hpo_report.main()  # Aşama 5 tabloları ham skor ölçeğinde
    calibration.main(models)  # Karar 5: Platt kalibrasyonu + eşik dönüşümü


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aşama 5: HPO, eşik seçimi, model kaydı")
    parser.add_argument("--models", nargs="+", choices=TUNED_MODELS, default=list(TUNED_MODELS))
    return parser.parse_args()


if __name__ == "__main__":
    main(tuple(parse_args().models))
