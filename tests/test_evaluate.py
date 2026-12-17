"""Aşama 6 değerlendirme yardımcıları ve metrics.json tutarlılığı (src/evaluate.py)."""

import json

import numpy as np
import pandas as pd
import pytest

from src.calibration import CALIBRATED_MODELS
from src.evaluate import (
    ABLATION_DROP,
    METRICS_PATH,
    ablation_pipeline,
    bootstrap_roc_auc,
    ci95,
    paired_differences,
    threshold_metrics,
)
from src.models import TUNED_MODELS, make_model_pipeline, make_tuning_estimator


def test_threshold_metrics_hand_calculation():
    y = [0, 0, 1, 1, 1]
    p = [0.1, 0.7, 0.4, 0.8, 0.9]
    m = threshold_metrics(y, p, 0.5)  # tahmin [0, 1, 0, 1, 1] → TP=2, FP=1, FN=1, TN=1
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (2, 1, 1, 1)
    assert m["precision"] == pytest.approx(2 / 3)
    assert m["recall"] == pytest.approx(2 / 3)
    assert m["accuracy"] == pytest.approx(3 / 5)
    # Eşik kuralı train'deki ile aynı: p ≥ eşik → pozitif
    assert threshold_metrics(y, p, 0.4)["tp"] == 3


def test_bootstrap_is_paired_and_reproducible():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    good = y * 0.6 + rng.uniform(0, 0.4, 500)
    worse = y * 0.2 + rng.uniform(0, 0.8, 500)
    boot_a = bootstrap_roc_auc(y, {"good": good, "worse": worse}, n=200, seed=42)
    boot_b = bootstrap_roc_auc(y, {"good": good, "worse": worse}, n=200, seed=42)
    pd.testing.assert_frame_equal(boot_a, boot_b)  # aynı tohum → aynı örnekler
    lo, hi = ci95(boot_a["good"])
    assert lo <= boot_a["good"].median() <= hi
    diff = paired_differences(boot_a, "good")["worse"]
    assert diff["ci95"][0] > 0 and diff["share_not_better"] == 0  # açık fark sıfırı içermez


def test_ablation_pipeline_drops_bank_risk_columns(clean_split):
    split, _ = clean_split
    X, y = split.X_train.head(3000), split.y_train.head(3000)
    full = make_model_pipeline("xgb", estimator=make_tuning_estimator("xgb").set_params(n_estimators=20)).fit(X, y)
    ablation = ablation_pipeline(full, {"n_estimators": 20}).fit(X, y)
    used = list(ablation[-1].feature_names_in_)
    assert len(used) == 17
    assert not set(ABLATION_DROP) & set(used)
    assert ablation.predict_proba(split.X_test.head(5)).shape == (5, 2)


def test_metrics_json_is_consistent():
    """Kaydedilmiş metrics.json: eşikler train'den, en iyi model CV'den, sayılar mantıklı."""
    if not METRICS_PATH.exists():
        pytest.skip("metrics.json yok; önce python -m src.evaluate")
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    thresholds = json.loads((METRICS_PATH.parent / "threshold.json").read_text(encoding="utf-8"))
    assert metrics["best_model"] == thresholds["best_model"]  # seçim testten değil, Aşama 5'ten
    for name in TUNED_MODELS:
        m = metrics["models"][name]
        assert m["threshold"] == thresholds["models"][name]["threshold"]
        lo, hi = m["roc_auc_ci95"]
        assert lo <= m["roc_auc"] <= hi
        at = m["at_threshold"]
        assert at["tp"] + at["fp"] + at["fn"] + at["tn"] == metrics["test_rows"]
        assert m["predict_ms"]["median"] > 0
        # Karar 5: yalnızca sınıf ağırlığı kullanan modeller kalibre; KNN ham
        cal = metrics["calibration"]["models"][name]
        assert m["calibrated"] == cal["calibrated"] == (name in CALIBRATED_MODELS)
        if not m["calibrated"]:
            assert "uncalibrated" not in m
            assert m["brier"] == pytest.approx(cal["test"]["brier"])
            assert {"brier", "mean_predicted", "max_bin_gap"} <= set(cal["oof_train"])
            continue
        # Kalibrasyon sıralamayı ve dönüştürülmüş eşikteki kararları değiştirmedi (testte de)
        unc = m["uncalibrated"]
        assert unc["decisions_identical_at_threshold"]
        assert unc["roc_auc_abs_diff"] < 1e-9
        assert unc["threshold"] == thresholds["models"][name]["uncalibrated"]["threshold"]
        for source in ("oof_train", "test"):
            assert {"brier_before", "brier_after"} <= set(cal[source])
        assert m["brier"] == pytest.approx(cal["test"]["brier_after"])
        assert unc["brier"] == pytest.approx(cal["test"]["brier_before"])
    assert metrics["models"]["dummy"]["roc_auc"] == pytest.approx(0.5)
    assert metrics["models"]["dummy"]["calibrated"] is False
