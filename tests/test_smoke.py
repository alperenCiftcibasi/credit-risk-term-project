"""Duman testi: kaydedilmiş modeller yüklenip örnek başvuruya olasılık döndürüyor mu?

Streamlit uygulamasının yapacağının aynısı: joblib.load → predict_proba(form satırı).
Modeller henüz eğitilmediyse (``python -m src.train``) testler atlanır.
"""

import json

import joblib
import numpy as np
import pytest

from src.calibration import is_calibrated
from src.config import MODELS_DIR
from src.models import TUNED_MODELS
from src.train import MAX_MODEL_MB, uncalibrated_entry

MODEL_PATHS = {name: MODELS_DIR / f"{name}.joblib" for name in TUNED_MODELS}


def test_all_models_share_predict_proba_interface(clean_split):
    """Uygulama dört modeli aynı biçimde kullanacak: joblib.load → predict_proba → p ≥ eşik.

    Kalibre (CalibratedClassifierCV) ya da ham (Pipeline) olması fark etmez; eşik her zaman
    modelin kendi predict_proba ölçeğindedir (threshold.json). metrics.json'daki "calibrated"
    alanı kayıtlı nesneyle tutarlı olmalı.
    """
    if not all(p.exists() for p in MODEL_PATHS.values()):
        pytest.skip("modeller yok; önce python -m src.train")
    split, _ = clean_split
    X = split.X_test.head(200)
    thresholds = json.loads((MODELS_DIR / "threshold.json").read_text(encoding="utf-8"))["models"]
    metrics_path = MODELS_DIR / "metrics.json"
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))["models"] if metrics_path.exists() else {}
    for name in TUNED_MODELS:
        model = joblib.load(MODEL_PATHS[name])
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)
        assert np.allclose(proba.sum(axis=1), 1.0)
        assert ((proba >= 0) & (proba <= 1)).all()
        decisions = proba[:, 1] >= thresholds[name]["threshold"]
        assert decisions.dtype == bool and 0 < decisions.sum() < len(X)
        if name in metrics:
            assert metrics[name]["calibrated"] == is_calibrated(model), name


@pytest.mark.parametrize("name", TUNED_MODELS)
def test_saved_model_predicts_form_row(form_row, name):
    path = MODEL_PATHS[name]
    if not path.exists():
        pytest.skip(f"{path.name} yok; önce python -m src.train")
    assert path.stat().st_size / 1024**2 < MAX_MODEL_MB  # GitHub / Streamlit Cloud sınırı
    model = joblib.load(path)
    proba = model.predict_proba(form_row)
    assert proba.shape == (1, 2)
    assert 0.0 <= proba[0, 1] <= 1.0


def test_threshold_and_params_files_are_consistent():
    params_path, threshold_path = MODELS_DIR / "best_params.json", MODELS_DIR / "threshold.json"
    if not (params_path.exists() and threshold_path.exists()):
        pytest.skip("best_params.json / threshold.json yok; önce python -m src.train")
    params = json.loads(params_path.read_text(encoding="utf-8"))
    thresholds = json.loads(threshold_path.read_text(encoding="utf-8"))
    assert set(thresholds["models"]) == set(params)
    assert thresholds["best_model"] in params
    for name, t in thresholds["models"].items():
        assert 0 < t["threshold"] < 1
        assert t["at_f2_threshold"]["threshold"] <= t["threshold"]  # F2 eşiği daha düşük (recall öncelikli)
        assert 0 < uncalibrated_entry(t)["threshold"] < 1  # Aşama 5 (ham skor) eşiği de saklı
