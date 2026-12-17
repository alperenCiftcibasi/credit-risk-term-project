"""Duman testi: kaydedilmiş modeller yüklenip örnek başvuruya olasılık döndürüyor mu?

Streamlit uygulamasının yapacağının aynısı: joblib.load → predict_proba(form satırı).
Modeller henüz eğitilmediyse (``python -m src.train``) testler atlanır.
"""

import json

import joblib
import pytest

from src.config import MODELS_DIR
from src.models import TUNED_MODELS
from src.train import MAX_MODEL_MB, uncalibrated_entry

MODEL_PATHS = {name: MODELS_DIR / f"{name}.joblib" for name in TUNED_MODELS}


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
