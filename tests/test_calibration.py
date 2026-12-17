"""Karar 5 kalibrasyon testleri (src/calibration.py).

Platt dönüşümü σ(A·logit(p) + B), A > 0 iken artan bir fonksiyondur. Bu yüzden:
- Aşama 5 eşiği aynı fonksiyondan geçirilince kararlar (p ≥ t) birebir aynı kalır,
- ROC-AUC ve PR-AUC (yalnızca sıralamaya bakar) değişmez.
Kural: yalnızca sınıf ağırlığı kullanan modeller (LogReg, RF, XGBoost) kalibre edilir; KNN ham kalır.
Kayıtlı modeller / OOF dosyası yoksa bu dosyaya bağlı testler atlanır.
"""

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.exceptions import NotFittedError
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from src.calibration import (
    CALIBRATED_MODELS,
    base_pipeline,
    calibrate_scores,
    calibration_coefficients,
    convert_threshold,
    make_calibrated_model,
    to_logit,
    uses_class_weights,
)
from src.config import MODELS_DIR, RANDOM_STATE
from src.models import TUNED_MODELS, make_model_pipeline
from src.train import BEST_PARAMS_PATH, OOF_PATH, THRESHOLD_PATH

THRESHOLD_KEYS = ("at_f1_threshold", "at_f2_threshold")


@pytest.fixture(scope="module")
def saved():
    """Kayıtlı kalibre modeller, threshold.json kayıtları ve Aşama 5 OOF skorları."""
    paths = [MODELS_DIR / f"{name}.joblib" for name in TUNED_MODELS]
    if not (all(p.exists() for p in paths) and OOF_PATH.exists() and THRESHOLD_PATH.exists()):
        pytest.skip("modeller / OOF yok; önce python -m src.train")
    thresholds = json.loads(THRESHOLD_PATH.read_text(encoding="utf-8"))
    if "calibration" not in thresholds:
        pytest.skip("modeller henüz kalibre edilmedi; önce python -m src.calibration")
    models = {name: joblib.load(MODELS_DIR / f"{name}.joblib") for name in TUNED_MODELS}
    oof = pd.read_csv(OOF_PATH, index_col=0)
    return models, thresholds["models"], oof


# ---------------------------------------------------------------------------
# Kayıtlı dosyalardan bağımsız: küçük bir LogReg üzerinde formül ve karar eşdeğerliği
# ---------------------------------------------------------------------------
def test_conversion_formula_and_decisions_on_toy_model(clean_split):
    split, _ = clean_split
    X, y = split.X_train.head(4000), split.y_train.head(4000)
    model = make_calibrated_model(make_model_pipeline("logreg")).fit(X, y)
    base = base_pipeline(model)
    X_new = split.X_train.iloc[4000:6000]
    p_raw, p_cal = base.predict_proba(X_new)[:, 1], model.predict_proba(X_new)[:, 1]

    # sklearn'ün predict_proba'sı = bizim formülümüz σ(A·logit(p) + B)
    np.testing.assert_allclose(p_cal, calibrate_scores(model, p_raw), atol=1e-12)
    # LogReg'de kalibratör girdisi logit(predict_proba) = decision_function
    np.testing.assert_allclose(to_logit(p_raw), base.decision_function(X_new), atol=1e-8)
    for t in (0.1, 0.3, 0.5, 0.66, 0.9):
        assert np.array_equal(p_raw >= t, p_cal >= convert_threshold(model, t))
    assert roc_auc_score(split.y_train.iloc[4000:6000], p_raw) == pytest.approx(
        roc_auc_score(split.y_train.iloc[4000:6000], p_cal), abs=1e-12)


# ---------------------------------------------------------------------------
# Kayıtlı kalibre modeller
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name", CALIBRATED_MODELS)
def test_saved_model_is_single_platt_model(saved, name):
    """İstenen kurulum: sigmoid, StratifiedKFold(5, shuffle, 42), ensemble=False → tek temel model."""
    models, _, _ = saved
    model = models[name]
    assert isinstance(model, CalibratedClassifierCV)
    assert model.method == "sigmoid" and model.ensemble is False
    assert len(model.calibrated_classifiers_) == 1
    cv = model.cv
    assert isinstance(cv, StratifiedKFold) and cv.n_splits == 5 and cv.shuffle and cv.random_state == RANDOM_STATE
    a, _ = calibration_coefficients(model)
    assert a > 0  # artan dönüşüm: sıralama ve kararlar korunur
    # Parametre olarak saklanan kopya eğitilmemiş olmalı (yoksa dosyada iki tam model olur, 2 kat boyut)
    with pytest.raises(NotFittedError):
        check_is_fitted(model.estimator)
    # İçteki temel model Aşama 5'te seçilen parametrelerle eğitilmiş
    params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))[name]["params"]
    fitted = base_pipeline(model).named_steps["model"].get_params()
    assert {k: fitted[k] for k in params} == params


@pytest.mark.parametrize("name", CALIBRATED_MODELS)
def test_converted_thresholds_keep_oof_decisions(saved, name):
    """Train OOF'ta: dönüştürülmüş eşikle kararlar Aşama 5 eşiğiyle verilenlerle birebir aynı."""
    models, thresholds, oof = saved
    model, entry = models[name], thresholds[name]
    stage5 = entry["uncalibrated"]
    raw = oof[name].to_numpy()
    cal = calibrate_scores(model, raw)
    assert entry["threshold"] == entry["at_f1_threshold"]["threshold"]
    for key in THRESHOLD_KEYS:
        t_raw, t_cal = stage5[key]["threshold"], entry[key]["threshold"]
        assert t_cal == pytest.approx(convert_threshold(model, t_raw), abs=1e-12)
        assert np.array_equal(raw >= t_raw, cal >= t_cal), key
        # aynı kararlar → aynı precision / recall (yalnızca eşiğin değeri değişti)
        assert {k: v for k, v in entry[key].items() if k != "threshold"} == \
               {k: v for k, v in stage5[key].items() if k != "threshold"}


@pytest.mark.parametrize("name", CALIBRATED_MODELS)
def test_roc_auc_unchanged_by_calibration(saved, name):
    models, _, oof = saved
    y, raw = oof["loan_status"], oof[name].to_numpy()
    cal = calibrate_scores(models[name], raw)
    assert roc_auc_score(y, cal) == pytest.approx(roc_auc_score(y, raw), abs=1e-9)
    assert average_precision_score(y, cal) == pytest.approx(average_precision_score(y, raw), abs=1e-9)


@pytest.mark.parametrize("name", CALIBRATED_MODELS)
def test_model_predict_proba_matches_formula_and_keeps_decisions(saved, clean_split, name):
    """Uygulamanın kullanacağı yol (kalibre predict_proba) ile Aşama 5 yolu aynı kararı verir."""
    models, thresholds, _ = saved
    split, _ = clean_split
    X = split.X_train.sample(2000, random_state=RANDOM_STATE)
    model, entry = models[name], thresholds[name]
    p_raw = base_pipeline(model).predict_proba(X)[:, 1]
    p_cal = model.predict_proba(X)[:, 1]
    # XGBoost olasılıkları float32: formülle fark en fazla ~1e-7
    np.testing.assert_allclose(p_cal, calibrate_scores(model, p_raw), atol=1e-6)
    for key in THRESHOLD_KEYS:
        assert np.array_equal(p_raw >= entry["uncalibrated"][key]["threshold"], p_cal >= entry[key]["threshold"])


def test_calibration_moves_mean_to_base_rate(saved):
    """Platt log-loss'u küçültür ve ortalama olasılığı gerçek temerrüt oranına çeker (train OOF)."""
    _, thresholds, _ = saved
    for name in CALIBRATED_MODELS:
        c = thresholds[name]["calibration"]
        assert c["oof_mean_after"] == pytest.approx(c["positive_rate_train"], abs=0.005)
        assert c["oof_log_loss_after"] < c["oof_log_loss_before"]
    # Sınıf ağırlığıyla kaymış modellerde Brier belirgin iyileşir
    for name in ("logreg", "xgb"):
        c = thresholds[name]["calibration"]
        assert c["oof_brier_after"] < c["oof_brier_before"] - 0.005


# ---------------------------------------------------------------------------
# Kural: sınıf ağırlığı varsa kalibre et; KNN ham kalır
# ---------------------------------------------------------------------------
def test_rule_matches_class_weights(saved):
    """Kalibre edilen modeller tam olarak sınıf ağırlığı kullanan modeller."""
    models, thresholds, _ = saved
    for name in TUNED_MODELS:
        model = models[name]
        assert uses_class_weights(model) == (name in CALIBRATED_MODELS), name
        assert is_calibrated_flag(thresholds[name]) == (name in CALIBRATED_MODELS), name
        assert isinstance(model, CalibratedClassifierCV) == (name in CALIBRATED_MODELS), name


def is_calibrated_flag(entry: dict) -> bool:
    return bool(entry.get("calibration", {}).get("applied"))


def test_knn_stays_raw_tuned_pipeline(saved):
    """KNN: kaydedilen model ham tuned pipeline, eşikler Aşama 5 değerleri (F1 0,37, F2 0,22)."""
    models, thresholds, _ = saved
    knn, entry = models["knn"], thresholds["knn"]
    assert isinstance(knn, Pipeline) and not isinstance(knn, CalibratedClassifierCV)
    assert entry["scale"] == "uncalibrated" and "uncalibrated" not in entry
    assert entry["threshold"] == pytest.approx(0.37)
    assert entry["at_f2_threshold"]["threshold"] == pytest.approx(0.22)
    params = json.loads(BEST_PARAMS_PATH.read_text(encoding="utf-8"))["knn"]["params"]
    fitted = knn.named_steps["model"].get_params()
    assert {k: fitted[k] for k in params} == params
