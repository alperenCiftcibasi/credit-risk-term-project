"""Model pipeline'ları ve dengesizlik yöntemleri testleri (src/models.py)."""

import numpy as np
import pytest
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.model_selection import train_test_split

from src.config import RANDOM_STATE, USE_MISSING_INDICATOR
from src.models import (
    MODEL_NAMES,
    PREPROCESSOR_KIND,
    make_cv,
    make_estimator,
    make_model_pipeline,
    negative_positive_ratio,
)
from src.preprocessing import PREPROCESSOR_FACTORIES

INDICATOR = "missingindicator_person_emp_length"


@pytest.fixture(scope="module")
def small_train(clean_split):
    """Hızlı testler için train'den 2.000 satırlık stratified örnek."""
    split, _ = clean_split
    X, _, y, _ = train_test_split(
        split.X_train, split.y_train, train_size=2000, stratify=split.y_train, random_state=RANDOM_STATE
    )
    return X, y


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_every_model_pipeline_fits_and_predicts(small_train, form_row, name):
    X, y = small_train
    pipe = make_model_pipeline(name).fit(X, y)
    proba = pipe.predict_proba(form_row)
    assert proba.shape == (1, 2)
    assert np.all((proba >= 0) & (proba <= 1))


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_pipeline_is_flat_and_prefix_is_preprocessor(small_train, name):
    """pipe[:-1] = preprocessor: SHAP için sütun isimleri buradan alınacak."""
    X, y = small_train
    pipe = make_model_pipeline(name).fit(X, y)
    assert [s for s, _ in pipe.steps] == ["percent_income", "int_rate_imputer", "columns", "model"]
    expected = PREPROCESSOR_FACTORIES[PREPROCESSOR_KIND[name]]().fit(X).get_feature_names_out()
    assert list(pipe[:-1].get_feature_names_out()) == list(expected)


@pytest.mark.parametrize("name", ["logreg", "xgb"])
def test_smote_resamples_only_during_fit(small_train, name):
    X, y = small_train
    pipe = make_model_pipeline(name, balancing="smote").fit(X, y)
    assert isinstance(pipe, ImbPipeline)
    steps = [s for s, _ in pipe.steps]
    assert steps[-2:] == ["smote", "model"]
    # Ağaç preprocessor'ı ölçeksiz: SMOTE'un mesafe hesabı için önüne ölçekleyici eklenir.
    assert ("scale_for_smote" in steps) == (PREPROCESSOR_KIND[name] == "tree")
    # Tahmin sırasında örnekleyici atlanır: satır sayısı değişmez.
    assert len(pipe.predict_proba(X)) == len(X)
    # Örnekleyiciden önceki kısım normal bir dönüştürücüdür (SMOTE'lu pipeline'da preprocessor = pipe[:-2]).
    assert len(pipe[:-2].transform(X)) == len(X)


def test_xgb_class_weight_is_negative_positive_ratio(small_train):
    X, y = small_train
    pipe = make_model_pipeline("xgb", balancing="weights", y=y)
    expected = (y == 0).sum() / (y == 1).sum()
    assert pipe.named_steps["model"].scale_pos_weight == pytest.approx(expected)
    assert negative_positive_ratio(y) == pytest.approx(expected)


def test_balanced_class_weight_for_logreg_and_rf():
    assert make_estimator("logreg", balancing="weights").class_weight == "balanced"
    assert make_estimator("rf", balancing="weights").class_weight == "balanced"
    assert make_estimator("logreg").class_weight is None  # baseline: dengeleme yok


@pytest.mark.parametrize("name", ["knn", "dummy"])
def test_class_weights_unsupported_models_raise(name):
    with pytest.raises(ValueError):
        make_estimator(name, balancing="weights")


def test_xgb_weights_require_y():
    with pytest.raises(ValueError):
        make_model_pipeline("xgb", balancing="weights")


@pytest.mark.parametrize("name", ["logreg", "rf", "xgb"])
def test_models_are_reproducible_and_single_threaded(name):
    est = make_estimator(name)
    assert est.get_params()["random_state"] == RANDOM_STATE
    if "n_jobs" in est.get_params():
        assert est.get_params()["n_jobs"] in (None, 1)


@pytest.mark.parametrize("kind", PREPROCESSOR_FACTORIES)
def test_default_missing_indicator_follows_config(small_train, kind):
    X, _ = small_train
    names = PREPROCESSOR_FACTORIES[kind]().fit(X).get_feature_names_out()
    assert (INDICATOR in names) == USE_MISSING_INDICATOR


def test_cv_folds_are_stratified_and_identical_each_time(small_train):
    X, y = small_train
    first = [val.tolist() for _, val in make_cv().split(X, y)]
    second = [val.tolist() for _, val in make_cv().split(X, y)]
    assert first == second  # aynı katlar → yöntem karşılaştırmaları adil
    rates = [y.iloc[val].mean() for val in map(np.array, first)]
    assert max(rates) - min(rates) < 0.01
