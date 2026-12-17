"""HPO kurulumu, eşik seçimi ve sonuç tablosu testleri (src/models.py arama kısmı, src/train.py)."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold, train_test_split

from src.config import RANDOM_STATE
from src.models import (
    LOGREG_ALPHA_GRID,
    LOGREG_C_GRID,
    make_model_pipeline,
    make_search,
    make_tuning_estimator,
    negative_positive_ratio,
)
from src.train import joblib_size_mb, n_candidates, select_thresholds, threshold_curve, tidy_cv_results


@pytest.fixture(scope="module")
def y_train(clean_split):
    split, _ = clean_split
    return split.y_train


# ---------------------------------------------------------------------------
# Arama kurulumu PLAN'daki uzaylarla uyumlu mu?
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("name, kind, n", [("logreg", GridSearchCV, 24), ("knn", GridSearchCV, 28),
                                           ("rf", RandomizedSearchCV, 40), ("xgb", RandomizedSearchCV, 50)])
def test_search_types_and_budgets(y_train, name, kind, n):
    search = make_search(name, y_train)
    assert isinstance(search, kind)
    assert n_candidates(search) == n
    assert search.refit == "roc_auc"
    assert set(search.scoring) == {"roc_auc", "average_precision", "f1", "recall"}
    assert search.n_jobs == -1
    assert search.estimator.named_steps["model"].get_params().get("n_jobs", 1) in (None, 1)
    if kind is RandomizedSearchCV:
        assert search.random_state == RANDOM_STATE


def test_search_uses_same_folds_as_baseline(y_train):
    cv = make_search("logreg", y_train).cv
    assert isinstance(cv, StratifiedKFold)
    assert (cv.n_splits, cv.shuffle, cv.random_state) == (5, True, RANDOM_STATE)


def test_logreg_grid_is_plan_grid_in_new_api():
    """sklearn 1.10: penalty → l1_ratio (0 = L2, 1 = L1), C → alpha = 1/C. Izgara PLAN'daki C'lerle aynı."""
    assert np.allclose([1 / a for a in LOGREG_ALPHA_GRID], LOGREG_C_GRID)
    est = make_tuning_estimator("logreg")
    assert est.solver == "newton-cd-gram"


def test_xgb_scale_pos_weight_candidates(y_train):
    space = make_search("xgb", y_train).param_distributions
    assert space["model__scale_pos_weight"] == [1.0, pytest.approx(negative_positive_ratio(y_train))]
    assert make_tuning_estimator("xgb").get_params()["tree_method"] == "hist"


# ---------------------------------------------------------------------------
# cv_results_ tablosu: None açıkça yazılı, C gösterimi, sıralı
# ---------------------------------------------------------------------------
def test_tidy_cv_results_keeps_none_and_shows_c(clean_split):
    split, _ = clean_split
    X, _, y, _ = train_test_split(split.X_train, split.y_train, train_size=1000,
                                  stratify=split.y_train, random_state=RANDOM_STATE)
    pipe = make_model_pipeline("logreg", estimator=make_tuning_estimator("logreg"))
    grid = {"model__alpha": [1.0, 10.0], "model__l1_ratio": [0.0, 1.0], "model__class_weight": [None, "balanced"]}
    # Gerçek aramadaki gibi sözlükle puanlama → sütun adı rank_test_roc_auc olur
    search = GridSearchCV(pipe, grid, scoring={"roc_auc": "roc_auc"}, refit="roc_auc", cv=2).fit(X, y)
    table = tidy_cv_results(search, "logreg")
    assert set(table["class_weight"]) == {"None", "balanced"}
    assert set(table["C"]) == {1.0, 0.1}
    assert set(table["penalty"]) == {"L1", "L2"}
    assert table["is_best"].sum() == 1 and table.loc[0, "is_best"]
    assert table["rank_test_roc_auc"].is_monotonic_increasing


# ---------------------------------------------------------------------------
# Eşik seçimi
# ---------------------------------------------------------------------------
def test_threshold_curve_matches_hand_calculation():
    y = [0, 0, 1, 1]
    p = [0.1, 0.6, 0.4, 0.9]
    row = threshold_curve(y, p).set_index("threshold").loc[0.5]
    # 0,5'te tahmin [0, 1, 0, 1] → TP=1, FP=1, FN=1
    assert row["precision"] == pytest.approx(0.5)
    assert row["recall"] == pytest.approx(0.5)
    assert row["f1"] == pytest.approx(0.5)
    assert row["f2"] == pytest.approx(5 * 1 / (5 * 1 + 4 * 1 + 1))


def test_select_thresholds_picks_curve_maxima():
    rng = np.random.default_rng(RANDOM_STATE)
    y = rng.integers(0, 2, 2000)
    p = np.clip(0.35 * y + rng.uniform(0, 0.65, 2000), 0, 1)  # gürültülü ama ayrışan skorlar
    result = select_thresholds(y, p)
    curve = threshold_curve(y, p)
    assert result["at_f1_threshold"]["f1"] == pytest.approx(curve["f1"].max(), abs=1e-4)
    assert result["at_f2_threshold"]["f2"] == pytest.approx(curve["f2"].max(), abs=1e-4)
    assert 0 < result["threshold"] < 1
    # F2 recall'a daha çok önem verir → eşiği F1 eşiğinden büyük olamaz
    assert result["at_f2_threshold"]["threshold"] <= result["threshold"]


def test_joblib_size_is_measured_in_memory():
    assert joblib_size_mb(pd.DataFrame({"a": range(10)})) > 0
