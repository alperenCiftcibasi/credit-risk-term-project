"""Açıklanabilirlik testleri: özellik etiketleri ve tek başvuru SHAP'i (src/explain.py)."""

import joblib
import pytest
from scipy.special import expit

from src.calibration import base_pipeline, calibration_coefficients, is_calibrated
from src.config import MODELS_DIR
from src.explain import (
    explain_row,
    feature_label,
    gain_importance,
    make_explainer,
    source_feature,
    transformed_feature_names,
)
from src.models import make_model_pipeline
from src.preprocessing import make_linear_preprocessor, make_tree_preprocessor

XGB_PATH = MODELS_DIR / "xgb.joblib"


@pytest.fixture(scope="module")
def xgb_model():
    if not XGB_PATH.exists():
        pytest.skip("xgb.joblib yok; önce python -m src.train")
    return joblib.load(XGB_PATH)


@pytest.mark.parametrize("factory", [make_tree_preprocessor, make_linear_preprocessor])
def test_every_feature_gets_a_turkish_label(clean_split, factory):
    """get_feature_names_out'taki her sütunun okunaklı bir etiketi var (ham ad olarak kalmıyor)."""
    split, _ = clean_split
    names = factory().fit(split.X_train.head(2000)).get_feature_names_out()
    for name in names:
        label = feature_label(name)
        assert label and label != name, name


def test_one_hot_labels_and_sources():
    assert source_feature("person_home_ownership_RENT") == "person_home_ownership"
    assert source_feature("loan_intent_DEBTCONSOLIDATION") == "loan_intent"
    assert source_feature("loan_grade") == "loan_grade"
    assert feature_label("person_home_ownership_RENT") == "Konut durumu: Kiracı"
    assert feature_label("cb_person_default_on_file_Y") == "Geçmiş temerrüt kaydı: Var"


def test_explain_row_is_additive(xgb_model, form_row):
    """SHAP toplanabilirliği (temel model): base + Σ katkı = ham skor (log-odds); σ(ham skor) = skor.

    Kalibre olasılık ham skorun artan bir fonksiyonu: σ(A · ham skor + B).
    """
    result = explain_row(xgb_model, form_row)
    base = base_pipeline(xgb_model)
    margin = base[-1].predict(base[:-1].transform(form_row), output_margin=True)[0]
    assert result.base_value + result.contributions["shap"].sum() == pytest.approx(margin, abs=1e-4)
    assert result.margin == pytest.approx(margin, abs=1e-4)
    assert expit(result.margin) == pytest.approx(result.score, abs=1e-5)
    if is_calibrated(xgb_model):
        a, b = calibration_coefficients(xgb_model)
        assert expit(a * result.margin + b) == pytest.approx(result.probability, abs=1e-5)
    else:
        assert result.probability == pytest.approx(result.score)


def test_calibrated_and_base_models_give_same_explanation(xgb_model, form_row):
    """SHAP kalibre edilmemiş temel modeli açıklar: kalibre model verilse de katkılar aynı."""
    from_wrapper = explain_row(xgb_model, form_row).contributions
    from_base = explain_row(base_pipeline(xgb_model), form_row).contributions
    assert from_wrapper.equals(from_base)


def test_grouped_and_ungrouped_agree(xgb_model, form_row):
    explainer = make_explainer(xgb_model)
    grouped = explain_row(xgb_model, form_row, explainer)
    full = explain_row(xgb_model, form_row, explainer, group_one_hot=False)
    assert len(full.contributions) == len(transformed_feature_names(xgb_model)) == 19
    assert len(grouped.contributions) == 11  # 10 ham özellik + hesaplanan kredi/gelir oranı
    assert grouped.contributions["shap"].sum() == pytest.approx(full.contributions["shap"].sum(), abs=1e-6)
    # |SHAP|'e göre azalan sıralı ve form değerleri okunaklı
    assert grouped.contributions["shap"].abs().is_monotonic_decreasing
    values = grouped.contributions.set_index("feature")["value"]
    assert values["person_home_ownership"] == "Kiracı"
    assert values["loan_grade"] == "C"
    assert values["loan_percent_income"] == pytest.approx(9000 / 45000)


def test_explain_row_rejects_multiple_rows(xgb_model, clean_split):
    split, _ = clean_split
    with pytest.raises(ValueError):
        explain_row(xgb_model, split.X_test.head(2))


def test_make_explainer_rejects_non_tree_models():
    with pytest.raises(TypeError):
        make_explainer(make_model_pipeline("logreg"))


def test_gain_importance_sums_to_one(xgb_model):
    gain = gain_importance(xgb_model)
    assert list(gain.index) == transformed_feature_names(xgb_model)
    assert gain.sum() == pytest.approx(1.0)
    assert (gain >= 0).all()
