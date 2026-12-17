"""Streamlit uygulaması (Aşama 7): AppTest ile uçtan uca ve app/utils.py'deki saf mantık.

AppTest uygulamayı tarayıcısız çalıştırır: giriş dosyası (app/Home.py, st.navigation) açılır,
sayfalar arasında geçilir, butonlara basılır ve çizilen öğeler (metin, tablo, uyarı) sorgulanır.
Modeller ``@st.cache_resource`` ile önbelleğe alındığı için yalnızca ilk çalıştırma yavaştır.
"""

import json
import sys
from pathlib import Path

import joblib
import pytest
from streamlit.testing.v1 import AppTest

from src.calibration import base_pipeline
from src.config import MODELS_DIR, RAW_FEATURES
from src.models import TUNED_MODELS

APP_DIR = Path(__file__).resolve().parents[1] / "app"
ENTRY = APP_DIR / "Home.py"
PAGE_FILES = sorted((APP_DIR / "app_pages").glob("*.py"))
PREDICTION_PAGE = "app_pages/kredi_risk_tahmini.py"  # switch_page: giriş dosyasına göre göreli yol
TIMEOUT = 120  # ilk çalıştırma modelleri ve SHAP açıklayıcısını yükler

sys.path.insert(0, str(APP_DIR))  # app/utils.py'yi doğrudan test etmek için
import utils  # noqa: E402

pytestmark = pytest.mark.skipif(
    not all((MODELS_DIR / f"{name}.joblib").exists() for name in TUNED_MODELS),
    reason="modeller yok; önce python -m src.train",
)


def relative_page(path: Path) -> str:
    return path.relative_to(APP_DIR).as_posix()


def open_app() -> AppTest:
    at = AppTest.from_file(str(ENTRY), default_timeout=TIMEOUT).run()
    assert not at.exception, at.exception
    return at


def open_prediction_page() -> AppTest:
    at = open_app()
    at.switch_page(PREDICTION_PAGE).run()
    assert not at.exception, at.exception
    return at


def texts(elements) -> list[str]:
    return [element.value for element in elements]


@pytest.fixture(scope="module")
def saved():
    models = {name: joblib.load(MODELS_DIR / f"{name}.joblib") for name in TUNED_MODELS}
    thresholds = json.loads((MODELS_DIR / "threshold.json").read_text(encoding="utf-8"))["models"]
    metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
    return models, thresholds, metrics


# ---------------------------------------------------------------------------
# Gezinme: giriş dosyası → her sayfa
# ---------------------------------------------------------------------------
def test_entry_opens_home_page():
    at = open_app()
    assert texts(at.title) == ["KrediRisk: Kredi Temerrüt Riski Tahmini"]
    assert any(utils.DISCLAIMER in caption for caption in texts(at.caption))


def test_every_page_is_reachable_from_entry():
    """app_pages/ altındaki her dosya giriş dosyasının menüsünde kayıtlı ve hatasız açılıyor."""
    assert [p.name for p in PAGE_FILES] == ["ana_sayfa.py", "kredi_risk_tahmini.py"]
    at = open_app()
    for page in PAGE_FILES:
        at.switch_page(relative_page(page)).run()  # kayıtlı değilse ValueError
        assert not at.exception, (page.name, at.exception)
        assert len(at.title) == 1
        assert any(utils.DISCLAIMER in caption for caption in texts(at.caption)), page.name


def test_home_metric_cards_come_from_metrics_json(saved):
    _, _, metrics = saved
    best = metrics["models"][metrics["best_model"]]
    cards = {metric.label: metric.value for metric in open_app().metric}
    assert cards == {
        "En iyi model": "XGBoost",
        "Test ROC-AUC": utils.fmt_dec(best["roc_auc"], 3),
        "Test PR-AUC": utils.fmt_dec(best["pr_auc"], 3),
        "Precision (eşikte)": utils.fmt_dec(best["at_threshold"]["precision"], 3),
        "Recall (eşikte)": utils.fmt_dec(best["at_threshold"]["recall"], 3),
    }


# ---------------------------------------------------------------------------
# Tahmin sayfası
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("key", list(utils.PROFILES))
def test_profile_button_produces_prediction(saved, key):
    models, thresholds, metrics = saved
    profile = utils.PROFILES[key]
    at = open_prediction_page()
    at.button(key=f"profile_{key}").click().run()
    assert not at.exception, at.exception

    # Form, profilin değerlerini gösteriyor; not ve faiz birlikte yazıldı (faiz notun medyanı değil,
    # başvurunun gerçek faizi olabilir).
    for col in RAW_FEATURES:
        assert at.session_state[col] == profile["values"][col], col
    assert at.number_input(key="loan_int_rate").value == profile["values"]["loan_int_rate"]

    # Ana model sonucu: kaydedilmiş modelin olasılığı ve F1 eşiğine göre kararı.
    row = utils.application_frame(profile["values"])
    p = float(models["xgb"].predict_proba(row)[0, 1])
    threshold = thresholds["xgb"]["threshold"]
    assert utils.expected_defaults_sentence(p) in " ".join(texts(at.markdown))
    decision_box = (at.error if p >= threshold else at.success)[0].value
    assert f"Karar: {utils.decision_label(p, threshold)}" in decision_box

    # Dört model yan yana, her biri kendi F1 eşiğiyle; KNN notu metrics.json'daki "calibrated"dan.
    table = at.dataframe[0].value
    assert len(table) == 4
    for (_, line), name in zip(table.iterrows(), TUNED_MODELS):
        model_p = float(models[name].predict_proba(row)[0, 1])
        assert line["Temerrüt olasılığı"] == utils.fmt_pct(model_p)
        assert line["Karar"] == utils.decision_label(model_p, thresholds[name]["threshold"])
        calibrated = metrics["models"][name]["calibrated"]
        assert (line["Not"] == utils.UNCALIBRATED_NOTE) == (not calibrated)
    assert table.loc[1, "Not"] == utils.UNCALIBRATED_NOTE  # KNN

    assert len(at.get("plotly_chart")) == 2  # gösterge + katkı grafiği


def test_grade_change_sets_interest_to_grade_median():
    """Not değişince faiz, kayıtlı pipeline'daki o notun train medyanına döner."""
    medians = base_pipeline(joblib.load(MODELS_DIR / "xgb.joblib")).named_steps["int_rate_imputer"].group_medians_
    at = open_prediction_page()
    assert at.number_input(key="loan_int_rate").value == pytest.approx(medians["C"])  # ilk açılış: C
    at.selectbox(key="loan_grade").set_value("E").run()
    assert at.number_input(key="loan_int_rate").value == pytest.approx(medians["E"])
    at.number_input(key="loan_int_rate").set_value(25.0).run()  # kullanıcı faizi elle değiştirdi
    at.selectbox(key="loan_grade").set_value("B").run()          # not değişince yine medyana döner
    assert at.number_input(key="loan_int_rate").value == pytest.approx(medians["B"])
    assert not at.exception


def test_threshold_choice_changes_every_model_threshold(saved):
    _, thresholds, _ = saved
    at = open_prediction_page()
    at.button(key="profile_hard").click().run()
    at.radio(key=utils.THRESHOLD_KEY).set_value("f2").run()
    table = at.dataframe[0].value
    expected = [utils.fmt_pct(thresholds[name]["at_f2_threshold"]["threshold"]) for name in TUNED_MODELS]
    assert table["Eşik"].tolist() == expected


@pytest.mark.parametrize("changes, message", [
    ({"person_age": 16}, "Yaş 18 ile 100 arasında"),
    ({"person_age": 20, "person_emp_length": 10}, "yaş − 14"),
    ({"person_emp_length": 61, "person_age": 90}, "0 ile 60 yıl"),
    ({"person_income": 0}, "Yıllık gelir 0'dan büyük"),
    ({"loan_amnt": 0}, "Kredi tutarı 0'dan büyük"),
])
def test_invalid_input_blocks_prediction(changes, message):
    at = open_prediction_page()
    for key, value in changes.items():
        at.number_input(key=key).set_value(value)
    at.button(key="submit").click().run()
    assert not at.exception
    assert any(message in error for error in texts(at.error))
    assert "Sonuç" not in texts(at.subheader)


def test_out_of_range_input_warns_but_still_predicts():
    at = open_prediction_page()
    at.number_input(key="person_income").set_value(1_000_000)
    at.button(key="submit").click().run()
    assert not at.exception
    assert any("Eğitim verisinin dışında, tahmin daha az güvenilir" in w for w in texts(at.warning))
    assert "Sonuç" in texts(at.subheader)


# ---------------------------------------------------------------------------
# Saf mantık (app/utils.py)
# ---------------------------------------------------------------------------
def test_profiles_are_real_test_rows(clean_split):
    """Profil değerleri, yorumda yazan test satırlarının kendisi (gerçek sonuç dahil)."""
    split, _ = clean_split
    ranges = utils.train_ranges()
    for key, profile in utils.PROFILES.items():
        row = profile["row"]
        assert row in split.X_test.index, key
        assert split.X_test.loc[row, RAW_FEATURES].to_dict() == pytest.approx(profile["values"]), key
        assert split.y_test.loc[row] == profile["actual"], key
        assert utils.validate_application(profile["values"]) == [], key
        assert utils.out_of_range(profile["values"], ranges) == [], key  # demoda aralık uyarısı çıkmaz


def test_hard_profile_matches_missed_default_pattern(saved):
    """Zorlanılan profil: B notu, kiracı, kredi/gelir < 0,20, gerçekte temerrüt, iki eşikte de onay."""
    models, thresholds, _ = saved
    values = utils.PROFILES["hard"]["values"]
    ratio = values["loan_amnt"] / values["person_income"]
    assert values["loan_grade"] == "B" and values["person_home_ownership"] == "RENT" and ratio < 0.20
    p = float(models["xgb"].predict_proba(utils.application_frame(values))[0, 1])
    for kind in utils.THRESHOLD_CHOICES:
        assert utils.decision_label(p, utils.model_threshold(thresholds["xgb"], kind)) == "Onay önerilir"


def test_validation_rules():
    ok = dict(utils.PROFILES["low"]["values"])
    assert utils.validate_application(ok) == []
    assert utils.validate_application({**ok, "person_age": 18, "person_emp_length": 4}) == []  # sınır: 18 − 14
    assert len(utils.validate_application({**ok, "person_age": 18, "person_emp_length": 5})) == 1
    assert len(utils.validate_application({**ok, "person_age": 101})) == 1
    assert utils.validate_application({**ok, "person_income": None}) == ["Tüm alanlar doldurulmalı."]


def test_risk_bands_and_decision():
    assert utils.risk_level(0.149)[0] == "Düşük risk"
    assert utils.risk_level(0.15)[0] == "Orta risk"
    assert utils.risk_level(0.499)[0] == "Orta risk"
    assert utils.risk_level(0.50)[0] == "Yüksek risk"
    assert utils.decision_label(0.3, 0.3) == "Riskli"  # eğitimdeki kural: p ≥ eşik
    assert utils.decision_label(0.299, 0.3) == "Onay önerilir"


@pytest.mark.parametrize("n, text", [
    (1, "1'i"), (2, "2'si"), (3, "3'ü"), (4, "4'ü"), (6, "6'sı"), (9, "9'u"), (10, "10'u"),
    (11, "11'i"), (20, "20'si"), (30, "30'u"), (40, "40'ı"), (50, "50'si"), (60, "60'ı"),
    (94, "94'ü"), (100, "100'ü"),
])
def test_turkish_number_suffix(n, text):
    assert utils.count_with_suffix(n) == text


def test_expected_defaults_sentence():
    assert utils.expected_defaults_sentence(0.113) == "100 benzer başvurudan yaklaşık 11'i temerrüde düşer."
    assert utils.expected_defaults_sentence(0.125) == "100 benzer başvurudan yaklaşık 13'ü temerrüde düşer."
    assert utils.expected_defaults_sentence(0.004) == "100 benzer başvurudan 1'den azı temerrüde düşer."
