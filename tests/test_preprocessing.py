"""Ön işleme testleri (src/preprocessing.py).

İstenen dört test: (a) medyanlar yalnızca train'den, (b) dönüşüm sonrası NaN yok,
(c) formdan gelen tek satır iki preprocessor'dan da geçiyor, (d) bilinmeyen kategori
hata vermiyor. Ek olarak: ham oran sütununun düşürülmesi, sütun isimleri ve joblib.
"""

import joblib
import numpy as np
import pandas as pd
import pytest

from src.config import PERCENT_INCOME_COL
from src.preprocessing import (
    PREPROCESSOR_FACTORIES,
    GradeMedianImputer,
    LoanPercentIncomeAdder,
    compute_loan_percent_income,
)

# Her test iki preprocessor × bayrak kapalı/açık = 4 kombinasyonda çalışır.
VARIANTS = [(kind, flag) for kind in PREPROCESSOR_FACTORIES for flag in (False, True)]
VARIANT_IDS = [f"{kind}-{'bayrakli' if flag else 'bayraksiz'}" for kind, flag in VARIANTS]


@pytest.fixture(scope="module")
def fitted(clean_split):
    """Her varyant yalnızca X_train'e fit edilir (testlerde de sızıntı kuralına uyulur)."""
    split, _ = clean_split
    return {
        (kind, flag): PREPROCESSOR_FACTORIES[kind](use_missing_indicator=flag).fit(split.X_train)
        for kind, flag in VARIANTS
    }


# ---------------------------------------------------------------------------
# (a) Medyanlar yalnızca train'den öğreniliyor mu?
# ---------------------------------------------------------------------------
def test_grade_imputer_uses_train_medians_only(toy_frame):
    imputer = GradeMedianImputer().fit(toy_frame)
    assert imputer.group_medians_ == {"A": 7.0, "B": 12.0}  # C tamamen boş → sözlükte yok
    assert imputer.global_median_ == 9.5  # train'deki dolu değerler: 6, 8, 11, 13

    # Test verisinde A notu için uç değerler var; doldurma yine train medyanı (7,0) olmalı.
    test = pd.DataFrame({"loan_grade": ["A", "A", "A"], "loan_int_rate": [50.0, 60.0, np.nan]})
    out = imputer.transform(test)
    assert out["loan_int_rate"].tolist() == [50.0, 60.0, 7.0]
    assert imputer.group_medians_ == {"A": 7.0, "B": 12.0}  # transform öğrenilmiş durumu değiştirmez


@pytest.mark.parametrize("kind, flag", VARIANTS, ids=VARIANT_IDS)
def test_pipeline_medians_come_from_train(fitted, clean_split, kind, flag):
    split, _ = clean_split
    pipe = fitted[(kind, flag)]

    grade_medians = split.X_train.groupby("loan_grade")["loan_int_rate"].median()
    assert pipe.named_steps["int_rate_imputer"].group_medians_ == pytest.approx(grade_medians.to_dict())

    emp_imputer = pipe.named_steps["columns"].named_transformers_["emp"]
    if kind == "linear":
        emp_imputer = emp_imputer.named_steps["impute"]
    assert emp_imputer.statistics_[0] == split.X_train["person_emp_length"].median()

    # Test setini dönüştürmek öğrenilmiş medyanları değiştirmez.
    before = dict(pipe.named_steps["int_rate_imputer"].group_medians_)
    pipe.transform(split.X_test)
    assert pipe.named_steps["int_rate_imputer"].group_medians_ == before


def test_grade_imputer_falls_back_to_global_median(toy_frame):
    """Görülmemiş not, eksik not ve train'de tamamen boş not grubu → genel medyan."""
    imputer = GradeMedianImputer().fit(toy_frame)
    test = pd.DataFrame({"loan_grade": ["H", np.nan, "C", "B"], "loan_int_rate": [np.nan] * 4})
    out = imputer.transform(test)
    assert out["loan_int_rate"].tolist() == [9.5, 9.5, 9.5, 12.0]


# ---------------------------------------------------------------------------
# (b) Dönüşüm sonrası NaN kalıyor mu?
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind, flag", VARIANTS, ids=VARIANT_IDS)
def test_no_nan_after_transform(fitted, clean_split, kind, flag):
    split, _ = clean_split
    # Test setinde de eksik değer var; hepsi train'den öğrenilen değerlerle dolmalı.
    assert split.X_test[["loan_int_rate", "person_emp_length"]].isna().any().all()
    out = fitted[(kind, flag)].transform(split.X_test)
    assert not out.isna().any().any()
    assert np.isfinite(out.to_numpy(dtype=float)).all()


# ---------------------------------------------------------------------------
# (c) Formdan gelecek tek satır iki preprocessor'dan da geçiyor mu?
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind, flag", VARIANTS, ids=VARIANT_IDS)
def test_single_form_row_passes(fitted, form_row, kind, flag):
    pipe = fitted[(kind, flag)]
    out = pipe.transform(form_row)
    assert out.shape == (1, len(pipe.get_feature_names_out()))
    assert not out.isna().any().any()
    if flag:
        assert out["missingindicator_person_emp_length"].iloc[0] == 0  # formda alan zorunlu → hep 0

    # Sütun sırası farklı gelse de sonuç aynı (özel adımlar fit'teki sıraya dizer).
    shuffled = form_row[form_row.columns[::-1]]
    pd.testing.assert_frame_equal(pipe.transform(shuffled), out)


# ---------------------------------------------------------------------------
# (d) Bilinmeyen kategori hata veriyor mu?
# ---------------------------------------------------------------------------
@pytest.mark.filterwarnings("ignore:Found unknown categories")
@pytest.mark.parametrize("kind, flag", VARIANTS, ids=VARIANT_IDS)
def test_unknown_categories_do_not_fail(fitted, form_row, kind, flag):
    row = form_row.assign(
        person_home_ownership="BOAT",
        loan_intent="CRYPTO",
        loan_grade="H",
        cb_person_default_on_file="X",
        loan_int_rate=np.nan,  # bilinmeyen not + eksik faiz → genel medyan
    )
    out = fitted[(kind, flag)].transform(row)
    assert not out.isna().any().any()
    home_cols = [c for c in out.columns if c.startswith("person_home_ownership_")]
    intent_cols = [c for c in out.columns if c.startswith("loan_intent_")]
    assert (out[home_cols + intent_cols] == 0).all().all()  # bilinmeyen → tüm one-hot sütunları 0
    assert out["cb_person_default_on_file_Y"].iloc[0] == 0


# ---------------------------------------------------------------------------
# Ek testler
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("kind, flag", VARIANTS, ids=VARIANT_IDS)
def test_raw_ratio_column_is_dropped_and_recomputed(fitted, form_row, kind, flag):
    """Ham loan_percent_income gelse bile kullanılmaz: sonuç, o sütun hiç yokmuş gibi."""
    pipe = fitted[(kind, flag)]
    with_raw = form_row.assign(**{PERCENT_INCOME_COL: 0.99})  # bilerek yanlış değer
    pd.testing.assert_frame_equal(pipe.transform(with_raw), pipe.transform(form_row))

    adder = LoanPercentIncomeAdder().fit(with_raw)
    out = adder.transform(with_raw)
    assert out[PERCENT_INCOME_COL].iloc[0] == pytest.approx(9000 / 45000)
    assert list(out.columns).count(PERCENT_INCOME_COL) == 1


@pytest.mark.parametrize("kind, flag", VARIANTS, ids=VARIANT_IDS)
def test_feature_names_match_output(fitted, form_row, kind, flag):
    pipe = fitted[(kind, flag)]
    names = list(pipe.get_feature_names_out())
    assert names == list(pipe.transform(form_row).columns)
    assert len(names) == len(set(names))
    assert ("missingindicator_person_emp_length" in names) == flag
    assert {"loan_grade", "loan_int_rate", PERCENT_INCOME_COL, "cb_person_default_on_file_Y"} <= set(names)
    if kind == "linear":
        assert {"log_person_income", "log_loan_amnt"} <= set(names)


@pytest.mark.parametrize("kind", PREPROCESSOR_FACTORIES)
def test_missing_indicator_is_unscaled_and_always_present(fitted, clean_split, form_row, kind):
    """Bayrak ölçeklenmez (0/1 kalır) ve eğitimde hiç eksik olmasa da sütun üretilir."""
    out = fitted[(kind, True)].transform(form_row.assign(person_emp_length=np.nan))
    assert out["missingindicator_person_emp_length"].iloc[0] == 1

    split, _ = clean_split
    no_missing = split.X_train.dropna(subset=["person_emp_length"])
    pipe = PREPROCESSOR_FACTORIES[kind](use_missing_indicator=True).fit(no_missing)
    assert "missingindicator_person_emp_length" in pipe.get_feature_names_out()


def test_custom_transformers_name_their_outputs(toy_frame, form_row):
    imputer = GradeMedianImputer().fit(toy_frame)
    assert list(imputer.get_feature_names_out()) == ["loan_grade", "loan_int_rate"]
    adder = LoanPercentIncomeAdder().fit(form_row)
    assert list(adder.get_feature_names_out()) == list(form_row.columns) + [PERCENT_INCOME_COL]


@pytest.mark.parametrize("kind", PREPROCESSOR_FACTORIES)
def test_joblib_roundtrip(fitted, form_row, tmp_path, kind):
    """Kaydedilip yeniden yüklenen pipeline aynı çıktıyı verir (Streamlit böyle yükleyecek)."""
    path = tmp_path / f"{kind}.joblib"
    joblib.dump(fitted[(kind, True)], path, compress=3)
    loaded = joblib.load(path)
    pd.testing.assert_frame_equal(loaded.transform(form_row), fitted[(kind, True)].transform(form_row))


@pytest.mark.parametrize("income", [0, -1000, np.nan])
def test_ratio_rejects_invalid_income(income):
    with pytest.raises(ValueError):
        compute_loan_percent_income(5000, income)


def test_ratio_is_not_rounded():
    assert compute_loan_percent_income(1000, 3000) == pytest.approx(1 / 3)
