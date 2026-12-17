"""Temizlik ve train/test ayrımı testleri (src/data.py)."""

from src.config import MAX_AGE, MAX_EMP_LENGTH, MIN_WORKING_AGE, PERCENT_INCOME_COL, RAW_FEATURES


def test_cleaning_log_counts_match_eda(clean_split):
    """Kural kural silinen satırlar EDA'daki sayılarla aynı ve toplamla tutarlı."""
    _, log = clean_split
    removed = {r["rule"]: r["removed"] for r in log["rules"]}
    assert log["rows_before"] == 32_581
    assert removed == {
        "duplicate_rows": 165,
        "age_over_max": 5,
        "emp_length_over_max": 2,
        "emp_length_over_age_minus_min_working_age": 0,  # aynı 2 satırı yakalıyordu, zaten silindi
    }
    assert sum(removed.values()) == log["removed_total"] == log["rows_before"] - log["rows_after"]
    assert log["rows_after"] == 32_409


def test_clean_data_has_no_rule_violations(clean_split):
    split, _ = clean_split
    for part in (split.X_train, split.X_test):
        assert (part["person_age"] <= MAX_AGE).all()
        emp = part["person_emp_length"].dropna()  # eksik çalışma süresi silinmez, pipeline doldurur
        assert (emp <= MAX_EMP_LENGTH).all()
        assert (emp <= part.loc[emp.index, "person_age"] - MIN_WORKING_AGE).all()


def test_split_is_stratified_80_20_and_disjoint(clean_split):
    split, log = clean_split
    n = len(split.X_train) + len(split.X_test)
    assert n == log["rows_after"]
    assert abs(len(split.X_test) / n - 0.2) < 0.001
    # stratify=y: iki parçada temerrüt oranı neredeyse aynı
    assert abs(split.y_train.mean() - split.y_test.mean()) < 0.002
    # Aynı satır iki tarafta birden olamaz
    assert split.X_train.index.intersection(split.X_test.index).empty


def test_model_input_is_ten_raw_features_without_raw_ratio(clean_split):
    split, _ = clean_split
    assert list(split.X_train.columns) == RAW_FEATURES
    assert PERCENT_INCOME_COL not in split.X_train.columns
