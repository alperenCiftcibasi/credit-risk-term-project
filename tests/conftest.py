"""Testlerin ortak verileri (fixture'lar)."""

import numpy as np
import pandas as pd
import pytest

from src.config import RAW_FEATURES
from src.data import load_clean_split


@pytest.fixture(scope="session")
def clean_split():
    """Gerçek veriden temiz train/test ayrımı ve temizlik kaydı (oturumda bir kez yüklenir)."""
    return load_clean_split()


@pytest.fixture
def form_row() -> pd.DataFrame:
    """Streamlit formunun göndereceği gibi tek satırlık ham girdi: 10 sütun, ham oran YOK."""
    row = pd.DataFrame(
        [
            {
                "person_age": 30,
                "person_income": 45000,
                "person_home_ownership": "RENT",
                "person_emp_length": 4.0,
                "loan_intent": "EDUCATION",
                "loan_grade": "C",
                "loan_amnt": 9000,
                "loan_int_rate": 13.5,
                "cb_person_default_on_file": "N",
                "cb_person_cred_hist_length": 6,
            }
        ]
    )
    return row[RAW_FEATURES]


@pytest.fixture
def toy_frame() -> pd.DataFrame:
    """Medyanları elle hesaplanabilen küçük bir veri (imputer testleri için)."""
    return pd.DataFrame(
        {
            "loan_grade": ["A", "A", "A", "B", "B", "C", "C"],
            "loan_int_rate": [6.0, 8.0, np.nan, 11.0, 13.0, np.nan, np.nan],  # C grubu tamamen boş
        }
    )
