"""Veri yükleme, kural tabanlı temizlik ve train/test ayrımı.

Kullanım (repo kökünden):
    python -m src.data     # temizler, reports/cleaning_log.json'u yazar, split özetini basar

Neden temizlik split'ten ÖNCE ve neden bu sızıntı değil?
- Buradaki kurallar veriden hiçbir şey "öğrenmez" (ortalama, medyan vb. yok). Eşikler
  alan bilgisinden gelir: 144 yaşında başvuru ya da 123 yıllık çalışma süresi imkânsızdır.
  Bu yüzden kuralı tüm veriye uygulamak test seti hakkında bilgi sızdırmaz.
- Tekrarlı satırlar split'ten önce silinmelidir: aynı kayıt hem train'e hem test'e düşerse
  model test'te "ezberlediği" bir satırı görür ve başarı olduğundan yüksek ölçülür.
- Öğrenilen her şey (medyanlar, ölçekleme, kodlama) ise ``src/preprocessing.py``'deki
  Pipeline içinde ve YALNIZCA train'e fit edilerek yapılır.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, NamedTuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    CLEANING_LOG_PATH,
    MAX_AGE,
    MAX_EMP_LENGTH,
    MIN_WORKING_AGE,
    RANDOM_STATE,
    RAW_DATA_PATH,
    RAW_FEATURES,
    TARGET,
    TEST_SIZE,
)


class DataSplit(NamedTuple):
    """Train/test ayrımının dört parçası. ``X_*`` her zaman uygulamanın göndereceği 10 ham sütundur."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series


# ---------------------------------------------------------------------------
# Temizlik kuralları
# ---------------------------------------------------------------------------
# Her kural, "silinecek" satırlar için True dönen bir maske üretir.
# Not: Eksik (NaN) değerle yapılan karşılaştırma False döner; yani çalışma süresi
# eksik olan satırlar bu kurallarla silinmez (onlar Pipeline'da doldurulur).
def _is_duplicate(df: pd.DataFrame) -> pd.Series:
    return df.duplicated(keep="first")  # ilk kopya tutulur, sonrakiler silinir


def _age_too_high(df: pd.DataFrame) -> pd.Series:
    return df["person_age"] > MAX_AGE


def _emp_length_too_high(df: pd.DataFrame) -> pd.Series:
    return df["person_emp_length"] > MAX_EMP_LENGTH


def _emp_length_exceeds_age(df: pd.DataFrame) -> pd.Series:
    return df["person_emp_length"] > df["person_age"] - MIN_WORKING_AGE


CLEANING_RULES: list[tuple[str, str, Callable[[pd.DataFrame], pd.Series]]] = [
    ("duplicate_rows", "Tekrarlı satır (12 sütunun hepsi birebir aynı; ilk kopya tutulur)", _is_duplicate),
    ("age_over_max", f"Yaş > {MAX_AGE}", _age_too_high),
    ("emp_length_over_max", f"Çalışma süresi > {MAX_EMP_LENGTH} yıl", _emp_length_too_high),
    (
        "emp_length_over_age_minus_min_working_age",
        f"Çalışma süresi > yaş − {MIN_WORKING_AGE} ({MIN_WORKING_AGE} yaşından önce çalışmaya başlamış)",
        _emp_length_exceeds_age,
    ),
]


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Ham CSV'yi olduğu gibi okur."""
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Kuralları SIRAYLA uygular; temiz veriyi ve kural kural silme kaydını döndürür.

    Her kural için iki sayı tutulur:
    - ``matched_in_raw``: kural ham veriye tek başına uygulansaydı kaç satır yakalardı,
    - ``removed``: önceki kurallardan sonra kalan veriden gerçekten kaç satır sildi.
    ``removed`` değerlerinin toplamı toplam silinen satır sayısına eşittir (rapordaki tablo bu).
    Satır indeksleri korunur; böylece her satır ham dosyadaki yerine kadar izlenebilir.
    """
    log: dict = {
        "source_file": RAW_DATA_PATH.name,
        "rows_before": int(len(df)),
        "default_rate_before": round(float(df[TARGET].mean()), 4),
        "rules": [],
    }
    current = df
    for key, description, rule in CLEANING_RULES:
        mask = rule(current)
        log["rules"].append(
            {
                "rule": key,
                "description": description,
                "matched_in_raw": int(rule(df).sum()),
                "removed": int(mask.sum()),
                "removed_defaults": int(current.loc[mask, TARGET].sum()),
                "rows_after": int(len(current) - mask.sum()),
            }
        )
        current = current.loc[~mask]

    log["rows_after"] = int(len(current))
    log["removed_total"] = log["rows_before"] - log["rows_after"]
    log["removed_share"] = round(log["removed_total"] / log["rows_before"], 4)
    log["default_rate_after"] = round(float(current[TARGET].mean()), 4)
    return current, log


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Özellikleri (10 ham sütun) ve hedefi ayırır.

    Ham ``loan_percent_income`` burada X'e alınmaz (EDA Karar 1). Pipeline'ın ilk adımı
    oranı ``loan_amnt / person_income`` olarak kendisi hesaplar; ham sütun yanlışlıkla
    gelse bile o adım onu düşürür.
    """
    return df[RAW_FEATURES].copy(), df[TARGET].copy()


def split_train_test(df: pd.DataFrame) -> DataSplit:
    """Stratified %80/%20 ayrım.

    ``stratify=y``: train ve test'te temerrüt oranı aynı kalır (dengesiz veride rastgele
    bir ayrım, test'teki temerrüt oranını şans eseri kaydırabilir).
    """
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    return DataSplit(X_train, X_test, y_train, y_test)


def split_summary(split: DataSplit) -> dict:
    """Split boyutları ve sınıf oranları (log'a ve rapora girer)."""
    return {
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "stratify": TARGET,
        "train_rows": int(len(split.X_train)),
        "test_rows": int(len(split.X_test)),
        "train_default_rate": round(float(split.y_train.mean()), 4),
        "test_default_rate": round(float(split.y_test.mean()), 4),
    }


def load_clean_split(path: Path = RAW_DATA_PATH) -> tuple[DataSplit, dict]:
    """Eğitim betiklerinin tek giriş noktası: yükle → temizle → ayır. Log'u da döndürür."""
    clean, log = clean_data(load_raw_data(path))
    split = split_train_test(clean)
    log["split"] = split_summary(split)
    return split, log


def save_cleaning_log(log: dict, path: Path = CLEANING_LOG_PATH) -> Path:
    """Temizlik ve split kaydını JSON olarak yazar (Türkçe karakterler korunur)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(log, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _tr_int(n: int) -> str:
    """32581 → '32.581' (Türkçe binlik ayracı)."""
    return f"{n:,}".replace(",", ".")


def _tr_pct(share: float) -> str:
    """0.2187 → '%21,87' (Türkçe ondalık virgülü)."""
    return "%" + f"{share * 100:.2f}".replace(".", ",")


def main() -> None:
    split, log = load_clean_split()
    path = save_cleaning_log(log)

    print(f"Temizlik öncesi: {_tr_int(log['rows_before'])} satır")
    for r in log["rules"]:
        print(f"  - {r['description']}: {r['removed']} silindi (ham veride {r['matched_in_raw']} eşleşme)")
    print(
        f"Temizlik sonrası: {_tr_int(log['rows_after'])} satır "
        f"(toplam {log['removed_total']} satır, {_tr_pct(log['removed_share'])})"
    )
    s = log["split"]
    print(f"Train: {_tr_int(s['train_rows'])} satır | temerrüt oranı {_tr_pct(s['train_default_rate'])}")
    print(f"Test : {_tr_int(s['test_rows'])} satır | temerrüt oranı {_tr_pct(s['test_default_rate'])}")
    print(f"Log yazıldı: {path.relative_to(path.parents[1]).as_posix()}")


if __name__ == "__main__":
    main()
