"""Karar 5: olasılık kalibrasyonu (Platt / sigmoid), yalnızca train verisiyle.

KURAL: yalnızca sınıf ağırlığı kullanan modeller (LogReg, RF, XGBoost) kalibre edilir.
KNN kalibre edilmez; kaydedilen model ham tuned pipeline, eşikleri Aşama 5 değerleri (0,37 / 0,22).

Kullanım (repo kökünden):
    python -m src.calibration                      # dört model (KNN: ham kalır), ≈ 1 dk
    python -m src.calibration --models logreg xgb  # yalnızca seçilenler
``python -m src.train`` da sonunda bu adımı çağırır (HPO → eşik → kalibrasyon tek komut).

NEDEN?
Sınıf ağırlıkları (LogReg/RF ``class_weight``, XGBoost ``scale_pos_weight = 3,57``) temerrütleri
eğitimde daha ağır saydığı için modelin log-odds'unu yukarı kaydırır: XGBoost'un train OOF'taki
ortalama skoru 0,29, gerçek temerrüt oranı 0,22. Sıralama (ROC-AUC) bundan etkilenmez ama skor
"olasılık" diye okunamaz. Uygulama dört modeli yan yana gösterecek; ölçekleri de tutarlı olmalı.
Kalibrasyonun amacı bu kaymayı geri almak olduğu için kural "sınıf ağırlığı varsa kalibre et"tir.

NASIL? ``CalibratedClassifierCV(method="sigmoid", cv=StratifiedKFold(5, shuffle=True, random_state=42),
ensemble=False)``:
1. ``cross_val_predict`` → her train satırı için out-of-fold (OOF) skor. Katlar ve parametreler
   Aşama 5'teki OOF'la aynı (``make_cv()``): kalibratör, eşiğin seçildiği skorların aynısını görür.
   OOF şart: modelin kendi eğitim satırlarındaki skorları aşırı güvenlidir (ezber), kalibratör
   onlara fit edilse görülmemiş veride yanlış düzeltme yapardı.
2. Bu skorlara 2 parametreli lojistik eğri fit edilir (Platt ölçekleme):
       p_kal = σ(A · logit(p) + B)          σ(z) = 1 / (1 + e^(−z)),  logit = σ'nın tersi
   Sınıf ağırlığı log-odds'u kabaca sabit bir miktar kaydırdığı için (≈ log 3,57) bu, sorunun
   biçimine uyan düzeltmedir: B kaymayı geri alır, A güven düzeyini (eğimi) ayarlar.
   Alternatif isotonic (basamaklı, parametresiz) daha esnek ama eşit skorlar (ties) üretir ve
   2 parametreye göre daha çok veriyle aşırı uyum riski taşır; OOF'ta Brier farkı yok denecek kadar azdı.
3. Temel model train'in tamamına yeniden fit edilir: Aşama 5 modelinin AYNISI (aynı parametre,
   aynı veri, random_state=42; aşağıda tahminler karşılaştırılarak kontrol edilir).
   Kaydedilen nesne = tek temel model + (A, B) → dosya boyutu artmaz; SHAP aynı modeli açıklar.
   (``ensemble=True`` 5 kat modelini saklar ve olasılıklarının ortalamasını alırdı: 5 kat büyük dosya.)

EŞİK YENİDEN ARANMAZ. A > 0 iken σ ve logit artan fonksiyonlar olduğundan
    p ≥ t  ⟺  σ(A·logit(p) + B) ≥ σ(A·logit(t) + B)
Yani Aşama 5'te OOF'tan seçilen eşik aynı fonksiyondan geçirilir ve kararlar birebir aynı kalır.
Aynı nedenle ROC-AUC ve PR-AUC (yalnızca sıralamaya bakar) değişmez. İkisi de burada ve
``tests/test_calibration.py``'de doğrulanır.

sklearn 1.10 ayrıntısı: sigmoid kalibratörün girdisi HER MODELDE logit ölçeğindedir. sklearn
önce ``predict_proba``'yı dener ve olasılığı logit'e çevirir (LogReg dahil; LogReg'de
logit(predict_proba) zaten ``decision_function``'ın kendisi), ``predict_proba`` yoksa
``decision_function``'ı kullanır. Bu yüzden eşik dönüşümü her modelde logit üzerinden yapılır.

NEDEN KNN KALİBRE EDİLMİYOR? (karar train OOF'a dayanır, testten önce verildi)
- KNN'de sınıf ağırlığı yok; geri alınacak bir kayma yok: ham OOF ortalaması 0,197, gerçek oran 0,219.
- Sigmoid OOF Brier'i kötüleştirdi (0,0814 → 0,0852). Platt log-loss'u küçültür; KNN skorlarının
  %18'i tam 0 ya da 1 (31 komşunun hepsi aynı sınıf), logit'leri ±36'ya kırpılır ve "kendinden emin"
  birkaç hata log-loss'a hâkim olur. Fit eğimi düşürür (A = 0,805), orta bölge yukarı kayar.
- Isotonic OOF'ta daha iyiydi ama eşit skorlar (ties) üretir: "dönüştürülmüş eşikte kararlar
  birebir aynı" garantisi bozulur.

Sızıntı: yalnızca train kullanılır; test bu dosyada açılmaz.
"""

from __future__ import annotations

import argparse
import time

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

from src.config import MODELS_DIR
from src.data import load_clean_split
from src.models import MODEL_LABELS, TUNED_MODELS, make_cv
from src.train import (
    MAX_MODEL_MB,
    OOF_PATH,
    THRESHOLD_PATH,
    fmt_dec,
    read_json,
    threshold_curve,
    uncalibrated_entry,
    use_utf8_stdout,
    write_json,
)

CALIBRATION_METHOD = "sigmoid"
# Kural: yalnızca sınıf ağırlığı kullanan modeller (tests/test_calibration.py kuralı modellerden doğrular).
CALIBRATED_MODELS = ("logreg", "rf", "xgb")
UNCALIBRATED_REASON = (
    "Kalibre edilmedi (Karar 5): sınıf ağırlığı yok, geri alınacak kayma yok; sigmoid train OOF Brier'i "
    "kötüleştirdi, isotonic 'kararlar aynı' garantisini bozar. Karar train OOF'a dayanır."
)
EPS = np.finfo(float).eps  # 0 ve 1 olasılıkların kırpılacağı pay (sklearn'ünkiyle aynı)
METHOD_DESCRIPTION = (
    "Platt (sigmoid): CalibratedClassifierCV(method='sigmoid', "
    "cv=StratifiedKFold(5, shuffle=True, random_state=42), ensemble=False); yalnızca train"
)


# ---------------------------------------------------------------------------
# Kalibre model ve içindeki temel model
# ---------------------------------------------------------------------------
def make_calibrated_model(pipeline) -> CalibratedClassifierCV:
    """Aşama 5 pipeline'ını Platt kalibrasyonuyla saran (henüz fit edilmemiş) model.

    ``cv=make_cv()`` = ``StratifiedKFold(5, shuffle=True, random_state=42)``: Aşama 5 OOF'uyla
    aynı katlar. ``n_jobs=-1``: 5 kat paralel eğitilir (model içi ``n_jobs=1``, çekirdekler çakışmaz).
    """
    return CalibratedClassifierCV(estimator=pipeline, method=CALIBRATION_METHOD, cv=make_cv(),
                                  ensemble=False, n_jobs=-1)


def is_calibrated(model) -> bool:
    return isinstance(model, CalibratedClassifierCV)


def uses_class_weights(pipeline) -> bool:
    """Model sınıf ağırlığı kullanıyor mu? (``class_weight`` ya da 1'den farklı ``scale_pos_weight``)"""
    params = base_pipeline(pipeline)[-1].get_params()
    return params.get("class_weight") is not None or params.get("scale_pos_weight") not in (None, 1, 1.0)


def base_pipeline(model):
    """Kalibre modelin içindeki temel pipeline (ön işleme + model); kalibre değilse kendisi.

    ``ensemble=False`` olduğu için tam bir tane vardır: train'in tamamına fit edilmiş Aşama 5
    modeli. SHAP, gain ve permutation önemi bu modeli açıklar.
    """
    return model.calibrated_classifiers_[0].estimator if is_calibrated(model) else model


def calibration_coefficients(model) -> tuple[float, float]:
    """(A, B): ``p_kal = σ(A·logit(p) + B)``.

    sklearn kendi içinde ``σ(−(a·z + b))`` yazar; aynı eğri, işaretler ters: A = −a, B = −b.
    """
    calibrator = model.calibrated_classifiers_[0].calibrators[0]
    return float(-calibrator.a_), float(-calibrator.b_)


def to_logit(p) -> np.ndarray:
    """sklearn'ün yaptığı gibi: olasılık [eps, 1 − eps] aralığına kırpılır (0 ve 1 → ±∞ olmasın), sonra logit."""
    p = np.asarray(p, dtype=float)
    return logit(np.clip(p, EPS, 1 - EPS))


def calibrate_scores(model, p) -> np.ndarray:
    """Ham skor(lar)ı kalibre ölçeğe taşır: ``σ(A·logit(p) + B)``. Eşik dönüşümü de bu fonksiyondur."""
    a, b = calibration_coefficients(model)
    return expit(a * to_logit(p) + b)


def convert_threshold(model, threshold: float) -> float:
    """Aşama 5 eşiği (ham skor ölçeği) → kalibre ölçek. Monoton artan: kararlar değişmez."""
    return float(calibrate_scores(model, threshold))


# ---------------------------------------------------------------------------
# Tek model: kalibre et, kontrol et, eşik kaydını yeni ölçeğe taşı
# ---------------------------------------------------------------------------
def calibrate_model(name: str, X, y, oof_raw: pd.Series, y_oof: pd.Series, stage5: dict) -> tuple[CalibratedClassifierCV, dict]:
    """Bir modeli kalibre eder; kontroller başarısızsa hata verir (sessizce yanlış kayıt olmasın)."""
    previous = base_pipeline(joblib.load(MODELS_DIR / f"{name}.joblib"))  # Aşama 5 modeli
    start = time.perf_counter()
    # clone: parametreleri aynı, EĞİTİLMEMİŞ kopya. CalibratedClassifierCV verilen nesneyi ``estimator``
    # parametresi olarak saklar; eğitilmiş modeli verseydik dosyada iki tam model olurdu (2 kat boyut).
    calibrated = make_calibrated_model(clone(previous)).fit(X, y)
    seconds = time.perf_counter() - start
    base = base_pipeline(calibrated)

    # Kontrol 1: içteki temel model Aşama 5 modelinin aynısı mı? (train'de tahminler bit bit eşit)
    p_previous = previous.predict_proba(X)[:, 1]
    p_base = base.predict_proba(X)[:, 1]
    if not np.array_equal(p_previous, p_base):
        raise RuntimeError(f"{name}: kalibrasyon içindeki temel model Aşama 5 modelinden farklı tahmin veriyor")

    a, b = calibration_coefficients(calibrated)
    if a <= 0:
        raise RuntimeError(f"{name}: eğim A = {a:.4f} ≤ 0; dönüşüm artan değil, kararlar korunmaz")

    # Kontrol 2: eşik dönüşümü kararları değiştirmiyor (OOF'ta ve modelin gerçek predict_proba yolunda)
    oof_raw = oof_raw.to_numpy()
    oof_cal = calibrate_scores(calibrated, oof_raw)
    p_cal = calibrated.predict_proba(X)[:, 1]
    converted = {}
    for key in ("at_f1_threshold", "at_f2_threshold"):
        t = stage5[key]["threshold"]
        t_cal = convert_threshold(calibrated, t)
        if not np.array_equal(oof_raw >= t, oof_cal >= t_cal):
            raise RuntimeError(f"{name}: {key} dönüşümünden sonra OOF kararları değişti")
        if not np.array_equal(p_base >= t, p_cal >= t_cal):
            raise RuntimeError(f"{name}: {key} dönüşümünden sonra train kararları (predict_proba) değişti")
        converted[key] = {**stage5[key], "threshold": t_cal}  # aynı kararlar → aynı P / R / F1 / F2

    # Kontrol 3: sıralama metrikleri değişmiyor (en fazla yuvarlama farkı)
    auc_raw, auc_cal = roc_auc_score(y_oof, oof_raw), roc_auc_score(y_oof, oof_cal)
    ap_raw, ap_cal = average_precision_score(y_oof, oof_raw), average_precision_score(y_oof, oof_cal)
    if abs(auc_raw - auc_cal) > 1e-9 or abs(ap_raw - ap_cal) > 1e-9:
        raise RuntimeError(f"{name}: kalibrasyon OOF ROC-AUC/PR-AUC'yi değiştirdi ({auc_raw} → {auc_cal})")

    half = threshold_curve(y_oof, oof_cal, grid=np.array([0.5])).iloc[0]
    entry = {
        "threshold": converted["at_f1_threshold"]["threshold"],
        "scale": "calibrated",
        "criterion": stage5.get("criterion", "f1"),
        "at_f1_threshold": converted["at_f1_threshold"],
        "at_f2_threshold": converted["at_f2_threshold"],
        "at_0_5": {k: round(float(half[k]), 4) for k in ("threshold", "precision", "recall", "f1", "f2")},
        "oof_roc_auc": round(float(auc_cal), 4),
        "oof_pr_auc": round(float(ap_cal), 4),
        "calibration": {
            "applied": True,
            "method": METHOD_DESCRIPTION,
            "input": "logit(predict_proba)",
            "slope_a": a,
            "intercept_b": b,
            "formula": "p_kal = 1 / (1 + exp(-(a * logit(p) + b)))",
            "oof_brier_before": float(brier_score_loss(y_oof, oof_raw)),
            "oof_brier_after": float(brier_score_loss(y_oof, oof_cal)),
            "oof_log_loss_before": float(log_loss(y_oof, np.clip(oof_raw, EPS, 1 - EPS))),
            "oof_log_loss_after": float(log_loss(y_oof, oof_cal)),
            "oof_mean_before": float(oof_raw.mean()),
            "oof_mean_after": float(oof_cal.mean()),
            "positive_rate_train": float(np.mean(y_oof)),
            "oof_roc_auc_abs_diff": float(abs(auc_raw - auc_cal)),
            "decisions_identical": True,
            "max_abs_formula_error_train": float(np.max(np.abs(p_cal - calibrate_scores(calibrated, p_base)))),
            "fit_seconds": round(seconds, 1),
        },
        "uncalibrated": stage5,
    }
    return calibrated, entry


def keep_uncalibrated(name: str, oof_raw: pd.Series, y_oof: pd.Series, stage5: dict) -> dict:
    """Kural dışı model (KNN): kaydedilen model ham tuned pipeline, eşikler Aşama 5 değerleri.

    Daha önce kalibre edildiyse içindeki temel model (Aşama 5 modelinin aynısı) geri yazılır;
    böylece komut her durumda aynı sonucu verir.
    """
    path = MODELS_DIR / f"{name}.joblib"
    model = joblib.load(path)
    if is_calibrated(model):
        joblib.dump(base_pipeline(model), path, compress=3)
    p = oof_raw.to_numpy()
    return {
        **stage5,
        "scale": "uncalibrated",
        "calibration": {
            "applied": False,
            "reason": UNCALIBRATED_REASON,
            "oof_brier": float(brier_score_loss(y_oof, p)),
            "oof_mean": float(p.mean()),
            "positive_rate_train": float(np.mean(y_oof)),
        },
    }


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def main(models: tuple[str, ...] = TUNED_MODELS) -> None:
    use_utf8_stdout()
    start = time.perf_counter()
    split, _ = load_clean_split()
    X, y = split.X_train, split.y_train  # test seti burada KULLANILMAZ
    thresholds = read_json(THRESHOLD_PATH)
    oof = pd.read_csv(OOF_PATH, index_col=0).loc[X.index]
    if not np.array_equal(oof["loan_status"].to_numpy(), y.to_numpy()):
        raise RuntimeError("OOF dosyasının hedefi train ile hizalı değil")
    print(f"Karar 5 kalibrasyonu (Platt / sigmoid): {len(X)} train satırı; kural: yalnızca sınıf ağırlığı "
          f"kullanan modeller {list(CALIBRATED_MODELS)}")

    rows = []
    for name in models:
        path = MODELS_DIR / f"{name}.joblib"
        size_before = path.stat().st_size / 1024**2
        stage5 = {k: v for k, v in uncalibrated_entry(thresholds["models"][name]).items()
                  if k not in ("scale", "calibration")}  # Aşama 5 kaydı (ham skor ölçeği)
        if name not in CALIBRATED_MODELS:
            thresholds["models"][name] = keep_uncalibrated(name, oof[name], oof["loan_status"], stage5)
            print(f"  {MODEL_LABELS[name]:<20} kalibre edilmedi (sınıf ağırlığı yok): ham tuned pipeline, eşik "
                  f"{fmt_dec(stage5['threshold'], 2)} / F2 {fmt_dec(stage5['at_f2_threshold']['threshold'], 2)}")
            continue
        model, entry = calibrate_model(name, X, y, oof[name], oof["loan_status"], stage5)
        joblib.dump(model, path, compress=3)
        size_after = path.stat().st_size / 1024**2
        if size_after > MAX_MODEL_MB:
            raise RuntimeError(f"{path.name} {size_after:.1f} MB > {MAX_MODEL_MB} MB")
        thresholds["models"][name] = entry
        c = entry["calibration"]
        rows.append({
            "Model": MODEL_LABELS[name],
            "A (eğim)": fmt_dec(c["slope_a"], 3),
            "B (sabit)": fmt_dec(c["intercept_b"], 3),
            "F1 eşiği ham → kalibre": f"{fmt_dec(stage5['threshold'], 2)} → {fmt_dec(entry['threshold'], 3)}",
            "F2 eşiği ham → kalibre": (f"{fmt_dec(stage5['at_f2_threshold']['threshold'], 2)} → "
                                       f"{fmt_dec(entry['at_f2_threshold']['threshold'], 3)}"),
            "OOF Brier önce → sonra": f"{fmt_dec(c['oof_brier_before'], 4)} → {fmt_dec(c['oof_brier_after'], 4)}",
            "OOF ort. skor önce → sonra": f"{fmt_dec(c['oof_mean_before'], 3)} → {fmt_dec(c['oof_mean_after'], 3)}",
            "|Δ OOF ROC-AUC|": f"{c['oof_roc_auc_abs_diff']:.1e}",
            "Dosya (MB)": f"{fmt_dec(size_before, 2)} → {fmt_dec(size_after, 2)}",
            "Süre (sn)": fmt_dec(c["fit_seconds"], 1),
        })
        print(f"  {MODEL_LABELS[name]:<20} A = {fmt_dec(c['slope_a'], 3)}, B = {fmt_dec(c['intercept_b'], 3)}; "
              f"eşik {fmt_dec(stage5['threshold'], 2)} → {fmt_dec(entry['threshold'], 3)}; kararlar aynı, ROC-AUC aynı "
              f"({c['fit_seconds']:.0f} sn)")

    thresholds["calibration"] = (
        "Karar 5: yalnızca sınıf ağırlığı kullanan modeller (LogReg, RF, XGBoost) Platt (sigmoid) ile kalibre "
        "edildi (src/calibration.py, yalnızca train). Bu modellerin eşikleri kalibre ölçekte: Aşama 5 OOF eşikleri "
        "σ(a·logit(t) + b) ile dönüştürüldü, yeniden aranmadı; kararlar birebir aynı; Aşama 5 değerleri "
        "'uncalibrated' alanında. KNN kalibre edilmedi: ham tuned pipeline, eşikler Aşama 5 değerleri "
        "(scale = 'uncalibrated')."
    )
    thresholds["calibrated_models"] = [m for m in TUNED_MODELS if m in CALIBRATED_MODELS]
    write_json(THRESHOLD_PATH, thresholds)
    print("\nKalibrasyon özeti (train OOF; kalibratör bu skorlara fit edildi, tarafsız ölçüm testte)")
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\nYazıldı: models/<model>.joblib (kural gereği kalibre / ham), models/threshold.json "
          f"({time.perf_counter() - start:.0f} sn)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Karar 5: Platt kalibrasyonu (yalnızca train)")
    parser.add_argument("--models", nargs="+", choices=TUNED_MODELS, default=list(TUNED_MODELS))
    main(tuple(parser.parse_args().models))
