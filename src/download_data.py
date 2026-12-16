"""Ham veriyi Kaggle'dan indirir, ``data/raw/`` altına kopyalar ve doğrular.

Kullanım (repo kökünden):
    python -m src.download_data            # dosya zaten varsa sadece doğrular
    python -m src.download_data --force    # yeniden indirir

Nasıl çalışır?
1. ``kagglehub.dataset_download`` veri setini kendi önbelleğine
   (kullanıcı klasöründe ``.cache/kagglehub``) indirir ve o klasörün yolunu döndürür.
2. Biz oradan yalnızca ``credit_risk_dataset.csv`` dosyasını projeye kopyalarız;
   böylece proje, önbelleğin nerede olduğundan bağımsız sabit bir yol kullanır.
3. Dosya pandas ile okunup sütunları ve boyutu kontrol edilir.

Kimlik bilgisi: kagglehub sırayla ortam değişkenlerine (``KAGGLE_API_TOKEN`` ya da
``KAGGLE_USERNAME`` + ``KAGGLE_KEY``) ve ``~/.kaggle/kaggle.json`` dosyasına bakar.
Bu veri seti herkese açık olduğu için kimlik bilgisi olmadan da indirilebilir.

Not: Bu betik veriden hiçbir şey "öğrenmez" (temizlik, imputation vb. yok);
sadece ham dosyayı olduğu gibi getirir. Temizlik ``src/data.py``'de yapılacak.
"""

import argparse
import shutil
from pathlib import Path

import kagglehub
import pandas as pd

from src.config import KAGGLE_DATASET, RAW_COLUMNS, RAW_DATA_PATH, RAW_FILE_NAME, TARGET


def download_raw_data(force: bool = False) -> Path:
    """Veri setini indirip ``RAW_DATA_PATH`` konumuna kopyalar ve yolu döndürür.

    Dosya zaten varsa ve ``force`` False ise ağa hiç çıkmadan mevcut dosyayı kullanır.
    """
    if RAW_DATA_PATH.exists() and not force:
        print(f"Veri zaten mevcut, indirme atlandı: {RAW_DATA_PATH}")
        return RAW_DATA_PATH

    cache_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET, force_download=force))
    source = cache_dir / RAW_FILE_NAME
    if not source.exists():
        raise FileNotFoundError(
            f"Beklenen dosya indirilen klasörde yok: {source}. "
            f"Klasördekiler: {[p.name for p in cache_dir.iterdir()]}"
        )

    RAW_DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, RAW_DATA_PATH)
    print(f"Veri kopyalandı: {source} -> {RAW_DATA_PATH}")
    return RAW_DATA_PATH


def validate_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """CSV'yi okur, beklenen sütunların tam olarak bulunduğunu kontrol eder ve özet yazdırır."""
    df = pd.read_csv(path)

    missing = set(RAW_COLUMNS) - set(df.columns)
    unexpected = set(df.columns) - set(RAW_COLUMNS)
    if missing or unexpected:
        raise ValueError(
            f"Sütunlar beklenenle uyuşmuyor. Eksik: {sorted(missing)}, "
            f"beklenmeyen: {sorted(unexpected)}"
        )

    n_rows, n_cols = df.shape
    print(f"Satır sayısı : {n_rows:,}".replace(",", "."))
    print(f"Sütun sayısı : {n_cols} ({n_cols - 1} özellik + 1 hedef: '{TARGET}')")
    # Hedef dağılımı: sınıf dengesizliğini ilk bakışta görmek için (detay EDA'da).
    target_share = df[TARGET].value_counts(normalize=True).sort_index()
    for label, share in target_share.items():
        print(f"  {TARGET}={label}: %{share * 100:.1f}")
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description="Kaggle kredi riski verisini indirir ve doğrular.")
    parser.add_argument("--force", action="store_true", help="Dosya mevcut olsa bile yeniden indir.")
    args = parser.parse_args()

    path = download_raw_data(force=args.force)
    validate_raw_data(path)


if __name__ == "__main__":
    main()
