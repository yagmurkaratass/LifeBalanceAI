"""UCI Obesity Levels veri setini yükleme ve özetleme araçları."""

from pathlib import Path
from typing import Tuple

import pandas as pd
from ucimlrepo import fetch_ucirepo


DATASET_ID = 544
TARGET_COLUMN = "NObeyesdad"
LOCAL_DATASET_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "ObesityDataSet_raw_and_data_sinthetic.csv"
)


def _load_local_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Lisans bilgisiyle birlikte depolanan yerel UCI CSV'sini yükler."""
    data = pd.read_csv(LOCAL_DATASET_PATH)
    if TARGET_COLUMN not in data.columns:
        raise ValueError(
            f"Yerel veri dosyasında hedef sütun bulunamadı: {TARGET_COLUMN}"
        )
    features = data.drop(columns=[TARGET_COLUMN])
    targets = data[[TARGET_COLUMN]]
    if features.shape != (2111, 16) or targets.shape != (2111, 1):
        raise ValueError(
            "Yerel UCI veri dosyası beklenen 2111 satır ve 16 giriş "
            "özelliği yapısıyla eşleşmiyor."
        )
    return features, targets


def load_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Yerel kopyayı, yoksa UCI 544 kaynağını yükler."""
    if LOCAL_DATASET_PATH.is_file():
        return _load_local_dataset()
    dataset = fetch_ucirepo(id=DATASET_ID)
    return dataset.data.features, dataset.data.targets


def print_dataset_summary(
    features: pd.DataFrame, targets: pd.DataFrame
) -> None:
    """Veri setinin temel yapısal bilgilerini terminale yazdırır."""
    data = pd.concat([features, targets], axis=1)

    print(f"Satır sayısı: {data.shape[0]}")
    print(f"Sütun sayısı: {data.shape[1]}")

    print("\nSütun isimleri:")
    for column in data.columns:
        print(f"- {column}")

    print("\nVeri tipleri:")
    print(data.dtypes.to_string())

    print("\nEksik değer sayıları:")
    print(data.isna().sum().to_string())

    print("\nHedef sınıfların dağılımı:")
    for target_column in targets.columns:
        print(f"\n{target_column}:")
        print(targets[target_column].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    dataset_features, dataset_targets = load_dataset()
    print_dataset_summary(dataset_features, dataset_targets)
