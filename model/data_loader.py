"""UCI Obesity Levels veri setini yükleme ve özetleme araçları."""

from typing import Tuple

import pandas as pd
from ucimlrepo import fetch_ucirepo


DATASET_ID = 544


def load_dataset() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Veri setinin özelliklerini ve hedef değişkenini döndürür."""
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
