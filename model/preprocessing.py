"""LifeBalance AI için tekrar kullanılabilir veri ön işleme araçları."""

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

try:
    from .data_loader import load_dataset
except ImportError:
    from data_loader import load_dataset


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Özellik türlerine uygun, henüz fit edilmemiş ön işlemciyi oluşturur."""
    numeric_features = X.select_dtypes(include="number").columns.tolist()
    categorical_features = X.select_dtypes(exclude="number").columns.tolist()

    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features),
        ]
    )


def _run_small_test() -> None:
    """Ön işlemciyi yalnızca eğitim bölümüne fit ederek doğrular."""
    X, targets = load_dataset()
    y = targets.squeeze(axis="columns")
    X_train, X_test, _, _ = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    preprocessor = build_preprocessor(X_train)
    assert not hasattr(preprocessor, "transformers_")
    X_train_transformed = preprocessor.fit_transform(X_train)
    X_test_transformed = preprocessor.transform(X_test)

    assert X_train_transformed.shape[0] == X_train.shape[0]
    assert X_test_transformed.shape[0] == X_test.shape[0]
    assert X_train_transformed.shape[1] == X_test_transformed.shape[1]
    fitted_row_count = preprocessor.named_transformers_["numeric"].named_steps[
        "scaler"
    ].n_samples_seen_
    assert int(fitted_row_count) == X_train.shape[0]

    numeric_features = X_train.select_dtypes(include="number").columns.tolist()
    categorical_features = X_train.select_dtypes(exclude="number").columns.tolist()

    print(f"Eğitim satırı: {X_train.shape[0]}")
    print(f"Test satırı: {X_test.shape[0]}")
    print(f"Sayısal özellik sayısı: {len(numeric_features)}")
    print(f"Kategorik özellik sayısı: {len(categorical_features)}")
    print(f"Dönüştürülmüş eğitim şekli: {X_train_transformed.shape}")
    print(f"Dönüştürülmüş test şekli: {X_test_transformed.shape}")
    print("Doğrulama başarılı: ön işlemci yalnızca eğitim verisine fit edildi.")


if __name__ == "__main__":
    _run_small_test()
