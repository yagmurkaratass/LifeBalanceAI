"""Nihai LifeBalance AI Pipeline'ı ile doğrulanmış tahmin üretir."""

from collections.abc import Mapping
from copy import deepcopy
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

try:
    from .data_loader import load_dataset
except ImportError:
    from data_loader import load_dataset


ARTIFACT_PATH = (
    Path(__file__).resolve().parent
    / "artifacts"
    / "random_forest_bmi_pipeline.joblib"
)
LEGACY_ARTIFACT_PATH = (
    Path(__file__).resolve().parent / "artifacts" / "random_forest_pipeline.joblib"
)
PREVIOUS_LOGISTIC_ARTIFACT_PATH = (
    Path(__file__).resolve().parent / "artifacts" / "logistic_regression_pipeline.joblib"
)
_loaded_pipeline: Pipeline | None = None


def load_saved_pipeline(artifact_path: Path = ARTIFACT_PATH) -> Pipeline:
    """Güvenilir yerel artifact içindeki Pipeline'ı yükler."""
    global _loaded_pipeline

    if artifact_path == ARTIFACT_PATH and _loaded_pipeline is not None:
        return _loaded_pipeline
    if not artifact_path.is_file():
        raise FileNotFoundError(
            f"Model artifact'ı bulunamadı: {artifact_path}. "
            "Önce 'python model/final_model.py' komutunu çalıştırın."
        )

    pipeline = joblib.load(artifact_path)
    if not isinstance(pipeline, Pipeline):
        raise TypeError("Artifact geçerli bir scikit-learn Pipeline nesnesi değil.")
    if not hasattr(pipeline, "model_metadata_"):
        raise ValueError("Artifact giriş şeması metadata'sını içermiyor.")

    if artifact_path == ARTIFACT_PATH:
        _loaded_pipeline = pipeline
    return pipeline


def get_model_metadata() -> dict[str, Any]:
    """Streamlit formunu oluşturmak için modelin giriş şemasını döndürür."""
    pipeline = load_saved_pipeline()
    return deepcopy(pipeline.model_metadata_)


def _nearest_distance(values: np.ndarray, reference: dict[str, Any]) -> float:
    """Standartlaştırılmış tek profil ile eğitim referansı arasındaki en kısa uzaklık."""
    mean = np.asarray(reference["mean"], dtype=float)
    scale = np.asarray(reference["scale"], dtype=float)
    training_scaled = np.asarray(reference["training_scaled"], dtype=float)
    scaled = (values.astype(float) - mean) / scale
    return float(np.linalg.norm(training_scaled - scaled, axis=1).min())


def _prepare_input(
    input_data: Mapping[str, Any] | pd.DataFrame,
    metadata: dict[str, Any],
) -> pd.DataFrame:
    """Tek kişilik girdiyi eğitim şemasına göre doğrular ve sıralar."""
    if isinstance(input_data, Mapping):
        frame = pd.DataFrame([dict(input_data)])
    elif isinstance(input_data, pd.DataFrame):
        if len(input_data) != 1:
            raise ValueError("Girdi DataFrame'i tam olarak bir satır içermelidir.")
        frame = input_data.copy().reset_index(drop=True)
    else:
        raise TypeError("input_data bir sözlük veya pandas DataFrame olmalıdır.")

    expected_features = metadata["feature_names"]
    missing_features = [name for name in expected_features if name not in frame.columns]
    extra_features = [name for name in frame.columns if name not in expected_features]
    if missing_features:
        raise ValueError(f"Eksik zorunlu alanlar: {', '.join(missing_features)}")
    if extra_features:
        raise ValueError(f"Beklenmeyen alanlar: {', '.join(map(str, extra_features))}")

    frame = frame.loc[:, expected_features]
    for column in metadata["numeric_features"]:
        if isinstance(frame.at[0, column], (bool, np.bool_)):
            raise ValueError(f"'{column}' alanı sayısal olmalıdır; bool değer kabul edilmez.")
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.isna().any() or not np.isfinite(converted.to_numpy()).all():
            raise ValueError(f"'{column}' alanı geçerli ve boş olmayan sayısal değer olmalıdır.")
        frame[column] = converted.astype(float)
        bounds = metadata.get("numeric_bounds", {}).get(column)
        if bounds is not None:
            value = float(frame.at[0, column])
            minimum = float(bounds["min"])
            maximum = float(bounds["max"])
            if value < minimum or value > maximum:
                raise ValueError(
                    f"'{column}' alanı temiz eğitim aralığında olmalıdır: "
                    f"{minimum:g} ile {maximum:g} (dahil). Alınan değer: {value:g}."
                )

    for column in metadata["categorical_features"]:
        if frame[column].isna().any() or frame[column].astype(str).str.strip().eq("").any():
            raise ValueError(f"'{column}' alanı boş bırakılamaz.")
        frame[column] = frame[column].astype(str)
        allowed_options = metadata["categorical_options"][column]
        invalid_options = sorted(set(frame[column]) - set(allowed_options))
        if invalid_options:
            raise ValueError(
                f"'{column}' için geçersiz değer: {invalid_options[0]!r}. "
                f"İzin verilen seçenekler: {', '.join(allowed_options)}"
            )

    return frame


def predict_obesity(input_data: Mapping[str, Any] | pd.DataFrame) -> str:
    """Sözlük veya tek satırlık DataFrame için obezite sınıfı tahmini döndürür."""
    pipeline = load_saved_pipeline()
    prepared_input = _prepare_input(input_data, pipeline.model_metadata_)
    return str(pipeline.predict(prepared_input)[0])


def assess_profile_support(
    input_data: Mapping[str, Any] | pd.DataFrame,
) -> dict[str, Any]:
    """Profilin eğitim dağılımı desteğini bilgi amaçlı değerlendirir.

    Bu sonuç model tahminini değiştirmez ve klinik risk/olasılık değildir.
    """
    pipeline = load_saved_pipeline()
    prepared = _prepare_input(input_data, pipeline.model_metadata_)
    if not hasattr(pipeline, "support_reference_"):
        raise ValueError("Artifact dağılım desteği referansını içermiyor.")
    internal = pipeline.named_steps["bmi_feature"].transform(prepared)
    reference = pipeline.support_reference_

    distances: dict[str, float] = {}
    far = False
    unusual = False
    for name in ["full_numeric", "height_weight"]:
        support = reference[name]
        values = internal.loc[0, support["features"]].to_numpy(dtype=float)
        distance = _nearest_distance(values, support)
        distances[name] = distance
        far = far or distance > float(support["q99"])
        unusual = unusual or distance > float(support["q95"])

    bmi = float(internal.at[0, "BMI"])
    within_bmi_range = float(reference["bmi_min"]) <= bmi <= float(reference["bmi_max"])
    far = far or not within_bmi_range

    categorical_features = reference["categorical_features"]
    category_key = tuple(str(prepared.at[0, name]) for name in categorical_features)
    categorical_count = int(reference["categorical_counts"].get(category_key, 0))
    if far:
        status = "far"
    elif unusual:
        status = "unusual"
    else:
        status = "supported"
    return {
        "status": status,
        "bmi": bmi,
        "within_training_bmi_range": within_bmi_range,
        "full_numeric_distance": distances["full_numeric"],
        "height_weight_distance": distances["height_weight"],
        "exact_categorical_profile_training_count": categorical_count,
        "changes_prediction": False,
        "interpretation": (
            "Informational training-distribution support diagnostic; "
            "not classification accuracy, probability, clinical certainty, or health risk."
        ),
    }


def _run_prediction_test() -> None:
    """Gerçek test kaydı ve hatalı girdilerle tahmin sistemini doğrular."""
    X, targets = load_dataset()
    y = targets.squeeze(axis="columns")
    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    sample = X_test.iloc[[0]]
    dataframe_prediction = predict_obesity(sample)
    dictionary_prediction = predict_obesity(sample.iloc[0].to_dict())
    if dataframe_prediction != dictionary_prediction:
        raise RuntimeError("Sözlük ve DataFrame tahminleri tutarlı değil.")

    print(f"Test örneği indeksi: {sample.index[0]}")
    print(f"Gerçek sınıf: {y_test.loc[sample.index[0]]}")
    print(f"Tahmin edilen sınıf: {dataframe_prediction}")
    print("Sözlük ve tek satırlık DataFrame tahminleri tutarlı.")

    invalid_inputs = [
        sample.drop(columns=["Age"]),
        pd.concat([sample, sample]),
        {**sample.iloc[0].to_dict(), "Gender": "Geçersiz"},
        {**sample.iloc[0].to_dict(), "Age": "sayı değil"},
        {**sample.iloc[0].to_dict(), "Beklenmeyen": 1},
    ]
    for invalid_input in invalid_inputs:
        try:
            predict_obesity(invalid_input)
        except ValueError:
            continue
        raise RuntimeError("Hatalı bir girdi beklenen doğrulama hatasını üretmedi.")
    print("Beş hatalı girdi senaryosunun doğrulama kontrolleri başarılı.")


if __name__ == "__main__":
    _run_prediction_test()
