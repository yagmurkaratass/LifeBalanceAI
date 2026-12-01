"""Nihai Logistic Regression Pipeline'ını temiz verinin tamamıyla eğitir ve kaydeder."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

try:
    from .data_loader import load_dataset
    from .final_evaluation import MANUAL_PROFILE, MANUAL_WEIGHTS
    from .preprocessing import build_preprocessor
    from .robust_evaluation import clean_exact_duplicates
    from .train import RANDOM_STATE, build_models
except ImportError:
    from data_loader import load_dataset
    from final_evaluation import MANUAL_PROFILE, MANUAL_WEIGHTS
    from preprocessing import build_preprocessor
    from robust_evaluation import clean_exact_duplicates
    from train import RANDOM_STATE, build_models


ARTIFACT_PATH = (
    Path(__file__).resolve().parent
    / "artifacts"
    / "logistic_regression_pipeline.joblib"
)
RESULTS_DIR = Path(__file__).resolve().parent / "final_results"
MODEL_NAME = "Logistic Regression"
MODEL_PARAMETERS = {
    "C": 100.0,
    "class_weight": None,
    "max_iter": 2000,
    "random_state": RANDOM_STATE,
}
NESTED_CV_RESULTS = {
    "protocol": "5-fold outer / 3-fold inner StratifiedGroupKFold",
    "duplicate_aware": True,
    "accuracy_mean": 0.961671,
    "accuracy_std": 0.0054,
    "macro_f1_mean": 0.960422,
    "macro_f1_std": 0.006064,
    "evaluation_scope": "Internal validation; not external validation",
}
UI_NUMERIC_BOUNDS = {
    "Age": {"min": 14.0, "max": 61.0},
    "Height": {"min": 1.40, "max": 2.00},
    "Weight": {"min": 39.0, "max": 173.0},
    "FCVC": {"min": 1.0, "max": 3.0},
    "NCP": {"min": 1.0, "max": 4.0},
    "CH2O": {"min": 1.0, "max": 3.0},
    "FAF": {"min": 0.0, "max": 3.0},
    "TUE": {"min": 0.0, "max": 2.0},
}


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    """Nihai model tablosunu yeni bir UTF-8 CSV dosyasına kaydeder."""
    frame.to_csv(RESULTS_DIR / filename, index=False, encoding="utf-8-sig")


def build_numeric_bounds(
    X_clean: pd.DataFrame,
    numeric_features: list[str],
) -> dict[str, dict[str, float]]:
    """Tahmin API'sinin kapsayacağı temiz eğitim aralıklarını oluşturur."""
    return {
        column: {
            "min": float(X_clean[column].min()),
            "max": float(X_clean[column].max()),
        }
        for column in numeric_features
    }


def build_final_pipeline(
    X_clean: pd.DataFrame,
    duplicates_removed: int,
) -> Pipeline:
    """Metadata içeren, henüz fit edilmemiş nihai Pipeline'ı oluşturur."""
    numeric_features = X_clean.select_dtypes(include="number").columns.tolist()
    categorical_features = X_clean.select_dtypes(exclude="number").columns.tolist()
    classifier = build_models()[MODEL_NAME]()
    classifier.set_params(C=100.0, class_weight=None)
    pipeline = Pipeline(
        [
            ("preprocessor", build_preprocessor(X_clean)),
            ("classifier", classifier),
        ]
    )
    pipeline.model_metadata_ = {
        "artifact_version": 1,
        "model_name": MODEL_NAME,
        "model_class": "sklearn.linear_model.LogisticRegression",
        "model_status": "Nihai uygulama modeli",
        "feature_names": X_clean.columns.tolist(),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "categorical_options": {
            column: sorted(X_clean[column].dropna().astype(str).unique().tolist())
            for column in categorical_features
        },
        "numeric_bounds": build_numeric_bounds(X_clean, numeric_features),
        "training_row_count": len(X_clean),
        "original_row_count": len(X_clean) + duplicates_removed,
        "duplicates_removed": duplicates_removed,
        "duplicate_cleaning": "Exact feature+target duplicate rows removed",
        "random_state": RANDOM_STATE,
        "model_parameters": MODEL_PARAMETERS.copy(),
        "nested_cv": NESTED_CV_RESULTS.copy(),
        "scientific_limitations": [
            "Nested CV is internal validation, not external validation.",
            "The dataset contains a large synthetic-data component.",
            "Training on all clean rows has no independent holdout score.",
            "Predictions are not medical diagnoses.",
        ],
    }
    return pipeline


def build_report_tables(
    pipeline: Pipeline,
    manual_predictions: list[str],
    artifact_size: int,
    predictions_consistent: bool,
) -> None:
    """Rapor ve sunum için nihai model tablolarını ayrı dosyalara kaydeder."""
    metadata = pipeline.model_metadata_
    summary = pd.DataFrame(
        [
            {
                "Model": metadata["model_name"],
                "Artifact": ARTIFACT_PATH.name,
                "Training Rows": metadata["training_row_count"],
                "Original Rows": metadata["original_row_count"],
                "Duplicates Removed": metadata["duplicates_removed"],
                "Feature Count": len(metadata["feature_names"]),
                "C": metadata["model_parameters"]["C"],
                "Class Weight": metadata["model_parameters"]["class_weight"],
                "Nested CV Accuracy Mean": metadata["nested_cv"]["accuracy_mean"],
                "Nested CV Accuracy Std": metadata["nested_cv"]["accuracy_std"],
                "Nested CV Macro F1 Mean": metadata["nested_cv"]["macro_f1_mean"],
                "Nested CV Macro F1 Std": metadata["nested_cv"]["macro_f1_std"],
                "Artifact Bytes": artifact_size,
                "Reload Predictions Consistent": predictions_consistent,
                "Evaluation Note": metadata["nested_cv"]["evaluation_scope"],
            }
        ]
    )

    range_rows: list[dict[str, Any]] = []
    ui_comparison_rows: list[dict[str, Any]] = []
    for feature, bounds in metadata["numeric_bounds"].items():
        range_rows.append(
            {
                "Feature": feature,
                "Training Min": bounds["min"],
                "Training Max": bounds["max"],
                "Inclusive": True,
            }
        )
        ui_bounds = UI_NUMERIC_BOUNDS[feature]
        ui_comparison_rows.append(
            {
                "Feature": feature,
                "Training Min": bounds["min"],
                "Training Max": bounds["max"],
                "Current UI Min": ui_bounds["min"],
                "Current UI Max": ui_bounds["max"],
                "UI Allows Below Training": ui_bounds["min"] < bounds["min"],
                "UI Allows Above Training": ui_bounds["max"] > bounds["max"],
                "Ranges Match": ui_bounds == bounds,
            }
        )

    manual_rows: list[dict[str, Any]] = []
    for weight, prediction in zip(MANUAL_WEIGHTS, manual_predictions):
        manual_rows.append(
            {
                "Weight": weight,
                "Height": MANUAL_PROFILE["Height"],
                "BMI": weight / MANUAL_PROFILE["Height"] ** 2,
                "Within Training Weight Range": (
                    metadata["numeric_bounds"]["Weight"]["min"]
                    <= weight
                    <= metadata["numeric_bounds"]["Weight"]["max"]
                ),
                "Prediction": prediction,
            }
        )
    manual_rows.append(
        {
            "Weight": 30,
            "Height": MANUAL_PROFILE["Height"],
            "BMI": 30 / MANUAL_PROFILE["Height"] ** 2,
            "Within Training Weight Range": False,
            "Prediction": "REJECTED_OUT_OF_TRAINING_RANGE",
        }
    )

    category_rows = [
        {
            "Feature": feature,
            "Allowed Options": " | ".join(options),
        }
        for feature, options in metadata["categorical_options"].items()
    ]
    verification = pd.DataFrame(
        [
            {
                "Compared Rows": metadata["training_row_count"],
                "Predictions Identical Before And After Reload": predictions_consistent,
                "Artifact Bytes": artifact_size,
                "Artifact Path": "model/artifacts/logistic_regression_pipeline.joblib",
            }
        ]
    )

    save_csv(summary, "final_logistic_model_summary.csv")
    save_csv(pd.DataFrame(range_rows), "final_logistic_input_ranges.csv")
    save_csv(
        pd.DataFrame(ui_comparison_rows),
        "final_logistic_ui_range_comparison.csv",
    )
    save_csv(pd.DataFrame(category_rows), "final_logistic_categorical_options.csv")
    save_csv(pd.DataFrame(manual_rows), "final_logistic_manual_predictions.csv")
    save_csv(verification, "final_logistic_artifact_verification.csv")


def train_and_save_final_model() -> Path:
    """Nihai modeli bütün temiz veriyle fit eder, kaydeder ve yeniden yükleyerek doğrular."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X_original, targets = load_dataset()
    y_original = targets.squeeze(axis="columns")
    X_clean, y_clean, cleaning_audit = clean_exact_duplicates(
        X_original,
        y_original,
    )
    duplicates_removed = len(X_original) - len(X_clean)

    pipeline = build_final_pipeline(X_clean, duplicates_removed)
    pipeline.fit(X_clean, y_clean)
    pipeline.model_metadata_["target_classes"] = pipeline.named_steps[
        "classifier"
    ].classes_.tolist()
    predictions_before_save = pipeline.predict(X_clean)

    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ARTIFACT_PATH)
    loaded_pipeline = joblib.load(ARTIFACT_PATH)
    predictions_after_reload = loaded_pipeline.predict(X_clean)
    predictions_consistent = bool(
        np.array_equal(predictions_before_save, predictions_after_reload)
    )
    if not predictions_consistent:
        raise RuntimeError(
            "Artifact yeniden yüklendikten sonra tahminler tutarlı değil."
        )

    manual_frame = pd.DataFrame(
        [{**MANUAL_PROFILE, "Weight": weight} for weight in MANUAL_WEIGHTS]
    )
    manual_predictions = loaded_pipeline.predict(manual_frame).tolist()
    artifact_size = ARTIFACT_PATH.stat().st_size
    build_report_tables(
        loaded_pipeline,
        manual_predictions,
        artifact_size,
        predictions_consistent,
    )

    print("Nihai Logistic Regression Pipeline kaydedildi.")
    print(f"Orijinal kayıt: {len(X_original)}")
    print(f"Kaldırılan exact duplicate: {duplicates_removed}")
    print(f"Temiz eğitim kaydı: {len(X_clean)}")
    print(f"Özellik sayısı: {X_clean.shape[1]}")
    print(f"Parametreler: {MODEL_PARAMETERS}")
    print(f"Nested CV Accuracy: {NESTED_CV_RESULTS['accuracy_mean']:.4f}")
    print(f"Nested CV Macro F1: {NESTED_CV_RESULTS['macro_f1_mean']:.4f}")
    print(f"Artifact boyutu: {artifact_size} bayt")
    print(f"Yeniden yükleme tutarlılığı: {predictions_consistent}")
    print("Temiz verinin tamamındaki fit başarısı bağımsız test sonucu değildir.")
    print(f"Artifact: {ARTIFACT_PATH}")
    print("\nManuel profil:")
    for weight, prediction in zip(MANUAL_WEIGHTS, manual_predictions):
        print(f"- {weight} kg -> {prediction}")
    print("- 30 kg -> eğitim aralığı dışında; tahmin API'si tarafından reddedilecek")
    print("\nTemizleme özeti:")
    print(cleaning_audit.to_string(index=False))
    return ARTIFACT_PATH


if __name__ == "__main__":
    train_and_save_final_model()
