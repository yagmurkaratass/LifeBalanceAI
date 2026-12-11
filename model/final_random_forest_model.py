"""Nihai 16-girdili, Pipeline içinde BKİ üreten Random Forest modelini eğitir."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .bmi_feature_experiment import LIFESTYLE_PROFILES, bmi_reference
    from .data_loader import load_dataset
    from .feature_engineering import BMIAdder, BMI_FEATURE
    from .final_evaluation import MANUAL_PROFILE, MANUAL_WEIGHTS
    from .preprocessing import build_preprocessor
    from .robust_evaluation import clean_exact_duplicates
    from .train import RANDOM_STATE, build_models
except ImportError:
    from bmi_feature_experiment import LIFESTYLE_PROFILES, bmi_reference
    from data_loader import load_dataset
    from feature_engineering import BMIAdder, BMI_FEATURE
    from final_evaluation import MANUAL_PROFILE, MANUAL_WEIGHTS
    from preprocessing import build_preprocessor
    from robust_evaluation import clean_exact_duplicates
    from train import RANDOM_STATE, build_models


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent
ARTIFACTS_DIR = MODEL_DIR / "artifacts"
RESULTS_DIR = MODEL_DIR / "final_results"
FIGURES_DIR = RESULTS_DIR / "figures"
ARTIFACT_PATH = ARTIFACTS_DIR / "random_forest_bmi_pipeline.joblib"
PREVIOUS_ARTIFACTS = [
    ARTIFACTS_DIR / "logistic_regression_pipeline.joblib",
    ARTIFACTS_DIR / "random_forest_pipeline.joblib",
]
MODEL_NAME = "Random Forest"
MODEL_PARAMETERS = {
    "class_weight": "balanced",
    "max_depth": 10,
    "max_features": "log2",
    "min_samples_leaf": 1,
    "min_samples_split": 5,
    "n_estimators": 100,
    "random_state": RANDOM_STATE,
    "n_jobs": 1,
}
NESTED_CV_RESULTS = {
    "protocol": "5-fold outer / 3-fold inner StratifiedGroupKFold",
    "duplicate_aware": True,
    "experiment": "Duplicate-aware - all 16 features + BMI",
    "accuracy_mean": 0.977957,
    "accuracy_std": 0.005957,
    "macro_f1_mean": 0.977095,
    "macro_f1_std": 0.005556,
    "evaluation_scope": "Internal nested CV; not external clinical validation",
}
NUMERIC_SUPPORT_FEATURES = [
    "Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE", BMI_FEATURE,
]
CATEGORICAL_FEATURES = [
    "Gender", "family_history_with_overweight", "FAVC", "CAEC",
    "SMOKE", "SCC", "CALC", "MTRANS",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS_DIR / filename, index=False, encoding="utf-8-sig")


def add_bmi(X: pd.DataFrame) -> pd.DataFrame:
    return BMIAdder().fit_transform(X)


def build_numeric_bounds(
    X_clean: pd.DataFrame,
    numeric_features: list[str],
) -> dict[str, dict[str, float]]:
    return {
        column: {
            "min": float(X_clean[column].min()),
            "max": float(X_clean[column].max()),
        }
        for column in numeric_features
    }


def build_support_reference(X_17: pd.DataFrame) -> tuple[dict[str, Any], pd.DataFrame]:
    """Görev 17 ile aynı sayısal en yakın-komşu destek referansını oluşturur."""
    specifications = {
        "full_numeric": NUMERIC_SUPPORT_FEATURES,
        "height_weight": ["Height", "Weight"],
    }
    reference: dict[str, Any] = {
        "bmi_min": float(X_17[BMI_FEATURE].min()),
        "bmi_max": float(X_17[BMI_FEATURE].max()),
    }
    rows: list[dict[str, Any]] = []
    for name, features in specifications.items():
        scaler = StandardScaler().fit(X_17[features])
        scaled = scaler.transform(X_17[features])
        distances = NearestNeighbors(n_neighbors=2).fit(scaled).kneighbors(scaled)[0][:, 1]
        q95 = float(np.quantile(distances, 0.95))
        q99 = float(np.quantile(distances, 0.99))
        reference[name] = {
            "features": features,
            "mean": scaler.mean_,
            "scale": scaler.scale_,
            "training_scaled": scaled,
            "q95": q95,
            "q99": q99,
        }
        rows.append(
            {
                "Support Space": name,
                "Features": " | ".join(features),
                "Training Rows": len(X_17),
                "Leave-One-Out Distance Q95": q95,
                "Leave-One-Out Distance Q99": q99,
                "Usage": "Informational distribution support warning; never changes prediction",
            }
        )
    category_counts = X_17.groupby(CATEGORICAL_FEATURES, dropna=False).size()
    reference["categorical_features"] = CATEGORICAL_FEATURES
    reference["categorical_counts"] = category_counts.to_dict()
    return reference, pd.DataFrame(rows)


def build_pipeline(X_clean: pd.DataFrame) -> Pipeline:
    X_17 = add_bmi(X_clean)
    classifier = build_models()[MODEL_NAME]()
    classifier.set_params(**MODEL_PARAMETERS)
    pipeline = Pipeline(
        [
            ("bmi_feature", BMIAdder()),
            ("preprocessor", build_preprocessor(X_17)),
            ("classifier", classifier),
        ]
    )
    numeric_features = X_clean.select_dtypes(include="number").columns.tolist()
    categorical_features = X_clean.select_dtypes(exclude="number").columns.tolist()
    pipeline.model_metadata_ = {
        "artifact_version": 2,
        "model_name": MODEL_NAME,
        "model_class": "sklearn.ensemble.RandomForestClassifier",
        "model_status": "Nihai uygulama modeli",
        "feature_names": X_clean.columns.tolist(),
        "external_feature_names": X_clean.columns.tolist(),
        "internal_feature_names": X_17.columns.tolist(),
        "derived_features": {BMI_FEATURE: "Weight / Height^2; calculated inside Pipeline"},
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "categorical_options": {
            column: sorted(X_clean[column].dropna().astype(str).unique().tolist())
            for column in categorical_features
        },
        "numeric_bounds": build_numeric_bounds(X_clean, numeric_features),
        "training_row_count": len(X_clean),
        "original_row_count": 2111,
        "duplicates_removed": 24,
        "duplicate_cleaning": "Exact feature+target duplicate rows removed",
        "random_state": RANDOM_STATE,
        "model_parameters": MODEL_PARAMETERS.copy(),
        "nested_cv": NESTED_CV_RESULTS.copy(),
        "scientific_limitations": [
            "Nested CV is internal validation, not external clinical validation.",
            "BMI is derived from Height and Weight and closely defines the target classes.",
            "The dataset contains a large synthetic-data component.",
            "Training on all clean rows has no independent holdout score.",
            "Predictions are not medical diagnoses.",
        ],
    }
    return pipeline


def build_manual_frames() -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for weight in MANUAL_WEIGHTS:
        rows.append(
            {
                "Case": f"Historical 1.70m / {weight:g}kg",
                "Lifestyle": "Uç profil geçmişi",
                **MANUAL_PROFILE,
                "Weight": float(weight),
            }
        )
    for lifestyle, profile in LIFESTYLE_PROFILES.items():
        rows.append(
            {
                "Case": "Reported 1.98m / 130kg",
                "Lifestyle": lifestyle,
                **profile,
                "Height": 1.98,
                "Weight": 130.0,
            }
        )
    return pd.DataFrame(rows)


def save_report_tables(
    pipeline: Pipeline,
    X_clean: pd.DataFrame,
    y_clean: pd.Series,
    predictions_consistent: bool,
    artifact_size: int,
    artifact_hash: str,
    support_table: pd.DataFrame,
) -> None:
    metadata = pipeline.model_metadata_
    summary = pd.DataFrame(
        [
            {
                "Model": metadata["model_name"],
                "Artifact": ARTIFACT_PATH.name,
                "Training Rows": len(X_clean),
                "Original Rows": metadata["original_row_count"],
                "Duplicates Removed": metadata["duplicates_removed"],
                "External User Inputs": len(metadata["external_feature_names"]),
                "Internal Feature Count": len(metadata["internal_feature_names"]),
                "Derived Feature": "BMI = Weight / Height^2 inside Pipeline",
                "Nested CV Accuracy Mean": metadata["nested_cv"]["accuracy_mean"],
                "Nested CV Accuracy Std": metadata["nested_cv"]["accuracy_std"],
                "Nested CV Macro F1 Mean": metadata["nested_cv"]["macro_f1_mean"],
                "Nested CV Macro F1 Std": metadata["nested_cv"]["macro_f1_std"],
                "Validation Scope": metadata["nested_cv"]["evaluation_scope"],
                "Full-data Fit Note": "No independent test score for full-data artifact",
            }
        ]
    )
    parameters = pd.DataFrame(
        [{"Parameter": name, "Value": value} for name, value in MODEL_PARAMETERS.items()]
    )
    input_contract = pd.DataFrame(
        [
            {
                "Position": index + 1,
                "External Feature": feature,
                "Type": "Numeric" if feature in metadata["numeric_features"] else "Categorical",
                "User Supplies": True,
            }
            for index, feature in enumerate(metadata["external_feature_names"])
        ]
        + [
            {
                "Position": 17,
                "External Feature": BMI_FEATURE,
                "Type": "Numeric derived inside Pipeline",
                "User Supplies": False,
            }
        ]
    )
    verification = pd.DataFrame(
        [
            {
                "Compared Rows": len(X_clean),
                "Predictions Identical Before And After Reload": predictions_consistent,
                "Artifact Bytes": artifact_size,
                "Artifact SHA-256": artifact_hash,
                "Artifact Path": "model/artifacts/random_forest_bmi_pipeline.joblib",
                "Pipeline Steps": "bmi_feature | preprocessor | classifier",
            }
        ]
    )

    manual = build_manual_frames()
    manual_predictions = pipeline.predict(manual[metadata["external_feature_names"]])
    manual[BMI_FEATURE] = manual["Weight"] / manual["Height"].pow(2)
    manual["BMI Reference"] = [bmi_reference(value)[0] for value in manual[BMI_FEATURE]]
    manual["Prediction"] = manual_predictions
    manual["Interpretation"] = "Behavior check; not independent accuracy"

    distribution = pd.DataFrame(
        {
            "Class": y_clean.value_counts().sort_index().index,
            "Training Rows": y_clean.value_counts().sort_index().values,
        }
    )
    save_csv(summary, "final_rf_bmi_model_summary.csv")
    save_csv(parameters, "final_rf_bmi_parameters.csv")
    save_csv(input_contract, "final_rf_bmi_input_contract.csv")
    save_csv(verification, "final_rf_bmi_artifact_verification.csv")
    save_csv(manual, "final_rf_bmi_manual_predictions.csv")
    save_csv(support_table, "final_rf_bmi_support_reference.csv")
    save_csv(distribution, "final_rf_bmi_training_distribution.csv")


def generate_comparison_figures() -> None:
    """Kayıtlı 16/17 özellik sonuçlarından akademik karşılaştırma grafikleri üretir."""
    comparison = pd.read_csv(RESULTS_DIR / "../bmi_experiment_results/bmi_16_vs_17_comparison.csv")
    labels = {
        "Duplicate-aware - all 16 features": "16 özellik",
        "Duplicate-aware - all 16 features + BMI": "16 + BKİ",
    }
    comparison = comparison[comparison["Experiment"].isin(labels)].copy()
    comparison["Experiment Label"] = comparison["Experiment"].map(labels)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    colors = {"16 özellik": "#A8D5BA", "16 + BKİ": "#287D68"}
    for metric, ylabel, filename, title in [
        ("Mean Accuracy", "Accuracy", "09_bmi_accuracy_comparison", "BKİ Özelliğinin Accuracy Sonuçlarına Etkisi"),
        ("Mean Macro F1", "Macro F1", "10_bmi_macro_f1_comparison", "BKİ Özelliğinin Macro F1 Sonuçlarına Etkisi"),
    ]:
        pivot = comparison.pivot(index="Model", columns="Experiment Label", values=metric)
        pivot = pivot[["16 özellik", "16 + BKİ"]]
        figure, axis = plt.subplots(figsize=(9, 5.5))
        pivot.plot(kind="bar", ax=axis, color=[colors[column] for column in pivot.columns], width=0.72)
        axis.set_title(title, fontsize=14, weight="bold")
        axis.set_xlabel("")
        axis.set_ylabel(ylabel)
        axis.set_ylim(0.90, 1.00)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(title="Deney", frameon=False)
        axis.tick_params(axis="x", rotation=0)
        for container in axis.containers:
            axis.bar_label(container, fmt="%.3f", padding=3, fontsize=9)
        figure.text(
            0.5,
            0.01,
            "Duplicate-aware nested CV iç doğrulama sonuçlarıdır; harici klinik doğrulama değildir.",
            ha="center",
            fontsize=9,
            color="#65766D",
        )
        figure.tight_layout(rect=(0, 0.04, 1, 1))
        for extension in ["png", "svg"]:
            figure.savefig(FIGURES_DIR / f"{filename}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(figure)


def train_and_save_final_model() -> Path:
    old_hashes_before = {path: sha256(path) for path in PREVIOUS_ARTIFACTS}
    X_original, targets = load_dataset()
    y_original = targets.squeeze(axis="columns")
    X_clean, y_clean, _ = clean_exact_duplicates(X_original, y_original)
    if len(X_clean) != 2087:
        raise RuntimeError(f"Beklenen temiz kayıt sayısı 2087, alınan: {len(X_clean)}")

    pipeline = build_pipeline(X_clean)
    X_17 = add_bmi(X_clean)
    support_reference, support_table = build_support_reference(X_17)
    pipeline.support_reference_ = support_reference
    pipeline.fit(X_clean, y_clean)
    predictions_before = pipeline.predict(X_clean)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, ARTIFACT_PATH)
    reloaded = joblib.load(ARTIFACT_PATH)
    predictions_after = reloaded.predict(X_clean)
    predictions_consistent = bool(np.array_equal(predictions_before, predictions_after))
    if not predictions_consistent:
        raise RuntimeError("Artifact yeniden yükleme sonrası tahminler değişti.")
    if list(reloaded.named_steps) != ["bmi_feature", "preprocessor", "classifier"]:
        raise RuntimeError("Kaydedilen Pipeline adımları beklenen sözleşmeyle eşleşmiyor.")

    artifact_hash = sha256(ARTIFACT_PATH)
    save_report_tables(
        reloaded,
        X_clean,
        y_clean,
        predictions_consistent,
        ARTIFACT_PATH.stat().st_size,
        artifact_hash,
        support_table,
    )
    generate_comparison_figures()

    old_hashes_after = {path: sha256(path) for path in PREVIOUS_ARTIFACTS}
    if old_hashes_before != old_hashes_after:
        raise RuntimeError("Önceki artifact dosyalarından biri değişti.")

    print("Nihai Random Forest + BKİ Pipeline kaydedildi.")
    print(f"Temiz eğitim kaydı: {len(X_clean)}")
    print(f"Kullanıcı girdisi: {X_clean.shape[1]}; model içi özellik: {X_17.shape[1]}")
    print(f"Parametreler: {MODEL_PARAMETERS}")
    print(f"Nested CV Accuracy: {NESTED_CV_RESULTS['accuracy_mean']:.6f}")
    print(f"Nested CV Macro F1: {NESTED_CV_RESULTS['macro_f1_mean']:.6f}")
    print(f"Artifact SHA-256: {artifact_hash}")
    print("Tam veriyle fit edilen artifact için bağımsız test skoru raporlanmaz.")
    print(f"Artifact: {ARTIFACT_PATH.relative_to(PROJECT_ROOT)}")
    return ARTIFACT_PATH


if __name__ == "__main__":
    train_and_save_final_model()
