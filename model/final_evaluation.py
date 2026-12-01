"""Nihai model adaylarını değerlendirir ve rapor tablolarını üretir."""

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

try:
    from .data_loader import load_dataset
    from .error_analysis import BEST_PARAMETERS, EXPERIMENT_A
    from .predict import load_saved_pipeline
    from .preprocessing import build_preprocessor
    from .train import RANDOM_STATE, build_models, split_dataset
except ImportError:
    from data_loader import load_dataset
    from error_analysis import BEST_PARAMETERS, EXPERIMENT_A
    from predict import load_saved_pipeline
    from preprocessing import build_preprocessor
    from train import RANDOM_STATE, build_models, split_dataset


RESULTS_DIR = Path(__file__).resolve().parent / "final_results"
EXCLUDED_FEATURES = ["Height", "Weight"]
MANUAL_WEIGHTS = [45, 80, 95, 110, 130, 170]
MANUAL_PROFILE = {
    "Gender": "Female",
    "Age": 22,
    "Height": 1.70,
    "family_history_with_overweight": "yes",
    "FAVC": "yes",
    "FCVC": 2,
    "NCP": 3,
    "CAEC": "no",
    "SMOKE": "no",
    "CH2O": 2,
    "SCC": "no",
    "FAF": 1,
    "TUE": 1,
    "CALC": "no",
    "MTRANS": "Public_Transportation",
}

TRAINING_CV_EVIDENCE = pd.DataFrame(
    [
        {
            "Candidate": "Optimized Logistic Regression - all features",
            "Features": "All 16",
            "CV Accuracy": 0.9579,
            "CV Macro F1": 0.9570,
            "Selection": "Primary full-feature candidate",
        },
        {
            "Candidate": "Optimized Random Forest - all features",
            "Features": "All 16",
            "CV Accuracy": 0.9490,
            "CV Macro F1": 0.9471,
            "Selection": "Secondary full-feature candidate",
        },
        {
            "Candidate": "Baseline Random Forest - no Height/Weight",
            "Features": "14; Height and Weight excluded",
            "CV Accuracy": 0.8407,
            "CV Macro F1": 0.8370,
            "Selection": "Primary lifestyle-only candidate",
        },
        {
            "Candidate": "Optimized Random Forest - no Height/Weight",
            "Features": "14; Height and Weight excluded",
            "CV Accuracy": 0.8276,
            "CV Macro F1": 0.8242,
            "Selection": "Not selected; below baseline RF",
        },
    ]
)


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    """Bir tabloyu Excel uyumlu UTF-8 CSV olarak kaydeder."""
    frame.to_csv(RESULTS_DIR / filename, index=False, encoding="utf-8-sig")


def build_selected_candidates(X_train: pd.DataFrame) -> dict[str, tuple[Pipeline, list[str]]]:
    """Yalnızca eğitim-CV kanıtıyla seçilen üç adayı oluşturur."""
    model_factories = build_models()

    logistic = model_factories["Logistic Regression"]()
    logistic.set_params(**BEST_PARAMETERS[EXPERIMENT_A]["Logistic Regression"])

    tuned_forest = model_factories["Random Forest"]()
    tuned_forest.set_params(**BEST_PARAMETERS[EXPERIMENT_A]["Random Forest"])

    baseline_forest = model_factories["Random Forest"]()
    reduced_features = [
        column for column in X_train.columns if column not in EXCLUDED_FEATURES
    ]

    return {
        "Optimized Logistic Regression - all features": (
            Pipeline(
                [
                    ("preprocessor", build_preprocessor(X_train)),
                    ("classifier", logistic),
                ]
            ),
            X_train.columns.tolist(),
        ),
        "Optimized Random Forest - all features": (
            Pipeline(
                [
                    ("preprocessor", build_preprocessor(X_train)),
                    ("classifier", tuned_forest),
                ]
            ),
            X_train.columns.tolist(),
        ),
        "Baseline Random Forest - no Height/Weight": (
            Pipeline(
                [
                    (
                        "preprocessor",
                        build_preprocessor(X_train[reduced_features]),
                    ),
                    ("classifier", baseline_forest),
                ]
            ),
            reduced_features,
        ),
    }


def evaluate_candidates(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    class_labels: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Pipeline]]:
    """Adayları bellekte eğitir ve daha önce görülmüş holdout üzerinde raporlar."""
    metric_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []
    fitted_candidates: dict[str, Pipeline] = {}

    for candidate_name, (pipeline, feature_names) in build_selected_candidates(
        X_train
    ).items():
        pipeline.fit(X_train[feature_names], y_train)
        predictions = pipeline.predict(X_test[feature_names])
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )
        metric_rows.append(
            {
                "Candidate": candidate_name,
                "Role": "Final candidate selected from training CV",
                "Feature Count": len(feature_names),
                "Accuracy": accuracy_score(y_test, predictions),
                "Macro Precision": precision,
                "Macro Recall": recall,
                "Macro F1": f1,
                "Evaluation Set": (
                    "423-row historical holdout; previously observed, not independent"
                ),
            }
        )
        matrix = confusion_matrix(y_test, predictions, labels=class_labels)
        for actual_index, actual_label in enumerate(class_labels):
            for predicted_index, predicted_label in enumerate(class_labels):
                confusion_rows.append(
                    {
                        "Candidate": candidate_name,
                        "Actual": actual_label,
                        "Predicted": predicted_label,
                        "Count": int(matrix[actual_index, predicted_index]),
                    }
                )
        fitted_candidates[candidate_name] = pipeline

    artifact = load_saved_pipeline()
    artifact_predictions = artifact.predict(X_test)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test,
        artifact_predictions,
        average="macro",
        zero_division=0,
    )
    metric_rows.append(
        {
            "Candidate": "Current application artifact - baseline RF all features",
            "Role": "Operational reference; not selected as scientific final model",
            "Feature Count": X_test.shape[1],
            "Accuracy": accuracy_score(y_test, artifact_predictions),
            "Macro Precision": precision,
            "Macro Recall": recall,
            "Macro F1": f1,
            "Evaluation Set": (
                "423-row historical holdout; previously observed, not independent"
            ),
        }
    )
    artifact_matrix = confusion_matrix(
        y_test,
        artifact_predictions,
        labels=class_labels,
    )
    for actual_index, actual_label in enumerate(class_labels):
        for predicted_index, predicted_label in enumerate(class_labels):
            confusion_rows.append(
                {
                    "Candidate": (
                        "Current application artifact - baseline RF all features"
                    ),
                    "Actual": actual_label,
                    "Predicted": predicted_label,
                    "Count": int(artifact_matrix[actual_index, predicted_index]),
                }
            )

    return (
        pd.DataFrame(metric_rows),
        pd.DataFrame(confusion_rows),
        fitted_candidates,
    )


def analyze_duplicates(
    X: pd.DataFrame,
    y: pd.Series,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> pd.DataFrame:
    """Tam satır, özellik ve CV fold düzeyinde duplicate örtüşmesini ölçer."""
    full_data = X.copy()
    full_data["NObeyesdad"] = y
    train_data = X_train.copy()
    train_data["NObeyesdad"] = y_train
    test_data = X_test.copy()
    test_data["NObeyesdad"] = y_test

    full_hash = pd.util.hash_pandas_object(full_data, index=False)
    train_full_hash = pd.util.hash_pandas_object(train_data, index=False)
    test_full_hash = pd.util.hash_pandas_object(test_data, index=False)
    train_feature_hash = pd.util.hash_pandas_object(X_train, index=False)
    test_feature_hash = pd.util.hash_pandas_object(X_test, index=False)

    shared_full = set(train_full_hash) & set(test_full_hash)
    shared_features = set(train_feature_hash) & set(test_feature_hash)

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_validation_rows_with_training_match = 0
    cv_folds_with_overlap = 0
    for fold_train_positions, fold_validation_positions in cv.split(X_train, y_train):
        fold_train = X_train.iloc[fold_train_positions]
        fold_validation = X_train.iloc[fold_validation_positions]
        fold_train_hash = set(pd.util.hash_pandas_object(fold_train, index=False))
        fold_validation_hash = pd.util.hash_pandas_object(
            fold_validation,
            index=False,
        )
        matched_rows = int(fold_validation_hash.isin(fold_train_hash).sum())
        cv_validation_rows_with_training_match += matched_rows
        cv_folds_with_overlap += int(matched_rows > 0)

    rows = [
        ("Dataset rows", len(full_data)),
        ("Duplicate excess rows in full dataset", int(full_data.duplicated().sum())),
        (
            "Rows participating in duplicate groups",
            int(full_data.duplicated(keep=False).sum()),
        ),
        ("Duplicate excess rows in training split", int(train_data.duplicated().sum())),
        ("Duplicate excess rows in test split", int(test_data.duplicated().sum())),
        ("Shared exact row signatures across train/test", len(shared_full)),
        (
            "Training rows with exact match in test",
            int(train_full_hash.isin(shared_full).sum()),
        ),
        (
            "Test rows with exact match in training",
            int(test_full_hash.isin(shared_full).sum()),
        ),
        ("Shared feature signatures across train/test", len(shared_features)),
        (
            "Test feature rows with match in training",
            int(test_feature_hash.isin(shared_features).sum()),
        ),
        ("CV folds containing duplicate overlap", cv_folds_with_overlap),
        (
            "CV validation rows with duplicate in fold training",
            cv_validation_rows_with_training_match,
        ),
        ("Unique full-row signatures", int(full_hash.nunique())),
    ]
    return pd.DataFrame(rows, columns=["Measure", "Value"])


def build_distribution_tables(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Boy, kilo, BKİ, cinsiyet, sınıf ve yüksek kilo dağılımlarını hazırlar."""
    train = X_train.copy()
    train["NObeyesdad"] = y_train
    train["BMI"] = train["Weight"] / train["Height"].pow(2)

    summary_rows: list[dict[str, Any]] = []
    grouping_specs = [
        ("All training", []),
        ("Gender", ["Gender"]),
        ("Class", ["NObeyesdad"]),
        ("Gender + Class", ["Gender", "NObeyesdad"]),
    ]
    for scope, group_columns in grouping_specs:
        groups = [((), train)] if not group_columns else train.groupby(group_columns)
        for group_key, group in groups:
            if not isinstance(group_key, tuple):
                group_key = (group_key,)
            group_values = dict(zip(group_columns, group_key))
            for variable in ["Height", "Weight", "BMI"]:
                summary_rows.append(
                    {
                        "Scope": scope,
                        "Gender": group_values.get("Gender", "All"),
                        "Class": group_values.get("NObeyesdad", "All"),
                        "Variable": variable,
                        "Count": len(group),
                        "Mean": group[variable].mean(),
                        "Std": group[variable].std(),
                        "Min": group[variable].min(),
                        "Q1": group[variable].quantile(0.25),
                        "Median": group[variable].median(),
                        "Q3": group[variable].quantile(0.75),
                        "Max": group[variable].max(),
                    }
                )

    class_rows: list[dict[str, Any]] = []
    for split_name, target in [("Train", y_train), ("Test", y_test)]:
        counts = target.value_counts().sort_index()
        for class_label, count in counts.items():
            class_rows.append(
                {
                    "Split": split_name,
                    "Class": class_label,
                    "Count": int(count),
                    "Percent": count / len(target) * 100,
                }
            )

    gender_class = (
        train.groupby(["Gender", "NObeyesdad"])
        .size()
        .rename("Count")
        .reset_index()
    )
    gender_class["Percent within gender"] = gender_class.groupby("Gender")[
        "Count"
    ].transform(lambda series: series / series.sum() * 100)

    high_weight_rows: list[dict[str, Any]] = []
    for height_scope, scoped_data in [
        ("All heights", train),
        ("Height 1.65-1.75", train[train["Height"].between(1.65, 1.75)]),
    ]:
        for threshold in [95, 110, 130, 150]:
            selected = scoped_data[scoped_data["Weight"] >= threshold]
            counts = selected["NObeyesdad"].value_counts().sort_index()
            for class_label, count in counts.items():
                high_weight_rows.append(
                    {
                        "Height Scope": height_scope,
                        "Weight Threshold": f">= {threshold} kg",
                        "Class": class_label,
                        "Count": int(count),
                        "Percent within threshold": count / len(selected) * 100,
                        "Total matching rows": len(selected),
                    }
                )

    return (
        pd.DataFrame(summary_rows),
        pd.DataFrame(class_rows),
        gender_class,
        pd.DataFrame(high_weight_rows),
    )


def build_manual_prediction_table(
    fitted_candidates: dict[str, Pipeline],
) -> pd.DataFrame:
    """Artifact ve boy/kilo dâhil adayların sabit profilde tahminlerini karşılaştırır."""
    artifact = load_saved_pipeline()
    artifact_features = artifact.model_metadata_["feature_names"]
    rows: list[dict[str, Any]] = []

    for weight in MANUAL_WEIGHTS:
        profile = {**MANUAL_PROFILE, "Weight": weight}
        frame = pd.DataFrame([profile])
        predictions = {
            "Current artifact - baseline RF": str(
                artifact.predict(frame[artifact_features])[0]
            ),
            "Optimized Logistic Regression": str(
                fitted_candidates[
                    "Optimized Logistic Regression - all features"
                ].predict(frame)[0]
            ),
            "Optimized Random Forest": str(
                fitted_candidates[
                    "Optimized Random Forest - all features"
                ].predict(frame)[0]
            ),
        }
        for model_name, prediction in predictions.items():
            rows.append(
                {
                    "Model": model_name,
                    "Weight": weight,
                    "Height": MANUAL_PROFILE["Height"],
                    "BMI": weight / MANUAL_PROFILE["Height"] ** 2,
                    "Prediction": prediction,
                }
            )
    return pd.DataFrame(rows)


def build_artifact_diagnostics(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    class_labels: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Uç profil desteğini, artifact olasılıklarını ve özellik önemlerini çıkarır."""
    train = X_train.copy()
    train["Class"] = y_train
    categorical_profile = {
        key: value
        for key, value in MANUAL_PROFILE.items()
        if key
        in {
            "Gender",
            "family_history_with_overweight",
            "FAVC",
            "CAEC",
            "SMOKE",
            "SCC",
            "CALC",
            "MTRANS",
        }
    }
    exact_mask = pd.Series(True, index=train.index)
    for column, value in categorical_profile.items():
        exact_mask &= train[column].eq(value)

    support_scopes = {
        "Exact manual categorical profile": train[exact_mask],
        "Female and CAEC=no": train[
            train["Gender"].eq("Female") & train["CAEC"].eq("no")
        ],
        "Female, Height 1.65-1.75, Weight >=110": train[
            train["Gender"].eq("Female")
            & train["Height"].between(1.65, 1.75)
            & train["Weight"].ge(110)
        ],
    }
    support_rows: list[dict[str, Any]] = []
    for scope, scoped_data in support_scopes.items():
        counts = scoped_data["Class"].value_counts().reindex(class_labels, fill_value=0)
        for class_label, count in counts.items():
            support_rows.append(
                {
                    "Scope": scope,
                    "Class": class_label,
                    "Count": int(count),
                    "Scope Total": len(scoped_data),
                }
            )

    artifact = load_saved_pipeline()
    probability_rows: list[dict[str, Any]] = []
    for weight in MANUAL_WEIGHTS:
        frame = pd.DataFrame([{**MANUAL_PROFILE, "Weight": weight}])
        probabilities = artifact.predict_proba(frame)[0]
        prediction = str(artifact.classes_[int(np.argmax(probabilities))])
        for class_label, probability in zip(artifact.classes_, probabilities):
            probability_rows.append(
                {
                    "Weight": weight,
                    "BMI": weight / MANUAL_PROFILE["Height"] ** 2,
                    "Predicted Class": prediction,
                    "Class": class_label,
                    "Probability": float(probability),
                }
            )

    preprocessor = artifact.named_steps["preprocessor"]
    classifier = artifact.named_steps["classifier"]
    importance = pd.DataFrame(
        {
            "Transformed Feature": preprocessor.get_feature_names_out(),
            "Importance": classifier.feature_importances_,
        }
    ).sort_values("Importance", ascending=False, ignore_index=True)

    return (
        pd.DataFrame(support_rows),
        pd.DataFrame(probability_rows),
        importance,
    )


def print_confusion_matrices(
    confusion_results: pd.DataFrame,
    class_labels: list[str],
) -> None:
    """Uzun formdaki confusion matrix sonuçlarını okunabilir tablolar olarak gösterir."""
    for candidate_name in confusion_results["Candidate"].unique():
        candidate_rows = confusion_results[
            confusion_results["Candidate"] == candidate_name
        ]
        matrix = candidate_rows.pivot(
            index="Actual",
            columns="Predicted",
            values="Count",
        ).reindex(index=class_labels, columns=class_labels)
        print(f"\n{candidate_name} - Confusion Matrix")
        print(matrix.to_string())


def main() -> None:
    """Bütün analizleri çalıştırır ve düzenli rapor tablolarını kaydeder."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    X, targets = load_dataset()
    y = targets.squeeze(axis="columns")
    X_train, X_test, y_train, y_test = split_dataset(X, y)
    class_labels = sorted(y.unique().tolist())

    print("Değerlendirme protokolü")
    print(f"- Eğitim: {len(X_train)} satır")
    print(f"- Tarihsel holdout: {len(X_test)} satır")
    print("- Aday seçimi yalnızca önceki eğitim-CV sonuçlarına dayalıdır.")
    print("- Holdout sonuçları daha önce görülmüştür; bağımsız test kanıtı değildir.")
    print("- Hiçbir model artifact'ı kaydedilmeyecektir.")

    metrics, confusion_results, fitted_candidates = evaluate_candidates(
        X_train,
        X_test,
        y_train,
        y_test,
        class_labels,
    )
    duplicates = analyze_duplicates(
        X,
        y,
        X_train,
        X_test,
        y_train,
        y_test,
    )
    distribution, class_distribution, gender_class, high_weight = (
        build_distribution_tables(X_train, X_test, y_train, y_test)
    )
    manual_predictions = build_manual_prediction_table(fitted_candidates)
    profile_support, artifact_probabilities, artifact_importance = (
        build_artifact_diagnostics(X_train, y_train, class_labels)
    )

    save_csv(TRAINING_CV_EVIDENCE, "training_cv_candidate_evidence.csv")
    save_csv(metrics, "final_candidate_metrics.csv")
    save_csv(confusion_results, "final_confusion_matrices.csv")
    save_csv(manual_predictions, "manual_profile_predictions.csv")
    save_csv(duplicates, "duplicate_leakage_summary.csv")
    save_csv(distribution, "training_distribution_summary.csv")
    save_csv(class_distribution, "class_distribution.csv")
    save_csv(gender_class, "gender_class_distribution.csv")
    save_csv(high_weight, "high_weight_class_distribution.csv")
    save_csv(profile_support, "manual_profile_training_support.csv")
    save_csv(artifact_probabilities, "artifact_manual_probabilities.csv")
    save_csv(artifact_importance, "artifact_feature_importance.csv")

    print("\nEğitim-CV aday seçim kanıtı")
    print(TRAINING_CV_EVIDENCE.to_string(index=False))
    print("\nTarihsel holdout sonuçları")
    print(metrics.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print_confusion_matrices(confusion_results, class_labels)
    print("\nDuplicate ve olası sızıntı özeti")
    print(duplicates.to_string(index=False))
    print("\nManuel profil tahminleri")
    print(
        manual_predictions.pivot(
            index=["Weight", "BMI"],
            columns="Model",
            values="Prediction",
        ).to_string()
    )
    print("\nManuel profil eğitim desteği")
    print(profile_support.to_string(index=False))
    print("\nArtifact en önemli 15 dönüştürülmüş özellik")
    print(artifact_importance.head(15).to_string(index=False))
    print(f"\nTablolar kaydedildi: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
