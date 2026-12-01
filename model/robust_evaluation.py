"""Duplicate-aware, nested ve grup-duyarlı nihai model değerlendirmesi."""

import json
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import RandomizedSearchCV, StratifiedGroupKFold
from sklearn.pipeline import Pipeline

try:
    from .data_loader import load_dataset
    from .final_evaluation import MANUAL_PROFILE, MANUAL_WEIGHTS
    from .hyperparameter_tuning import SEARCH_CONFIGS
    from .predict import load_saved_pipeline
    from .preprocessing import build_preprocessor
    from .train import RANDOM_STATE, build_models
except ImportError:
    from data_loader import load_dataset
    from final_evaluation import MANUAL_PROFILE, MANUAL_WEIGHTS
    from hyperparameter_tuning import SEARCH_CONFIGS
    from predict import load_saved_pipeline
    from preprocessing import build_preprocessor
    from train import RANDOM_STATE, build_models


RESULTS_DIR = Path(__file__).resolve().parent / "final_results"
TARGET_COLUMN = "NObeyesdad"
EXPERIMENT_A = "Duplicate-aware - all 16 features"
EXPERIMENT_B = "Duplicate-aware - no Height/Weight"
OUTER_SPLITS = 5
INNER_SPLITS = 3
SEARCH_ITERATIONS = {
    "Logistic Regression": 6,
    "Decision Tree": 6,
    "Random Forest": 6,
}
SCORING = {
    "accuracy": "accuracy",
    "macro_precision": "precision_macro",
    "macro_recall": "recall_macro",
    "macro_f1": "f1_macro",
}
PREVIOUS_RESULTS = {
    EXPERIMENT_A: {
        "Logistic Regression": {"accuracy": 0.9579, "macro_f1": 0.9570},
        "Decision Tree": {"accuracy": 0.9402, "macro_f1": 0.9385},
        "Random Forest": {"accuracy": 0.9490, "macro_f1": 0.9471},
    },
    EXPERIMENT_B: {
        "Logistic Regression": {"accuracy": 0.6138, "macro_f1": 0.5942},
        "Decision Tree": {"accuracy": 0.7239, "macro_f1": 0.7198},
        "Random Forest": {"accuracy": 0.8407, "macro_f1": 0.8370},
    },
}


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    """Yeni robust sonuç tablosunu UTF-8 CSV olarak kaydeder."""
    frame.to_csv(RESULTS_DIR / filename, index=False, encoding="utf-8-sig")


def clean_exact_duplicates(
    X: pd.DataFrame,
    y: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Tamamen aynı özellik+hedef satırlarını bellekte tekilleştirir."""
    data = X.copy()
    data[TARGET_COLUMN] = y
    duplicate_mask = data.duplicated(keep="first")
    cleaned = data.loc[~duplicate_mask].reset_index(drop=True)
    audit = pd.DataFrame(
        [
            {"Measure": "Original rows", "Value": len(data)},
            {"Measure": "Exact duplicate rows removed", "Value": int(duplicate_mask.sum())},
            {"Measure": "Clean rows", "Value": len(cleaned)},
            {
                "Measure": "Rows in original duplicate groups",
                "Value": int(data.duplicated(keep=False).sum()),
            },
        ]
    )
    return cleaned[X.columns].copy(), cleaned[TARGET_COLUMN].copy(), audit


def audit_feature_groups(
    X: pd.DataFrame,
    y: pd.Series,
    feature_names: list[str],
    experiment_name: str,
    stage: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Aynı giriş gruplarını ve birden fazla hedef içeren çelişkileri raporlar."""
    data = X[feature_names].copy()
    data[TARGET_COLUMN] = y.to_numpy()
    grouped = data.groupby(feature_names, dropna=False)[TARGET_COLUMN].agg(
        GroupSize="size",
        TargetCount="nunique",
        Targets=lambda values: " | ".join(sorted(set(values.astype(str)))),
    )
    duplicated_groups = grouped[grouped["GroupSize"] > 1]
    conflicting_groups = grouped[grouped["TargetCount"] > 1]
    summary = pd.DataFrame(
        [
            {
                "Experiment": experiment_name,
                "Stage": stage,
                "Rows": len(data),
                "Unique Feature Groups": len(grouped),
                "Duplicate Feature Groups": len(duplicated_groups),
                "Rows in Duplicate Groups": int(duplicated_groups["GroupSize"].sum()),
                "Conflicting Target Groups": len(conflicting_groups),
                "Rows in Conflicting Groups": int(conflicting_groups["GroupSize"].sum()),
                "Largest Group": int(grouped["GroupSize"].max()),
            }
        ]
    )
    conflict_details = conflicting_groups.reset_index()
    if conflict_details.empty:
        conflict_details = pd.DataFrame(
            columns=[
                "Experiment",
                "Stage",
                *feature_names,
                "GroupSize",
                "TargetCount",
                "Targets",
            ]
        )
    else:
        conflict_details.insert(0, "Stage", stage)
        conflict_details.insert(0, "Experiment", experiment_name)
    return summary, conflict_details


def make_groups(X: pd.DataFrame) -> pd.Series:
    """Bir deneyin giriş sütunlarından kararlı grup kimliği üretir."""
    return pd.util.hash_pandas_object(X, index=False).rename("Group")


def build_pipeline(model_name: str, X_reference: pd.DataFrame) -> Pipeline:
    """Fold içinde fit edilmek üzere yeni ön işleme+model Pipeline'ı kurar."""
    classifier = build_models()[model_name]()
    return Pipeline(
        [
            ("preprocessor", build_preprocessor(X_reference)),
            ("classifier", classifier),
        ]
    )


def build_search(
    model_name: str,
    X_reference: pd.DataFrame,
    inner_cv: StratifiedGroupKFold,
) -> RandomizedSearchCV:
    """Sınırlı ve tekrarlanabilir inner grup-duyarlı aramayı oluşturur."""
    return RandomizedSearchCV(
        estimator=build_pipeline(model_name, X_reference),
        param_distributions=SEARCH_CONFIGS[model_name]["parameters"],
        n_iter=SEARCH_ITERATIONS[model_name],
        scoring=SCORING,
        refit="macro_f1",
        cv=inner_cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        return_train_score=False,
        error_score="raise",
    )


def clean_params(parameters: dict[str, Any]) -> dict[str, Any]:
    """Pipeline öneklerini kaldırıp JSON uyumlu parametre sözlüğü döndürür."""
    cleaned: dict[str, Any] = {}
    for name, value in parameters.items():
        cleaned[name.removeprefix("classifier__")] = value.item() if isinstance(
            value,
            np.generic,
        ) else value
    return cleaned


def run_nested_experiment(
    experiment_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    class_labels: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Üç modeli nested grup-duyarlı CV ile karşılaştırır."""
    groups = make_groups(X)
    outer_cv = StratifiedGroupKFold(
        n_splits=OUTER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    outer_splits = list(outer_cv.split(X, y, groups))
    fold_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []

    for model_name in build_models():
        oof_predictions = np.empty(len(y), dtype=object)

        for fold_number, (train_positions, validation_positions) in enumerate(
            outer_splits,
            start=1,
        ):
            X_outer_train = X.iloc[train_positions]
            X_outer_validation = X.iloc[validation_positions]
            y_outer_train = y.iloc[train_positions]
            y_outer_validation = y.iloc[validation_positions]
            groups_outer_train = groups.iloc[train_positions]
            groups_outer_validation = groups.iloc[validation_positions]

            outer_overlap = len(
                set(groups_outer_train) & set(groups_outer_validation)
            )
            inner_cv = StratifiedGroupKFold(
                n_splits=INNER_SPLITS,
                shuffle=True,
                random_state=RANDOM_STATE,
            )
            inner_max_overlap = 0
            for inner_train, inner_validation in inner_cv.split(
                X_outer_train,
                y_outer_train,
                groups_outer_train,
            ):
                inner_max_overlap = max(
                    inner_max_overlap,
                    len(
                        set(groups_outer_train.iloc[inner_train])
                        & set(groups_outer_train.iloc[inner_validation])
                    ),
                )

            started_at = perf_counter()
            search = build_search(model_name, X_outer_train, inner_cv)
            search.fit(
                X_outer_train,
                y_outer_train,
                groups=groups_outer_train,
            )
            predictions = search.best_estimator_.predict(X_outer_validation)
            elapsed_seconds = perf_counter() - started_at
            oof_predictions[validation_positions] = predictions

            precision, recall, f1, _ = precision_recall_fscore_support(
                y_outer_validation,
                predictions,
                average="macro",
                zero_division=0,
            )
            fold_rows.append(
                {
                    "Experiment": experiment_name,
                    "Model": model_name,
                    "Outer Fold": fold_number,
                    "Train Rows": len(train_positions),
                    "Validation Rows": len(validation_positions),
                    "Train Groups": groups_outer_train.nunique(),
                    "Validation Groups": groups_outer_validation.nunique(),
                    "Accuracy": accuracy_score(y_outer_validation, predictions),
                    "Macro Precision": precision,
                    "Macro Recall": recall,
                    "Macro F1": f1,
                    "Search Seconds": elapsed_seconds,
                }
            )
            parameter_rows.append(
                {
                    "Experiment": experiment_name,
                    "Model": model_name,
                    "Outer Fold": fold_number,
                    "Inner Best Macro F1": search.best_score_,
                    "Candidates Tried": SEARCH_ITERATIONS[model_name],
                    "Best Parameters": json.dumps(
                        clean_params(search.best_params_),
                        ensure_ascii=False,
                        sort_keys=True,
                    ),
                }
            )
            overlap_rows.append(
                {
                    "Experiment": experiment_name,
                    "Model": model_name,
                    "Outer Fold": fold_number,
                    "Outer Shared Groups": outer_overlap,
                    "Maximum Inner Shared Groups": inner_max_overlap,
                }
            )

        matrix = confusion_matrix(y, oof_predictions, labels=class_labels)
        for actual_index, actual_label in enumerate(class_labels):
            for predicted_index, predicted_label in enumerate(class_labels):
                confusion_rows.append(
                    {
                        "Experiment": experiment_name,
                        "Model": model_name,
                        "Actual": actual_label,
                        "Predicted": predicted_label,
                        "Count": int(matrix[actual_index, predicted_index]),
                    }
                )

    return (
        pd.DataFrame(fold_rows),
        pd.DataFrame(parameter_rows),
        pd.DataFrame(overlap_rows),
        pd.DataFrame(confusion_rows),
    )


def summarize_nested_results(fold_results: pd.DataFrame) -> pd.DataFrame:
    """Outer fold ortalama, standart sapma ve önceki sonuç farklarını üretir."""
    summary_rows: list[dict[str, Any]] = []
    for (experiment, model), group in fold_results.groupby(["Experiment", "Model"]):
        previous = PREVIOUS_RESULTS[experiment][model]
        summary_rows.append(
            {
                "Experiment": experiment,
                "Model": model,
                "Mean Accuracy": group["Accuracy"].mean(),
                "Accuracy Std": group["Accuracy"].std(ddof=0),
                "Mean Macro Precision": group["Macro Precision"].mean(),
                "Macro Precision Std": group["Macro Precision"].std(ddof=0),
                "Mean Macro Recall": group["Macro Recall"].mean(),
                "Macro Recall Std": group["Macro Recall"].std(ddof=0),
                "Mean Macro F1": group["Macro F1"].mean(),
                "Macro F1 Std": group["Macro F1"].std(ddof=0),
                "Previous Accuracy": previous["accuracy"],
                "Previous Macro F1": previous["macro_f1"],
                "Accuracy Difference": group["Accuracy"].mean()
                - previous["accuracy"],
                "Macro F1 Difference": group["Macro F1"].mean()
                - previous["macro_f1"],
                "Total Search Seconds": group["Search Seconds"].sum(),
            }
        )
    return pd.DataFrame(summary_rows)


def choose_representative_params(
    parameter_results: pd.DataFrame,
    experiment_name: str,
    model_name: str,
) -> dict[str, Any]:
    """Outer fold seçimlerinin modu; eşitlikte daha yüksek inner skoru seçer."""
    selected = parameter_results[
        parameter_results["Experiment"].eq(experiment_name)
        & parameter_results["Model"].eq(model_name)
    ]
    ranking = (
        selected.groupby("Best Parameters")
        .agg(
            Frequency=("Best Parameters", "size"),
            MeanInnerF1=("Inner Best Macro F1", "mean"),
        )
        .sort_values(["Frequency", "MeanInnerF1"], ascending=False)
    )
    return json.loads(ranking.index[0])


def fit_recommended_models(
    summary: pd.DataFrame,
    parameter_results: pd.DataFrame,
    experiment_data: dict[str, pd.DataFrame],
    y: pd.Series,
) -> tuple[pd.DataFrame, dict[str, Pipeline]]:
    """Her deney kazananını temsilî nested parametrelerle tüm temiz veriye fit eder."""
    recommendation_rows: list[dict[str, Any]] = []
    fitted_models: dict[str, Pipeline] = {}

    for experiment_name, X_experiment in experiment_data.items():
        experiment_summary = summary[summary["Experiment"].eq(experiment_name)]
        winner_row = experiment_summary.sort_values(
            ["Mean Macro F1", "Mean Accuracy"],
            ascending=False,
        ).iloc[0]
        model_name = str(winner_row["Model"])
        parameters = choose_representative_params(
            parameter_results,
            experiment_name,
            model_name,
        )
        pipeline = build_pipeline(model_name, X_experiment)
        pipeline.named_steps["classifier"].set_params(**parameters)
        pipeline.fit(X_experiment, y)
        fitted_models[experiment_name] = pipeline
        recommendation_rows.append(
            {
                "Experiment": experiment_name,
                "Recommended Model": model_name,
                "Mean Nested Macro F1": winner_row["Mean Macro F1"],
                "Macro F1 Std": winner_row["Macro F1 Std"],
                "Mean Nested Accuracy": winner_row["Mean Accuracy"],
                "Representative Parameters": json.dumps(
                    parameters,
                    ensure_ascii=False,
                    sort_keys=True,
                ),
                "Note": (
                    "Internal duplicate-aware nested validation; not external validation"
                ),
            }
        )

    return pd.DataFrame(recommendation_rows), fitted_models


def build_manual_predictions(
    fitted_models: dict[str, Pipeline],
    experiment_data: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Artifact ve robust deney kazananlarını aynı sabit profilde karşılaştırır."""
    artifact = load_saved_pipeline()
    artifact_features = artifact.model_metadata_["feature_names"]
    rows: list[dict[str, Any]] = []

    for weight in MANUAL_WEIGHTS:
        profile = {**MANUAL_PROFILE, "Weight": weight}
        frame = pd.DataFrame([profile])
        predictions = {
            "Current application artifact": str(
                artifact.predict(frame[artifact_features])[0]
            )
        }
        for experiment_name, pipeline in fitted_models.items():
            feature_names = experiment_data[experiment_name].columns.tolist()
            predictions[f"Robust winner: {experiment_name}"] = str(
                pipeline.predict(frame[feature_names])[0]
            )
        for model_label, prediction in predictions.items():
            rows.append(
                {
                    "Model": model_label,
                    "Weight": weight,
                    "Height": MANUAL_PROFILE["Height"],
                    "BMI": weight / MANUAL_PROFILE["Height"] ** 2,
                    "Prediction": prediction,
                }
            )
    return pd.DataFrame(rows)


def print_confusion_matrices(
    confusion_results: pd.DataFrame,
    class_labels: list[str],
) -> None:
    """Nested OOF confusion matrix tablolarını terminale basar."""
    for (experiment, model), group in confusion_results.groupby(
        ["Experiment", "Model"]
    ):
        matrix = group.pivot(
            index="Actual",
            columns="Predicted",
            values="Count",
        ).reindex(index=class_labels, columns=class_labels)
        print(f"\n{experiment} | {model}")
        print(matrix.to_string())


def main() -> None:
    """Duplicate-aware nested değerlendirmeyi çalıştırır ve ayrı CSV'ler üretir."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    started_at = perf_counter()
    X_original, targets = load_dataset()
    y_original = targets.squeeze(axis="columns")
    X_clean, y_clean, cleaning_audit = clean_exact_duplicates(
        X_original,
        y_original,
    )
    all_features = X_clean.columns.tolist()
    reduced_features = [
        column for column in all_features if column not in ["Height", "Weight"]
    ]
    experiment_data = {
        EXPERIMENT_A: X_clean[all_features],
        EXPERIMENT_B: X_clean[reduced_features],
    }
    class_labels = sorted(y_clean.unique().tolist())

    group_audits: list[pd.DataFrame] = []
    conflict_details: list[pd.DataFrame] = []
    for experiment_name, feature_names in [
        (EXPERIMENT_A, all_features),
        (EXPERIMENT_B, reduced_features),
    ]:
        original_summary, original_conflicts = audit_feature_groups(
            X_original,
            y_original,
            feature_names,
            experiment_name,
            "Original data",
        )
        clean_summary, clean_conflicts = audit_feature_groups(
            X_clean,
            y_clean,
            feature_names,
            experiment_name,
            "After exact duplicate removal",
        )
        group_audits.extend([original_summary, clean_summary])
        conflict_details.extend([original_conflicts, clean_conflicts])

    all_fold_results: list[pd.DataFrame] = []
    all_parameter_results: list[pd.DataFrame] = []
    all_overlap_results: list[pd.DataFrame] = []
    all_confusion_results: list[pd.DataFrame] = []

    print("Duplicate-aware değerlendirme protokolü")
    print(f"Orijinal satır: {len(X_original)}")
    print(f"Kaldırılan exact duplicate: {len(X_original) - len(X_clean)}")
    print(f"Temiz satır: {len(X_clean)}")
    print(f"Outer CV: {OUTER_SPLITS} fold StratifiedGroupKFold")
    print(f"Inner CV: {INNER_SPLITS} fold StratifiedGroupKFold")
    print("Bu iç doğrulamadır; gerçek harici doğrulama değildir.")

    for experiment_name, X_experiment in experiment_data.items():
        print(f"\nÇalışıyor: {experiment_name} ({X_experiment.shape[1]} özellik)")
        fold_results, parameters, overlaps, confusion = run_nested_experiment(
            experiment_name,
            X_experiment,
            y_clean,
            class_labels,
        )
        all_fold_results.append(fold_results)
        all_parameter_results.append(parameters)
        all_overlap_results.append(overlaps)
        all_confusion_results.append(confusion)

    fold_results = pd.concat(all_fold_results, ignore_index=True)
    parameter_results = pd.concat(all_parameter_results, ignore_index=True)
    overlap_results = pd.concat(all_overlap_results, ignore_index=True)
    confusion_results = pd.concat(all_confusion_results, ignore_index=True)
    group_audit = pd.concat(group_audits, ignore_index=True)
    conflicts = pd.concat(conflict_details, ignore_index=True)
    summary = summarize_nested_results(fold_results)
    recommendations, fitted_models = fit_recommended_models(
        summary,
        parameter_results,
        experiment_data,
        y_clean,
    )
    manual_predictions = build_manual_predictions(fitted_models, experiment_data)

    save_csv(cleaning_audit, "robust_cleaning_audit.csv")
    save_csv(group_audit, "robust_feature_group_audit.csv")
    save_csv(conflicts, "robust_conflicting_target_groups.csv")
    save_csv(overlap_results, "robust_group_overlap_checks.csv")
    save_csv(fold_results, "robust_nested_fold_metrics.csv")
    save_csv(summary, "robust_nested_summary.csv")
    save_csv(parameter_results, "robust_nested_best_parameters.csv")
    save_csv(confusion_results, "robust_nested_confusion_matrices.csv")
    save_csv(recommendations, "robust_model_recommendations.csv")
    save_csv(manual_predictions, "robust_manual_predictions.csv")

    print("\nÖzellik grubu denetimi")
    print(group_audit.to_string(index=False))
    print("\nNested outer-fold sonuç özeti")
    print(summary.to_string(index=False, float_format=lambda value: f"{value:.4f}"))
    print_confusion_matrices(confusion_results, class_labels)
    print("\nGrup örtüşmesi maksimumları")
    print(
        overlap_results.groupby(["Experiment", "Model"])[
            ["Outer Shared Groups", "Maximum Inner Shared Groups"]
        ].max().to_string()
    )
    print("\nNihai model önerileri")
    print(recommendations.to_string(index=False))
    print("\nManuel profil")
    print(
        manual_predictions.pivot(
            index=["Weight", "BMI"],
            columns="Model",
            values="Prediction",
        ).to_string()
    )
    print(f"\nToplam süre: {perf_counter() - started_at:.2f} saniye")
    print(f"Yeni tablolar: {RESULTS_DIR}")
    print("Mevcut artifact kaydedilmedi veya değiştirilmedi.")


if __name__ == "__main__":
    main()
