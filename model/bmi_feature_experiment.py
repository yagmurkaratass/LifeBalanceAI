"""BKİ özelliğinin model davranışı ve duplicate-aware nested CV etkisini inceler.

Bu deney mevcut uygulama artifact'ını değiştirmez. Üretilen modeller yalnızca süreç
belleğinde tutulur ve sonuçlar ayrı CSV dosyalarına yazılır. BKİ referans uyumu bir
sınıflandırma doğruluğu metriği değildir.
"""

from __future__ import annotations

import hashlib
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
from sklearn.model_selection import StratifiedGroupKFold

try:
    from .data_loader import load_dataset
    from .predict import ARTIFACT_PATH, load_saved_pipeline
    from .robust_evaluation import (
        INNER_SPLITS,
        OUTER_SPLITS,
        SEARCH_ITERATIONS,
        build_search,
        build_pipeline,
        clean_params,
        choose_representative_params,
        clean_exact_duplicates,
        make_groups,
    )
except ImportError:
    from data_loader import load_dataset
    from predict import ARTIFACT_PATH, load_saved_pipeline
    from robust_evaluation import (
        INNER_SPLITS,
        OUTER_SPLITS,
        SEARCH_ITERATIONS,
        build_search,
        build_pipeline,
        clean_params,
        choose_representative_params,
        clean_exact_duplicates,
        make_groups,
    )


PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = Path(__file__).resolve().parent / "bmi_experiment_results"
CURRENT_RESULTS_PATH = (
    Path(__file__).resolve().parent / "final_results" / "robust_nested_summary.csv"
)
EXPERIMENT_16 = "Duplicate-aware - all 16 features"
EXPERIMENT_17 = "Duplicate-aware - all 16 features + BMI"
BMI_FEATURE = "BMI"


LIFESTYLE_PROFILES: dict[str, dict[str, Any]] = {
    "Dengeli referans": {
        "Gender": "Female",
        "Age": 22,
        "family_history_with_overweight": "yes",
        "FAVC": "yes",
        "FCVC": 2.0,
        "NCP": 3.0,
        "CAEC": "Sometimes",
        "SMOKE": "no",
        "CH2O": 2.0,
        "SCC": "no",
        "FAF": 1.0,
        "TUE": 1.0,
        "CALC": "Sometimes",
        "MTRANS": "Public_Transportation",
    },
    "Aktif yaşam": {
        "Gender": "Male",
        "Age": 30,
        "family_history_with_overweight": "no",
        "FAVC": "no",
        "FCVC": 3.0,
        "NCP": 3.0,
        "CAEC": "no",
        "SMOKE": "no",
        "CH2O": 3.0,
        "SCC": "yes",
        "FAF": 3.0,
        "TUE": 0.0,
        "CALC": "no",
        "MTRANS": "Walking",
    },
    "Hareketsiz yaşam": {
        "Gender": "Female",
        "Age": 35,
        "family_history_with_overweight": "yes",
        "FAVC": "yes",
        "FCVC": 1.0,
        "NCP": 4.0,
        "CAEC": "Always",
        "SMOKE": "no",
        "CH2O": 1.0,
        "SCC": "no",
        "FAF": 0.0,
        "TUE": 2.0,
        "CALC": "Frequently",
        "MTRANS": "Automobile",
    },
    "Uç profil geçmişi": {
        "Gender": "Female",
        "Age": 22,
        "family_history_with_overweight": "yes",
        "FAVC": "yes",
        "FCVC": 2.0,
        "NCP": 3.0,
        "CAEC": "no",
        "SMOKE": "no",
        "CH2O": 2.0,
        "SCC": "no",
        "FAF": 1.0,
        "TUE": 1.0,
        "CALC": "no",
        "MTRANS": "Public_Transportation",
    },
}

PROFILE_HEIGHTS = [1.40, 1.55, 1.70, 1.85, 1.98, 2.00]
PROFILE_WEIGHTS = [40.0, 50.0, 60.0, 70.0, 80.0, 95.0, 110.0, 130.0, 150.0, 170.0]


def sha256(path: Path) -> str:
    """Dosyanın SHA-256 özetini döndürür."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    """Deney çıktısını ayrı klasöre UTF-8 olarak kaydeder."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS_DIR / filename, index=False, encoding="utf-8-sig")


def add_bmi(X: pd.DataFrame) -> pd.DataFrame:
    """Boy ve kilodan deterministik BKİ özelliği üretir."""
    result = X.copy()
    result[BMI_FEATURE] = result["Weight"] / result["Height"].pow(2)
    return result


def bmi_reference(bmi: float) -> tuple[str, str]:
    """Yetişkin BKİ aralığını ve uyumlu olabilecek veri seti sınıflarını döndürür."""
    if bmi < 18.5:
        return "Yetersiz kilo", "Insufficient_Weight"
    if bmi < 25.0:
        return "Normal kilo", "Normal_Weight"
    if bmi < 30.0:
        return "Fazla kilolu", "Overweight_Level_I|Overweight_Level_II"
    if bmi < 35.0:
        return "Obezite Tip I", "Obesity_Type_I"
    if bmi < 40.0:
        return "Obezite Tip II", "Obesity_Type_II"
    return "Obezite Tip III", "Obesity_Type_III"


def prediction_matches_reference(prediction: str, compatible: str) -> bool:
    """Tahmini yetişkin BKİ referansının uyumlu sınıf kümesiyle karşılaştırır."""
    return prediction in compatible.split("|")


def build_distribution_table(X: pd.DataFrame, y: pd.Series) -> pd.DataFrame:
    """Temiz eğitim verisindeki boy, kilo ve BKİ dağılımlarını sınıf bazında özetler."""
    data = add_bmi(X)
    data["Class"] = y.to_numpy()
    rows: list[dict[str, Any]] = []
    for class_name, group in data.groupby("Class", sort=True):
        for feature in ["Height", "Weight", BMI_FEATURE]:
            values = group[feature]
            rows.append(
                {
                    "Class": class_name,
                    "Feature": feature,
                    "Count": len(values),
                    "Mean": values.mean(),
                    "Std": values.std(ddof=1),
                    "Min": values.min(),
                    "Q1": values.quantile(0.25),
                    "Median": values.median(),
                    "Q3": values.quantile(0.75),
                    "Max": values.max(),
                }
            )
    return pd.DataFrame(rows)


def build_profile_grid() -> pd.DataFrame:
    """Boy, kilo ve yaşam tarzını sistematik değiştiren yetişkin profil ızgarası oluşturur."""
    rows: list[dict[str, Any]] = []
    for lifestyle_name, lifestyle in LIFESTYLE_PROFILES.items():
        for height in PROFILE_HEIGHTS:
            for weight in PROFILE_WEIGHTS:
                bmi = weight / height**2
                reference, compatible = bmi_reference(bmi)
                rows.append(
                    {
                        "Lifestyle Profile": lifestyle_name,
                        **lifestyle,
                        "Height": height,
                        "Weight": weight,
                        BMI_FEATURE: bmi,
                        "BMI Reference": reference,
                        "BMI Compatible Classes": compatible,
                    }
                )
    return pd.DataFrame(rows)


def predict_grid(
    pipeline: Any,
    grid: pd.DataFrame,
    feature_names: list[str],
    model_label: str,
) -> pd.DataFrame:
    """Bir modelin profil ızgarasındaki tahmin ve BKİ referans uyumunu çıkarır."""
    predictions = pipeline.predict(grid[feature_names])
    result = grid[
        [
            "Lifestyle Profile",
            "Age",
            "Gender",
            "Height",
            "Weight",
            BMI_FEATURE,
            "BMI Reference",
            "BMI Compatible Classes",
            "Within Clean Training BMI Range",
        ]
    ].copy()
    result.insert(0, "Model", model_label)
    result["Prediction"] = predictions
    result["BMI Reference Consistent"] = [
        prediction_matches_reference(str(prediction), compatible)
        for prediction, compatible in zip(
            predictions,
            result["BMI Compatible Classes"],
        )
    ]
    return result


def summarize_profile_consistency(details: pd.DataFrame) -> pd.DataFrame:
    """Referans uyum oranlarını model ve yaşam tarzı bazında özetler."""
    summaries: list[pd.DataFrame] = []
    scopes = {
        "All systematic profiles": details,
        "BMI within clean training range": details[
            details["Within Clean Training BMI Range"]
        ],
    }
    for scope_name, scope in scopes.items():
        summary = (
            scope.groupby(["Model", "Lifestyle Profile"], sort=False)
            .agg(
                Profiles=("Prediction", "size"),
                Consistent=("BMI Reference Consistent", "sum"),
            )
            .reset_index()
        )
        summary.insert(0, "Support Scope", scope_name)
        summaries.append(summary)
    result = pd.concat(summaries, ignore_index=True)
    result["BMI Reference Consistency Rate"] = result["Consistent"] / result["Profiles"]
    result["Interpretation"] = (
        "Behavioral agreement only; not classification accuracy or clinical validity"
    )
    return result


def summarize_nested(folds: pd.DataFrame) -> pd.DataFrame:
    """17 özellikli nested CV fold sonuçlarını özetler."""
    return (
        folds.groupby(["Experiment", "Model"], as_index=False)
        .agg(
            **{
                "Mean Accuracy": ("Accuracy", "mean"),
                "Accuracy Std": ("Accuracy", lambda values: values.std(ddof=0)),
                "Mean Macro Precision": ("Macro Precision", "mean"),
                "Mean Macro Recall": ("Macro Recall", "mean"),
                "Mean Macro F1": ("Macro F1", "mean"),
                "Macro F1 Std": ("Macro F1", lambda values: values.std(ddof=0)),
                "Total Search Seconds": ("Search Seconds", "sum"),
            }
        )
    )


def run_nested_bmi_experiment(
    X_17: pd.DataFrame,
    y: pd.Series,
    grouping_reference: pd.DataFrame,
    class_labels: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """17 özelliği, mevcut 16 özellik deneyiyle aynı grup/fold temelinde değerlendirir."""
    groups = make_groups(grouping_reference)
    outer_cv = StratifiedGroupKFold(
        n_splits=OUTER_SPLITS,
        shuffle=True,
        random_state=42,
    )
    outer_splits = list(outer_cv.split(X_17, y, groups))
    fold_rows: list[dict[str, Any]] = []
    parameter_rows: list[dict[str, Any]] = []
    overlap_rows: list[dict[str, Any]] = []
    confusion_rows: list[dict[str, Any]] = []

    for model_name in ["Logistic Regression", "Decision Tree", "Random Forest"]:
        oof_predictions = np.empty(len(y), dtype=object)
        for fold_number, (train_positions, validation_positions) in enumerate(
            outer_splits,
            start=1,
        ):
            X_train = X_17.iloc[train_positions]
            X_validation = X_17.iloc[validation_positions]
            y_train = y.iloc[train_positions]
            y_validation = y.iloc[validation_positions]
            train_groups = groups.iloc[train_positions]
            validation_groups = groups.iloc[validation_positions]
            outer_overlap = len(set(train_groups) & set(validation_groups))

            inner_cv = StratifiedGroupKFold(
                n_splits=INNER_SPLITS,
                shuffle=True,
                random_state=42,
            )
            inner_max_overlap = 0
            for inner_train, inner_validation in inner_cv.split(
                X_train,
                y_train,
                train_groups,
            ):
                inner_max_overlap = max(
                    inner_max_overlap,
                    len(
                        set(train_groups.iloc[inner_train])
                        & set(train_groups.iloc[inner_validation])
                    ),
                )

            started_at = perf_counter()
            search = build_search(model_name, X_train, inner_cv)
            search.fit(X_train, y_train, groups=train_groups)
            predictions = search.best_estimator_.predict(X_validation)
            elapsed = perf_counter() - started_at
            oof_predictions[validation_positions] = predictions
            precision, recall, f1, _ = precision_recall_fscore_support(
                y_validation,
                predictions,
                average="macro",
                zero_division=0,
            )
            fold_rows.append(
                {
                    "Experiment": EXPERIMENT_17,
                    "Model": model_name,
                    "Outer Fold": fold_number,
                    "Train Rows": len(train_positions),
                    "Validation Rows": len(validation_positions),
                    "Train Groups": train_groups.nunique(),
                    "Validation Groups": validation_groups.nunique(),
                    "Accuracy": accuracy_score(y_validation, predictions),
                    "Macro Precision": precision,
                    "Macro Recall": recall,
                    "Macro F1": f1,
                    "Search Seconds": elapsed,
                }
            )
            parameter_rows.append(
                {
                    "Experiment": EXPERIMENT_17,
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
                    "Experiment": EXPERIMENT_17,
                    "Model": model_name,
                    "Outer Fold": fold_number,
                    "Outer Shared Groups": outer_overlap,
                    "Maximum Inner Shared Groups": inner_max_overlap,
                    "Grouping Features": "Original 16 features (paired with baseline protocol)",
                }
            )

        matrix = confusion_matrix(y, oof_predictions, labels=class_labels)
        for actual_index, actual_label in enumerate(class_labels):
            for predicted_index, predicted_label in enumerate(class_labels):
                confusion_rows.append(
                    {
                        "Experiment": EXPERIMENT_17,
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


def build_comparison(summary_17: pd.DataFrame) -> pd.DataFrame:
    """Mevcut yayımlanmış 16 özellik sonucuyla 17 özellik deneyini karşılaştırır."""
    current = pd.read_csv(CURRENT_RESULTS_PATH)
    current = current[current["Experiment"].eq(EXPERIMENT_16)].copy()
    columns = [
        "Experiment",
        "Model",
        "Mean Accuracy",
        "Accuracy Std",
        "Mean Macro F1",
        "Macro F1 Std",
    ]
    comparison = pd.concat([current[columns], summary_17[columns]], ignore_index=True)
    baseline = current.set_index("Model")
    comparison["Accuracy Difference vs Same 16-Feature Model"] = comparison.apply(
        lambda row: row["Mean Accuracy"] - baseline.loc[row["Model"], "Mean Accuracy"],
        axis=1,
    )
    comparison["Macro F1 Difference vs Same 16-Feature Model"] = comparison.apply(
        lambda row: row["Mean Macro F1"] - baseline.loc[row["Model"], "Mean Macro F1"],
        axis=1,
    )
    comparison["Validation Scope"] = "Internal nested CV; not external clinical validation"
    return comparison


def fit_experimental_models(
    X_17: pd.DataFrame,
    y: pd.Series,
    parameters: pd.DataFrame,
) -> dict[str, Any]:
    """Temsilî nested parametrelerle yalnızca davranış incelemesi için modelleri fit eder."""
    fitted: dict[str, Any] = {}
    for model_name in ["Logistic Regression", "Decision Tree", "Random Forest"]:
        selected = choose_representative_params(parameters, EXPERIMENT_17, model_name)
        pipeline = build_pipeline(model_name, X_17)
        pipeline.set_params(
            **{f"classifier__{name}": value for name, value in selected.items()}
        )
        pipeline.fit(X_17, y)
        fitted[model_name] = pipeline
    return fitted


def main() -> None:
    """BKİ deneyini çalıştırır ve artifact üretmeden ayrı sonuç tabloları yazar."""
    artifact_hash_before = sha256(ARTIFACT_PATH)
    X_original, targets = load_dataset()
    y_original = targets.squeeze(axis="columns")
    X_clean, y_clean, cleaning_audit = clean_exact_duplicates(X_original, y_original)
    X_17 = add_bmi(X_clean)

    duplicate_partition_unchanged = bool(
        X_clean.duplicated(keep=False).equals(X_17.duplicated(keep=False))
    )
    if not duplicate_partition_unchanged:
        raise RuntimeError("Türetilmiş BKİ özelliği duplicate grup yapısını değiştirdi.")

    class_labels = sorted(y_clean.unique().tolist())
    distribution = build_distribution_table(X_clean, y_clean)
    folds, parameters, overlaps, confusion = run_nested_bmi_experiment(
        X_17,
        y_clean,
        X_clean,
        class_labels,
    )
    summary_17 = summarize_nested(folds)
    comparison = build_comparison(summary_17)

    grid = build_profile_grid()
    grid["Within Clean Training BMI Range"] = grid[BMI_FEATURE].between(
        X_17[BMI_FEATURE].min(),
        X_17[BMI_FEATURE].max(),
    )
    current_pipeline = load_saved_pipeline()
    current_features = current_pipeline.model_metadata_["feature_names"]
    profile_results = [
        predict_grid(
            current_pipeline,
            grid,
            current_features,
            "Current artifact - Logistic Regression (16 features)",
        )
    ]

    experimental_models = fit_experimental_models(X_17, y_clean, parameters)
    for model_name, pipeline in experimental_models.items():
        profile_results.append(
            predict_grid(
                pipeline,
                grid,
                X_17.columns.tolist(),
                f"Experimental {model_name} (17 features with BMI)",
            )
        )
    profile_details = pd.concat(profile_results, ignore_index=True)
    profile_summary = summarize_profile_consistency(profile_details)

    target_case = profile_details[
        profile_details["Height"].eq(1.98)
        & profile_details["Weight"].eq(130.0)
    ].copy()

    protocol = pd.DataFrame(
        [
            {
                "Original Rows": len(X_original),
                "Clean Rows": len(X_clean),
                "Duplicates Removed": len(X_original) - len(X_clean),
                "Feature Count": X_17.shape[1],
                "Derived Feature": "BMI = Weight / Height^2",
                "Outer CV": f"{OUTER_SPLITS}-fold StratifiedGroupKFold",
                "Inner CV": f"{INNER_SPLITS}-fold StratifiedGroupKFold",
                "Search Iterations Per Model Per Fold": str(SEARCH_ITERATIONS),
                "Refit Metric": "Macro F1",
                "Duplicate Partition Unchanged By BMI": duplicate_partition_unchanged,
                "Grouping Features": "Original 16 features; paired group/fold basis",
                "Scientific Warning": (
                    "BMI is derived directly from Height and Weight and closely defines the target; "
                    "performance gains do not establish clinical validity."
                ),
            }
        ]
    )

    save_csv(cleaning_audit, "bmi_cleaning_audit.csv")
    save_csv(protocol, "bmi_experiment_protocol.csv")
    save_csv(distribution, "bmi_class_distributions.csv")
    save_csv(folds, "bmi_nested_fold_metrics.csv")
    save_csv(summary_17, "bmi_nested_summary.csv")
    save_csv(parameters, "bmi_nested_best_parameters.csv")
    save_csv(overlaps, "bmi_nested_group_overlap_checks.csv")
    save_csv(confusion, "bmi_nested_confusion_matrices.csv")
    save_csv(comparison, "bmi_16_vs_17_comparison.csv")
    save_csv(profile_details, "bmi_profile_consistency_details.csv")
    save_csv(profile_summary, "bmi_profile_consistency_summary.csv")
    save_csv(target_case, "bmi_198cm_130kg_case.csv")

    artifact_hash_after = sha256(ARTIFACT_PATH)
    if artifact_hash_after != artifact_hash_before:
        raise RuntimeError("Nihai model artifact'ının SHA-256 değeri değişti.")

    print("BKİ özellik deneyi tamamlandı.")
    print(f"Temiz kayıt: {len(X_clean)}; özellik: {X_17.shape[1]}")
    print(f"Artifact SHA-256 değişmedi: {artifact_hash_after}")
    print("\n17 özellikli nested CV özeti:")
    print(summary_17.to_string(index=False))
    print("\n16 ve 17 özellik karşılaştırması:")
    print(comparison.to_string(index=False))
    print("\n1,98 m / 130 kg hedef vaka:")
    print(target_case.to_string(index=False))
    print("\nBKİ referans uyumu sınıflandırma doğruluğu değildir.")
    print(f"Sonuç klasörü: {RESULTS_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
