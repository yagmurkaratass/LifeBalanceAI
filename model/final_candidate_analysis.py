"""Görev 17: BKİ'li Random Forest ve Decision Tree nihai aday analizi.

Modeller dışarıdan mevcut 16 özelliği alır; BKİ Pipeline içinde otomatik hesaplanır.
Hiçbir artifact kaydedilmez ve uygulama dosyaları değiştirilmez. BKİ referans uyumu
sınıflandırma doğruluğu veya klinik geçerlilik olarak yorumlanmaz.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from .bmi_feature_experiment import (
        BMI_FEATURE,
        EXPERIMENT_17,
        LIFESTYLE_PROFILES,
        PROFILE_HEIGHTS,
        PROFILE_WEIGHTS,
        add_bmi,
        bmi_reference,
        build_profile_grid,
        choose_representative_params,
        prediction_matches_reference,
    )
    from .data_loader import load_dataset
    from .final_evaluation import MANUAL_PROFILE, MANUAL_WEIGHTS
    from .feature_engineering import BMIAdder
    from .predict import ARTIFACT_PATH
    from .preprocessing import build_preprocessor
    from .robust_evaluation import clean_exact_duplicates
    from .train import build_models
except ImportError:
    from bmi_feature_experiment import (
        BMI_FEATURE,
        EXPERIMENT_17,
        LIFESTYLE_PROFILES,
        PROFILE_HEIGHTS,
        PROFILE_WEIGHTS,
        add_bmi,
        bmi_reference,
        build_profile_grid,
        choose_representative_params,
        prediction_matches_reference,
    )
    from data_loader import load_dataset
    from final_evaluation import MANUAL_PROFILE, MANUAL_WEIGHTS
    from feature_engineering import BMIAdder
    from predict import ARTIFACT_PATH
    from preprocessing import build_preprocessor
    from robust_evaluation import clean_exact_duplicates
    from train import build_models


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parent
BMI_RESULTS_DIR = MODEL_DIR / "bmi_experiment_results"
RESULTS_DIR = MODEL_DIR / "task17_results"
PARAMETERS_PATH = BMI_RESULTS_DIR / "bmi_nested_best_parameters.csv"
COMPARISON_PATH = BMI_RESULTS_DIR / "bmi_16_vs_17_comparison.csv"

CANDIDATE_MODELS = ["Random Forest", "Decision Tree"]
NUMERIC_SUPPORT_FEATURES = [
    "Age",
    "Height",
    "Weight",
    "FCVC",
    "NCP",
    "CH2O",
    "FAF",
    "TUE",
    BMI_FEATURE,
]
CATEGORICAL_FEATURES = [
    "Gender",
    "family_history_with_overweight",
    "FAVC",
    "CAEC",
    "SMOKE",
    "SCC",
    "CALC",
    "MTRANS",
]
CLASS_ORDER = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]
CLASS_RANK = {name: rank for rank, name in enumerate(CLASS_ORDER)}


def sha256(path: Path) -> str:
    """Dosyanın SHA-256 özetini döndürür."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_csv(frame: pd.DataFrame, filename: str) -> None:
    """Görev 17 rapor tablosunu ayrı klasöre kaydeder."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(RESULTS_DIR / filename, index=False, encoding="utf-8-sig")


def build_candidate_pipeline(
    model_name: str,
    X_16: pd.DataFrame,
    parameters: pd.DataFrame,
) -> tuple[Pipeline, dict[str, Any]]:
    """16 giriş alıp BKİ'yi içeride üreten deneysel aday Pipeline'ı kurar."""
    X_17_reference = add_bmi(X_16)
    selected = choose_representative_params(parameters, EXPERIMENT_17, model_name)
    classifier = build_models()[model_name]()
    classifier.set_params(**selected)
    pipeline = Pipeline(
        [
            ("bmi_feature", BMIAdder()),
            ("preprocessor", build_preprocessor(X_17_reference)),
            ("classifier", classifier),
        ]
    )
    return pipeline, selected


def compatible_ranks(compatible_classes: str) -> list[int]:
    """BKİ referansının kabul ettiği veri seti sınıflarının ordinal sıralarını verir."""
    return [CLASS_RANK[name] for name in compatible_classes.split("|")]


def class_step_deviation(prediction: str, compatible_classes: str) -> int:
    """Tahminin en yakın BKİ referans sınıfına ordinal adım uzaklığını hesaplar."""
    prediction_rank = CLASS_RANK[prediction]
    ranks = compatible_ranks(compatible_classes)
    return min(abs(prediction_rank - rank) for rank in ranks)


def build_support_models(
    X_17: pd.DataFrame,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Eğitim dağılımına uzaklığı sayısal komşuluklarla ölçen modelleri kurar."""
    specifications = {
        "Full Numeric": NUMERIC_SUPPORT_FEATURES,
        "Height Weight": ["Height", "Weight"],
    }
    support_models: dict[str, Any] = {}
    threshold_rows: list[dict[str, Any]] = []
    for name, features in specifications.items():
        scaler = StandardScaler().fit(X_17[features])
        scaled = scaler.transform(X_17[features])
        neighbors = NearestNeighbors(n_neighbors=2).fit(scaled)
        training_distances = neighbors.kneighbors(scaled)[0][:, 1]
        q95 = float(np.quantile(training_distances, 0.95))
        q99 = float(np.quantile(training_distances, 0.99))
        support_models[name] = {
            "features": features,
            "scaler": scaler,
            "neighbors": NearestNeighbors(n_neighbors=1).fit(scaled),
            "q95": q95,
            "q99": q99,
        }
        threshold_rows.append(
            {
                "Support Space": name,
                "Features": " | ".join(features),
                "Training Leave-One-Out Distance Q95": q95,
                "Training Leave-One-Out Distance Q99": q99,
                "Interpretation": "Heuristic empirical support diagnostic; not a probability",
            }
        )
    return support_models, pd.DataFrame(threshold_rows)


def add_support_diagnostics(
    profiles: pd.DataFrame,
    X_17: pd.DataFrame,
    support_models: dict[str, Any],
) -> pd.DataFrame:
    """Profil kombinasyonlarını eğitim dağılımına yakınlık açısından işaretler."""
    result = profiles.copy()
    for name, support in support_models.items():
        values = support["scaler"].transform(result[support["features"]])
        distances = support["neighbors"].kneighbors(values)[0][:, 0]
        prefix = name.replace(" ", "_")
        result[f"{prefix}_Nearest_Distance"] = distances
        result[f"{prefix}_Above_Q95"] = distances > support["q95"]
        result[f"{prefix}_Above_Q99"] = distances > support["q99"]

    bmi_min = float(X_17[BMI_FEATURE].min())
    bmi_max = float(X_17[BMI_FEATURE].max())
    result["Within Clean Training BMI Range"] = result[BMI_FEATURE].between(
        bmi_min,
        bmi_max,
    )

    category_counts = (
        X_17.groupby(CATEGORICAL_FEATURES, dropna=False)
        .size()
        .rename("Exact Categorical Profile Training Count")
        .reset_index()
    )
    result = result.merge(category_counts, on=CATEGORICAL_FEATURES, how="left")
    result["Exact Categorical Profile Training Count"] = (
        result["Exact Categorical Profile Training Count"].fillna(0).astype(int)
    )

    far = (
        result["Full_Numeric_Above_Q99"]
        | result["Height_Weight_Above_Q99"]
        | ~result["Within Clean Training BMI Range"]
    )
    unusual = result["Full_Numeric_Above_Q95"] | result["Height_Weight_Above_Q95"]
    result["Support Status"] = np.select(
        [far, unusual],
        ["Far from training distribution", "Unusual combination"],
        default="Within empirical support",
    )
    return result


def build_manual_profiles(X_16: pd.DataFrame) -> pd.DataFrame:
    """Önceki ağırlık serisini ve bildirilen 1,98 m / 130 kg vakalarını birleştirir."""
    rows: list[dict[str, Any]] = []
    for weight in [*MANUAL_WEIGHTS, 30.0]:
        profile = {**MANUAL_PROFILE, "Weight": float(weight)}
        bmi = profile["Weight"] / profile["Height"] ** 2
        reference, compatible = bmi_reference(bmi)
        rows.append(
            {
                "Manual Case": f"Historical 1.70m / {weight:g}kg",
                "Lifestyle Profile": "Uç profil geçmişi",
                **profile,
                BMI_FEATURE: bmi,
                "BMI Reference": reference,
                "BMI Compatible Classes": compatible,
                "Current Input Contract Status": (
                    "Accepted"
                    if X_16["Weight"].min() <= weight <= X_16["Weight"].max()
                    else "Rejected: outside clean training Weight range"
                ),
            }
        )

    for lifestyle_name, lifestyle in LIFESTYLE_PROFILES.items():
        bmi = 130.0 / 1.98**2
        reference, compatible = bmi_reference(bmi)
        rows.append(
            {
                "Manual Case": "Reported 1.98m / 130kg",
                "Lifestyle Profile": lifestyle_name,
                **lifestyle,
                "Height": 1.98,
                "Weight": 130.0,
                BMI_FEATURE: bmi,
                "BMI Reference": reference,
                "BMI Compatible Classes": compatible,
                "Current Input Contract Status": "Accepted",
            }
        )
    return pd.DataFrame(rows)


def predict_profiles(
    profiles: pd.DataFrame,
    X_16_columns: list[str],
    fitted_models: dict[str, Pipeline],
) -> pd.DataFrame:
    """İki adayın tahmin, güven ve BKİ referans sapmalarını uzun biçimde üretir."""
    rows: list[pd.DataFrame] = []
    for model_name, pipeline in fitted_models.items():
        predictions = pipeline.predict(profiles[X_16_columns])
        probabilities = pipeline.predict_proba(profiles[X_16_columns])
        model_result = profiles.copy()
        model_result.insert(0, "Model", model_name)
        model_result["Prediction"] = predictions
        model_result["Prediction Probability"] = probabilities.max(axis=1)
        sorted_probabilities = np.sort(probabilities, axis=1)
        model_result["Probability Margin"] = (
            sorted_probabilities[:, -1] - sorted_probabilities[:, -2]
        )
        model_result["BMI Reference Consistent"] = [
            prediction_matches_reference(str(prediction), compatible)
            for prediction, compatible in zip(
                predictions,
                model_result["BMI Compatible Classes"],
            )
        ]
        model_result["Class Step Deviation"] = [
            class_step_deviation(str(prediction), compatible)
            for prediction, compatible in zip(
                predictions,
                model_result["BMI Compatible Classes"],
            )
        ]
        model_result["Large Class Deviation"] = (
            model_result["Class Step Deviation"] >= 2
        )
        rows.append(model_result)
    return pd.concat(rows, ignore_index=True)


def summarize_profiles(details: pd.DataFrame) -> pd.DataFrame:
    """Aday davranışını destek kapsamı ve model bazında özetler."""
    rows: list[dict[str, Any]] = []
    scopes = {
        "All profiles": details,
        "Within empirical support": details[
            details["Support Status"].eq("Within empirical support")
        ],
        "Unusual or far": details[
            ~details["Support Status"].eq("Within empirical support")
        ],
    }
    for scope_name, scope in scopes.items():
        for model_name, group in scope.groupby("Model", sort=False):
            rows.append(
                {
                    "Scope": scope_name,
                    "Model": model_name,
                    "Profiles": len(group),
                    "BMI Reference Consistent": int(group["BMI Reference Consistent"].sum()),
                    "BMI Reference Consistency Rate": group[
                        "BMI Reference Consistent"
                    ].mean(),
                    "Large Class Deviations": int(group["Large Class Deviation"].sum()),
                    "Large Class Deviation Rate": group["Large Class Deviation"].mean(),
                    "Mean Prediction Probability": group["Prediction Probability"].mean(),
                    "Mean Probability Margin": group["Probability Margin"].mean(),
                    "Interpretation": (
                        "Behavioral diagnostic only; not classification accuracy or clinical validity"
                    ),
                }
            )
    return pd.DataFrame(rows)


def build_nested_comparison() -> pd.DataFrame:
    """Yalnızca iki nihai adayın 16/17 özellik nested CV sonuçlarını çıkarır."""
    comparison = pd.read_csv(COMPARISON_PATH)
    return comparison[comparison["Model"].isin(CANDIDATE_MODELS)].copy()


def main() -> None:
    """İki adayı değerlendirir, rapor tablolarını kaydeder ve artifact bütünlüğünü korur."""
    protected_paths = [
        ARTIFACT_PATH,
        MODEL_DIR / "artifacts" / "random_forest_pipeline.joblib",
        MODEL_DIR / "predict.py",
        PROJECT_ROOT / "app" / "app.py",
    ]
    protected_hashes_before = {path: sha256(path) for path in protected_paths}

    X_original, targets = load_dataset()
    y_original = targets.squeeze(axis="columns")
    X_clean, y_clean, _ = clean_exact_duplicates(X_original, y_original)
    X_17 = add_bmi(X_clean)
    parameters = pd.read_csv(PARAMETERS_PATH)

    fitted_models: dict[str, Pipeline] = {}
    parameter_rows: list[dict[str, Any]] = []
    for model_name in CANDIDATE_MODELS:
        pipeline, selected = build_candidate_pipeline(model_name, X_clean, parameters)
        pipeline.fit(X_clean, y_clean)
        transformed = pipeline.named_steps["bmi_feature"].transform(X_clean.iloc[[0]])
        expected_bmi = X_clean.iloc[0]["Weight"] / X_clean.iloc[0]["Height"] ** 2
        if not np.isclose(transformed.iloc[0][BMI_FEATURE], expected_bmi):
            raise RuntimeError("Pipeline içi BKİ hesaplaması doğrulanamadı.")
        fitted_models[model_name] = pipeline
        parameter_rows.append(
            {
                "Model": model_name,
                "External User Inputs": X_clean.shape[1],
                "Internal Model Features": X_17.shape[1],
                "BMI Calculation": "Weight / Height^2 inside Pipeline",
                "Representative Parameters": str(selected),
                "Artifact Saved": False,
            }
        )

    support_models, support_thresholds = build_support_models(X_17)
    systematic = build_profile_grid()
    systematic = add_support_diagnostics(systematic, X_17, support_models)
    systematic_details = predict_profiles(
        systematic,
        X_clean.columns.tolist(),
        fitted_models,
    )
    systematic_summary = summarize_profiles(systematic_details)

    manual = build_manual_profiles(X_clean)
    manual = add_support_diagnostics(manual, X_17, support_models)
    manual_details = predict_profiles(
        manual,
        X_clean.columns.tolist(),
        fitted_models,
    )

    large_deviations = systematic_details[
        systematic_details["Large Class Deviation"]
    ].copy()
    model_wide = systematic_details.pivot_table(
        index=["Lifestyle Profile", "Height", "Weight", BMI_FEATURE],
        columns="Model",
        values="Prediction",
        aggfunc="first",
    ).reset_index()
    model_wide["Models Agree"] = (
        model_wide["Random Forest"] == model_wide["Decision Tree"]
    )

    nested_comparison = build_nested_comparison()
    recommendation = pd.DataFrame(
        [
            {
                "Priority Candidate": "Random Forest (17 internal features; BMI derived in Pipeline)",
                "External Input Contract": "Existing 16 user inputs",
                "Nested CV Accuracy": float(
                    nested_comparison.loc[
                        nested_comparison["Experiment"].eq(EXPERIMENT_17)
                        & nested_comparison["Model"].eq("Random Forest"),
                        "Mean Accuracy",
                    ].iloc[0]
                ),
                "Nested CV Macro F1": float(
                    nested_comparison.loc[
                        nested_comparison["Experiment"].eq(EXPERIMENT_17)
                        & nested_comparison["Model"].eq("Random Forest"),
                        "Mean Macro F1",
                    ].iloc[0]
                ),
                "Behavioral Caveat": (
                    "Decision Tree has higher BMI-reference agreement on the systematic grid; "
                    "agreement is not ground-truth accuracy."
                ),
                "Scientific Caveat": (
                    "BMI is derived from Height/Weight and closely defines the target; gains do "
                    "not establish external or clinical validity."
                ),
                "Integration Status": "Preparation only; no artifact or application change",
            }
        ]
    )

    save_csv(pd.DataFrame(parameter_rows), "task17_candidate_contracts.csv")
    save_csv(support_thresholds, "task17_support_thresholds.csv")
    save_csv(nested_comparison, "task17_nested_cv_comparison.csv")
    save_csv(systematic_details, "task17_profile_comparison_details.csv")
    save_csv(systematic_summary, "task17_profile_comparison_summary.csv")
    save_csv(large_deviations, "task17_large_class_deviations.csv")
    save_csv(model_wide, "task17_model_disagreements.csv")
    save_csv(manual_details, "task17_manual_examples.csv")
    save_csv(recommendation, "task17_final_candidate_recommendation.csv")

    protected_hashes_after = {path: sha256(path) for path in protected_paths}
    if protected_hashes_after != protected_hashes_before:
        raise RuntimeError("Korunan artifact, predict.py veya arayüz dosyası değişti.")

    print("Görev 17 aday model analizi tamamlandı.")
    print(f"Kullanıcı giriş sayısı: {X_clean.shape[1]}")
    print(f"Pipeline içi özellik sayısı: {X_17.shape[1]}")
    print("Artifact kaydedilmedi.")
    print("\nNested CV aday karşılaştırması:")
    print(nested_comparison.to_string(index=False))
    print("\n240 profil davranış özeti:")
    print(systematic_summary.to_string(index=False))
    print("\nÖnceki manuel örnekler:")
    print(
        manual_details[
            [
                "Model",
                "Manual Case",
                "Lifestyle Profile",
                "BMI",
                "BMI Reference",
                "Prediction",
                "Class Step Deviation",
                "Support Status",
            ]
        ].to_string(index=False)
    )
    print("\nBKİ referans uyumu gerçek sınıflandırma doğruluğu değildir.")
    print(f"Sonuç klasörü: {RESULTS_DIR.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
