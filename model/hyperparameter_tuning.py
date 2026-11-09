"""Temel modelleri yalnızca eğitim verisinde hiperparametre optimizasyonuyla değerlendirir."""

from time import perf_counter
from typing import Any

import pandas as pd
from sklearn.model_selection import (
    ParameterGrid,
    RandomizedSearchCV,
    StratifiedKFold,
)
from sklearn.pipeline import Pipeline

try:
    from .cross_validation import N_SPLITS, SCORING
    from .data_loader import load_dataset
    from .preprocessing import build_preprocessor
    from .train import RANDOM_STATE, build_models, split_dataset
except ImportError:
    from cross_validation import N_SPLITS, SCORING
    from data_loader import load_dataset
    from preprocessing import build_preprocessor
    from train import RANDOM_STATE, build_models, split_dataset


BASELINE_RESULTS = {
    "Deney A - Boy ve kilo dahil": {
        "Logistic Regression": {"accuracy": 0.8726, "macro_f1": 0.8679},
        "Decision Tree": {"accuracy": 0.9248, "macro_f1": 0.9224},
        "Random Forest": {"accuracy": 0.9319, "macro_f1": 0.9304},
    },
    "Deney B - Boy ve kilo hariç": {
        "Logistic Regression": {"accuracy": 0.5990, "macro_f1": 0.5737},
        "Decision Tree": {"accuracy": 0.7228, "macro_f1": 0.7167},
        "Random Forest": {"accuracy": 0.8407, "macro_f1": 0.8370},
    },
}

SEARCH_CONFIGS: dict[str, dict[str, Any]] = {
    "Logistic Regression": {
        "n_iter": 8,
        "parameters": {
            "classifier__C": [0.01, 0.1, 1.0, 10.0, 100.0],
            "classifier__class_weight": [None, "balanced"],
        },
    },
    "Decision Tree": {
        "n_iter": 12,
        "parameters": {
            "classifier__criterion": ["gini", "entropy", "log_loss"],
            "classifier__max_depth": [None, 5, 10, 15, 20],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
        },
    },
    "Random Forest": {
        "n_iter": 12,
        "parameters": {
            "classifier__n_estimators": [100, 200, 300],
            "classifier__max_depth": [None, 10, 20, 30],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4],
            "classifier__max_features": ["sqrt", "log2", None],
            "classifier__class_weight": [None, "balanced"],
        },
    },
}


def clean_parameter_names(parameters: dict[str, Any]) -> dict[str, Any]:
    """Terminal çıktısında Pipeline önekini kaldırır."""
    return {
        name.removeprefix("classifier__"): value
        for name, value in parameters.items()
    }


def tune_experiment(
    experiment_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """Bir deneyde üç modeli aynı CV düzeniyle optimize eder."""
    cross_validator = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    result_rows: list[dict[str, Any]] = []

    print(f"\n{'=' * 96}")
    print(experiment_name)
    print(f"Optimizasyon verisi: {len(X_train)} eğitim satırı")
    print(f"Giriş özelliği sayısı: {X_train.shape[1]}")
    print(f"Ayrı test kümesi bu fonksiyona verilmedi.")
    print(f"{'=' * 96}")

    for model_name, model_factory in build_models().items():
        config = SEARCH_CONFIGS[model_name]
        parameter_space = config["parameters"]
        candidate_count = config["n_iter"]
        total_space_size = len(ParameterGrid(parameter_space))
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("classifier", model_factory()),
            ]
        )
        search = RandomizedSearchCV(
            estimator=pipeline,
            param_distributions=parameter_space,
            n_iter=candidate_count,
            scoring=SCORING,
            refit="macro_f1",
            cv=cross_validator,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            return_train_score=False,
            error_score="raise",
        )

        started_at = perf_counter()
        search.fit(X_train, y_train)
        elapsed_seconds = perf_counter() - started_at

        best_index = search.best_index_
        best_accuracy = search.cv_results_["mean_test_accuracy"][best_index]
        best_macro_f1 = search.cv_results_["mean_test_macro_f1"][best_index]
        baseline = BASELINE_RESULTS[experiment_name][model_name]
        cleaned_parameters = clean_parameter_names(search.best_params_)

        result_rows.append(
            {
                "Deney": experiment_name,
                "Model": model_name,
                "Denenen Aday": candidate_count,
                "Uzay Boyutu": total_space_size,
                "En İyi CV Accuracy": best_accuracy,
                "En İyi CV Macro F1": best_macro_f1,
                "Accuracy Farkı": best_accuracy - baseline["accuracy"],
                "Macro F1 Farkı": best_macro_f1 - baseline["macro_f1"],
                "Süre (sn)": elapsed_seconds,
                "En İyi Parametreler": cleaned_parameters,
            }
        )

        print(f"\n{model_name}")
        print(f"Arama uzayı: {total_space_size} kombinasyon")
        print(f"Denenen aday: {candidate_count} ({candidate_count * N_SPLITS} fit)")
        print(f"En iyi parametreler: {cleaned_parameters}")
        print(f"En iyi ortalama CV Macro F1: {best_macro_f1:.4f}")
        print(f"Aynı adayın ortalama CV Accuracy: {best_accuracy:.4f}")
        print(
            f"Görev 6 farkı: Accuracy {best_accuracy - baseline['accuracy']:+.4f}, "
            f"Macro F1 {best_macro_f1 - baseline['macro_f1']:+.4f}"
        )
        print(f"Arama süresi: {elapsed_seconds:.2f} saniye")

    return pd.DataFrame(result_rows)


def print_combined_summary(results: pd.DataFrame) -> None:
    """İki deneyin optimize edilmiş CV sonuçlarını birlikte gösterir."""
    display_columns = [
        "Deney",
        "Model",
        "Denenen Aday",
        "En İyi CV Accuracy",
        "En İyi CV Macro F1",
        "Accuracy Farkı",
        "Macro F1 Farkı",
        "Süre (sn)",
    ]
    print(f"\n{'=' * 110}")
    print("OPTİMİZASYON ÖZETİ - YALNIZCA EĞİTİM VERİSİ CV SONUÇLARI")
    print(f"{'=' * 110}")
    print(
        results[display_columns]
        .set_index(["Deney", "Model"])
        .to_string(float_format=lambda value: f"{value:.4f}")
    )


def main() -> None:
    """Boy/kilo dahil ve hariç iki optimizasyon deneyini çalıştırır."""
    total_started_at = perf_counter()
    X, targets = load_dataset()
    y = targets.squeeze(axis="columns")
    X_train, X_test, y_train, _ = split_dataset(X, y)

    print("Stratified %80/%20 ayrım tamamlandı (random_state=42).")
    print(f"Optimizasyonda kullanılan eğitim satırı: {len(X_train)}")
    print(f"Ayrı tutulan ve kullanılmayan test satırı: {len(X_test)}")
    print("Refit ölçütü: Macro F1")

    experiment_a = tune_experiment(
        "Deney A - Boy ve kilo dahil",
        X_train,
        y_train,
    )
    experiment_b = tune_experiment(
        "Deney B - Boy ve kilo hariç",
        X_train.drop(columns=["Height", "Weight"]),
        y_train,
    )
    combined_results = pd.concat([experiment_a, experiment_b], ignore_index=True)
    print_combined_summary(combined_results)

    total_elapsed_seconds = perf_counter() - total_started_at
    print(f"\nToplam çalışma süresi: {total_elapsed_seconds:.2f} saniye")
    print("423 kayıtlık test kümesi optimizasyon veya model seçimi için kullanılmadı.")
    print("Hiçbir model artifact'ı kaydedilmedi veya değiştirilmedi.")


if __name__ == "__main__":
    main()
