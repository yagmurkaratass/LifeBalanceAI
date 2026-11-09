"""Temel modelleri yalnızca eğitim verisinde 5 katlı çapraz doğrulamayla değerlendirir."""

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline

try:
    from .data_loader import load_dataset
    from .preprocessing import build_preprocessor
    from .train import RANDOM_STATE, build_models, split_dataset
except ImportError:
    from data_loader import load_dataset
    from preprocessing import build_preprocessor
    from train import RANDOM_STATE, build_models, split_dataset


N_SPLITS = 5
SCORING = {
    "accuracy": "accuracy",
    "macro_f1": "f1_macro",
}


def run_cross_validation_experiment(
    experiment_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> pd.DataFrame:
    """Modelleri aynı stratified fold'larda değerlendirip özet sonuçları döndürür."""
    cross_validator = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    summary_rows: list[dict[str, str | float]] = []

    print(f"\n{'=' * 88}")
    print(experiment_name)
    print(f"Çapraz doğrulama verisi: {len(X_train)} eğitim satırı")
    print(f"Giriş özelliği sayısı: {X_train.shape[1]}")
    print(f"{'=' * 88}")

    for model_name, model_factory in build_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("classifier", model_factory()),
            ]
        )
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cross_validator,
            scoring=SCORING,
            return_train_score=False,
            error_score="raise",
        )
        accuracy_scores = scores["test_accuracy"]
        macro_f1_scores = scores["test_macro_f1"]

        fold_results = pd.DataFrame(
            {
                "Fold": np.arange(1, N_SPLITS + 1),
                "Accuracy": accuracy_scores,
                "Macro F1": macro_f1_scores,
            }
        ).set_index("Fold")
        print(f"\n{model_name} - Fold sonuçları")
        print(fold_results.to_string(float_format=lambda value: f"{value:.4f}"))

        summary_rows.append(
            {
                "Deney": experiment_name,
                "Model": model_name,
                "Ortalama Accuracy": accuracy_scores.mean(),
                "Accuracy Std": accuracy_scores.std(),
                "Ortalama Macro F1": macro_f1_scores.mean(),
                "Macro F1 Std": macro_f1_scores.std(),
            }
        )

    summary = pd.DataFrame(summary_rows)
    print("\nDeney özeti")
    print(
        summary.drop(columns="Deney")
        .set_index("Model")
        .to_string(float_format=lambda value: f"{value:.4f}")
    )
    return summary


def print_experiment_differences(combined_results: pd.DataFrame) -> None:
    """Boy ve kilo çıkarılmasının ortalama sonuçlara etkisini gösterir."""
    indexed = combined_results.set_index(["Deney", "Model"])
    experiment_a = "Deney A - Boy ve kilo dahil"
    experiment_b = "Deney B - Boy ve kilo hariç"

    print(f"\n{'=' * 88}")
    print("DENEYLER ARASI ORTALAMA FARKLAR (A - B)")
    print(f"{'=' * 88}")
    for model_name in build_models():
        accuracy_difference = (
            indexed.loc[(experiment_a, model_name), "Ortalama Accuracy"]
            - indexed.loc[(experiment_b, model_name), "Ortalama Accuracy"]
        )
        f1_difference = (
            indexed.loc[(experiment_a, model_name), "Ortalama Macro F1"]
            - indexed.loc[(experiment_b, model_name), "Ortalama Macro F1"]
        )
        difference_note = "belirgin fark" if max(
            abs(accuracy_difference), abs(f1_difference)
        ) >= 0.05 else "sınırlı fark"
        print(
            f"{model_name}: Accuracy {accuracy_difference:+.4f}, "
            f"Macro F1 {f1_difference:+.4f} ({difference_note})"
        )


def main() -> None:
    """Aynı eğitim bölümünde iki 5-fold deneyi çalıştırır."""
    X, targets = load_dataset()
    y = targets.squeeze(axis="columns")
    X_train, X_test, y_train, _ = split_dataset(X, y)

    print("Stratified %80/%20 ayrım tamamlandı (random_state=42).")
    print(f"Çapraz doğrulamada kullanılan eğitim satırı: {len(X_train)}")
    print(f"Ayrı tutulan ve kullanılmayan test satırı: {len(X_test)}")

    experiment_a = run_cross_validation_experiment(
        "Deney A - Boy ve kilo dahil",
        X_train,
        y_train,
    )
    experiment_b = run_cross_validation_experiment(
        "Deney B - Boy ve kilo hariç",
        X_train.drop(columns=["Height", "Weight"]),
        y_train,
    )
    combined_results = pd.concat([experiment_a, experiment_b], ignore_index=True)

    print(f"\n{'=' * 88}")
    print("TÜM ÇAPRAZ DOĞRULAMA SONUÇLARI")
    print(f"{'=' * 88}")
    print(
        combined_results.set_index(["Deney", "Model"]).to_string(
            float_format=lambda value: f"{value:.4f}"
        )
    )
    print_experiment_differences(combined_results)
    print("\nNot: Ayrı tutulan %20 test kümesi hiçbir fold'a dahil edilmedi.")
    print("Artifact yeniden eğitilmedi veya değiştirilmedi.")


if __name__ == "__main__":
    main()
