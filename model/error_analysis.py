"""Optimize modeller için eğitim verisi üzerinde out-of-fold hata analizi yapar."""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline

try:
    from .cross_validation import N_SPLITS
    from .data_loader import load_dataset
    from .preprocessing import build_preprocessor
    from .train import RANDOM_STATE, build_models, split_dataset
except ImportError:
    from cross_validation import N_SPLITS
    from data_loader import load_dataset
    from preprocessing import build_preprocessor
    from train import RANDOM_STATE, build_models, split_dataset


EXPERIMENT_A = "Deney A - Boy ve kilo dahil"
EXPERIMENT_B = "Deney B - Boy ve kilo hariç"

BEST_PARAMETERS: dict[str, dict[str, dict[str, Any]]] = {
    EXPERIMENT_A: {
        "Logistic Regression": {
            "C": 100.0,
            "class_weight": None,
        },
        "Decision Tree": {
            "criterion": "log_loss",
            "max_depth": 10,
            "min_samples_split": 10,
            "min_samples_leaf": 1,
        },
        "Random Forest": {
            "n_estimators": 300,
            "max_depth": 30,
            "min_samples_split": 5,
            "min_samples_leaf": 2,
            "max_features": None,
            "class_weight": "balanced",
        },
    },
    EXPERIMENT_B: {
        "Logistic Regression": {
            "C": 100.0,
            "class_weight": "balanced",
        },
        "Decision Tree": {
            "criterion": "log_loss",
            "max_depth": 20,
            "min_samples_split": 10,
            "min_samples_leaf": 1,
        },
        "Random Forest": {
            "n_estimators": 300,
            "max_depth": 30,
            "min_samples_split": 2,
            "min_samples_leaf": 2,
            "max_features": "log2",
            "class_weight": None,
        },
    },
}


def build_optimized_models(experiment_name: str) -> dict[str, Any]:
    """Temel modelleri Görev 7'de seçilen parametrelerle yapılandırır."""
    models = {
        model_name: model_factory()
        for model_name, model_factory in build_models().items()
    }
    for model_name, parameters in BEST_PARAMETERS[experiment_name].items():
        models[model_name].set_params(**parameters)
    return models


def get_confusion_details(
    matrix: np.ndarray,
    class_labels: list[str],
) -> tuple[list[tuple[str, str, int]], list[tuple[str, str, int]]]:
    """Yönlü hata türlerini ve iki yönü birleştirilmiş sınıf çiftlerini sıralar."""
    directed_errors: list[tuple[str, str, int]] = []
    paired_errors: list[tuple[str, str, int]] = []

    for actual_index, actual_label in enumerate(class_labels):
        for predicted_index, predicted_label in enumerate(class_labels):
            if actual_index == predicted_index:
                continue
            count = int(matrix[actual_index, predicted_index])
            if count:
                directed_errors.append((actual_label, predicted_label, count))

    for first_index, first_label in enumerate(class_labels):
        for second_index in range(first_index + 1, len(class_labels)):
            second_label = class_labels[second_index]
            count = int(
                matrix[first_index, second_index]
                + matrix[second_index, first_index]
            )
            if count:
                paired_errors.append((first_label, second_label, count))

    directed_errors.sort(key=lambda item: (-item[2], item[0], item[1]))
    paired_errors.sort(key=lambda item: (-item[2], item[0], item[1]))
    return directed_errors, paired_errors


def analyze_experiment(
    experiment_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    class_labels: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Bir deneyde üç modelin OOF tahminlerini ve hata dökümlerini üretir."""
    cross_validator = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    summary_rows: list[dict[str, Any]] = []
    class_rows: list[dict[str, Any]] = []

    print(f"\n{'=' * 110}")
    print(experiment_name)
    print(f"OOF analiz verisi: {len(X_train)} eğitim satırı")
    print(f"Giriş özelliği sayısı: {X_train.shape[1]}")
    print("Bağımsız test kümesi bu fonksiyona verilmedi.")
    print(f"{'=' * 110}")

    for model_name, classifier in build_optimized_models(experiment_name).items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("classifier", classifier),
            ]
        )
        predictions = cross_val_predict(
            pipeline,
            X_train,
            y_train,
            cv=cross_validator,
            method="predict",
            n_jobs=-1,
        )

        accuracy = accuracy_score(y_train, predictions)
        macro_f1 = f1_score(y_train, predictions, average="macro")
        matrix = confusion_matrix(y_train, predictions, labels=class_labels)
        error_count = int((predictions != y_train.to_numpy()).sum())
        report = classification_report(
            y_train,
            predictions,
            labels=class_labels,
            output_dict=True,
            zero_division=0,
        )
        directed_errors, paired_errors = get_confusion_details(matrix, class_labels)

        summary_rows.append(
            {
                "Deney": experiment_name,
                "Model": model_name,
                "Accuracy": accuracy,
                "Macro F1": macro_f1,
                "Hatalı Tahmin": error_count,
                "Hata Oranı": error_count / len(y_train),
            }
        )
        for class_label in class_labels:
            class_metrics = report[class_label]
            class_rows.append(
                {
                    "Deney": experiment_name,
                    "Model": model_name,
                    "Sınıf": class_label,
                    "Precision": class_metrics["precision"],
                    "Recall": class_metrics["recall"],
                    "F1": class_metrics["f1-score"],
                    "Support": int(class_metrics["support"]),
                }
            )

        matrix_frame = pd.DataFrame(
            matrix,
            index=[f"Gerçek: {label}" for label in class_labels],
            columns=[f"Tahmin: {label}" for label in class_labels],
        )
        class_report_frame = pd.DataFrame(
            [row for row in class_rows if row["Deney"] == experiment_name and row["Model"] == model_name]
        ).drop(columns=["Deney", "Model"]).set_index("Sınıf")

        print(f"\n{'-' * 110}")
        print(f"{model_name} | Accuracy={accuracy:.4f} | Macro F1={macro_f1:.4f}")
        print(f"Toplam hatalı tahmin: {error_count}/{len(y_train)}")
        print("\nConfusion Matrix")
        print(matrix_frame.to_string())
        print("\nSınıf bazlı classification report")
        print(class_report_frame.to_string(float_format=lambda value: f"{value:.4f}"))

        print("\nEn sık yönlü hata türleri")
        for actual_label, predicted_label, count in directed_errors[:5]:
            print(f"- {actual_label} -> {predicted_label}: {count}")

        print("En çok karıştırılan sınıf çiftleri (iki yön toplamı)")
        for first_label, second_label, count in paired_errors[:5]:
            print(f"- {first_label} <-> {second_label}: {count}")

    return pd.DataFrame(summary_rows), pd.DataFrame(class_rows)


def print_comparisons(
    summaries: pd.DataFrame,
    class_results: pd.DataFrame,
) -> None:
    """Genel ve sınıf bazlı model karşılaştırmalarını terminale yazar."""
    print(f"\n{'=' * 110}")
    print("GENEL OOF MODEL KARŞILAŞTIRMASI")
    print(f"{'=' * 110}")
    print(
        summaries.set_index(["Deney", "Model"]).to_string(
            float_format=lambda value: f"{value:.4f}"
        )
    )

    for experiment_name in [EXPERIMENT_A, EXPERIMENT_B]:
        experiment_classes = class_results[class_results["Deney"] == experiment_name]
        f1_comparison = experiment_classes.pivot(
            index="Sınıf",
            columns="Model",
            values="F1",
        )
        print(f"\n{experiment_name} - Sınıf bazlı F1 karşılaştırması")
        print(f1_comparison.to_string(float_format=lambda value: f"{value:.4f}"))

        print("Model başına en düşük F1 sınıfı")
        for model_name in build_models():
            model_classes = experiment_classes[
                experiment_classes["Model"] == model_name
            ].sort_values("F1")
            weakest = model_classes.iloc[0]
            print(f"- {model_name}: {weakest['Sınıf']} (F1={weakest['F1']:.4f})")


def main() -> None:
    """İki deney için optimize modellerin OOF hata analizini çalıştırır."""
    X, targets = load_dataset()
    y = targets.squeeze(axis="columns")
    X_train, X_test, y_train, _ = split_dataset(X, y)
    class_labels = sorted(y_train.unique().tolist())

    print("Stratified %80/%20 ayrım tamamlandı (random_state=42).")
    print(f"OOF analizinde kullanılan eğitim satırı: {len(X_train)}")
    print(f"Ayrı tutulan ve kullanılmayan test satırı: {len(X_test)}")
    print("Görev 7 hiperparametreleri aynı eğitim verisi üzerinde seçilmiştir.")
    print("Bu nedenle sonuçlar bağımsız performans kanıtı değildir.")

    summary_a, classes_a = analyze_experiment(
        EXPERIMENT_A,
        X_train,
        y_train,
        class_labels,
    )
    summary_b, classes_b = analyze_experiment(
        EXPERIMENT_B,
        X_train.drop(columns=["Height", "Weight"]),
        y_train,
        class_labels,
    )
    summaries = pd.concat([summary_a, summary_b], ignore_index=True)
    class_results = pd.concat([classes_a, classes_b], ignore_index=True)
    print_comparisons(summaries, class_results)

    print("\n423 kayıtlık test kümesi hata analizinde kullanılmadı.")
    print("Yeni hiperparametre araması yapılmadı.")
    print("Hiçbir model artifact'ı kaydedilmedi veya değiştirilmedi.")


if __name__ == "__main__":
    main()
