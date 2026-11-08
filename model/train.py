"""LifeBalance AI temel sınıflandırma modellerini eğitir ve karşılaştırır."""

import argparse
from collections.abc import Callable
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

try:
    from .data_loader import load_dataset
    from .preprocessing import build_preprocessor
except ImportError:
    from data_loader import load_dataset
    from preprocessing import build_preprocessor


RANDOM_STATE = 42
TEST_SIZE = 0.2
ARTIFACT_PATH = (
    Path(__file__).resolve().parent / "artifacts" / "random_forest_pipeline.joblib"
)


def build_models() -> dict[str, Callable[[], ClassifierMixin]]:
    """Aynı ayarlarla yeniden üretilebilen temel sınıflandırıcıları döndürür."""
    return {
        "Logistic Regression": lambda: LogisticRegression(
            max_iter=2000,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": lambda: DecisionTreeClassifier(
            random_state=RANDOM_STATE,
        ),
        "Random Forest": lambda: RandomForestClassifier(
            n_estimators=100,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def split_dataset(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Veriyi tekrarlanabilir ve stratified şekilde eğitim/test olarak ayırır."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def build_candidate_pipeline(X_train: pd.DataFrame) -> Pipeline:
    """Tüm özellikleri kullanan, henüz fit edilmemiş Random Forest Pipeline'ı kurar."""
    pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(X_train)),
            ("classifier", build_models()["Random Forest"]()),
        ]
    )
    numeric_features = X_train.select_dtypes(include="number").columns.tolist()
    categorical_features = X_train.select_dtypes(exclude="number").columns.tolist()
    pipeline.model_metadata_ = {
        "candidate_status": "Uygulama entegrasyonu adayı; nihai bilimsel model değildir.",
        "feature_names": X_train.columns.tolist(),
        "numeric_features": numeric_features,
        "categorical_features": categorical_features,
        "categorical_options": {
            column: sorted(X_train[column].dropna().astype(str).unique().tolist())
            for column in categorical_features
        },
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "training_row_count": len(X_train),
    }
    return pipeline


def train_and_save_candidate_model(
    artifact_path: Path = ARTIFACT_PATH,
) -> Path:
    """Aday Pipeline'ı yalnızca eğitim verisinde fit eder, kaydeder ve doğrular."""
    X, targets = load_dataset()
    y = targets.squeeze(axis="columns")
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    pipeline = build_candidate_pipeline(X_train)
    pipeline.fit(X_train, y_train)
    predictions_before_save = pipeline.predict(X_test)

    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, artifact_path)

    loaded_pipeline = joblib.load(artifact_path)
    predictions_after_load = loaded_pipeline.predict(X_test)
    if predictions_before_save.tolist() != predictions_after_load.tolist():
        raise RuntimeError("Kaydetme ve yükleme sonrası tahminler tutarlı değil.")

    test_accuracy = accuracy_score(y_test, predictions_after_load)
    print("Random Forest uygulama entegrasyonu adayı kaydedildi.")
    print("Bu seçim nihai bilimsel model seçimi değildir.")
    print(f"Eğitim/Test satırı: {len(X_train)}/{len(X_test)}")
    print(f"Kullanılan giriş özelliği: {X_train.shape[1]}")
    print(f"Dokunulmamış test accuracy: {test_accuracy:.4f}")
    print(f"Tutarlılık kontrolü: {len(X_test)} tahminin tamamı aynı.")
    print(f"Artifact: {artifact_path}")
    return artifact_path


def run_experiment(
    experiment_name: str,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    class_labels: list[str],
) -> pd.DataFrame:
    """Modelleri aynı ayrımda eğitir, metrikleri ve karmaşıklık matrislerini gösterir."""
    results: list[dict[str, str | float]] = []

    print(f"\n{'=' * 80}")
    print(experiment_name)
    print(f"Giriş özelliği sayısı: {X_train.shape[1]}")
    print(f"Eğitim/Test satırı: {X_train.shape[0]}/{X_test.shape[0]}")
    print(f"{'=' * 80}")

    for model_name, model_factory in build_models().items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(X_train)),
                ("classifier", model_factory()),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test,
            predictions,
            average="macro",
            zero_division=0,
        )
        results.append(
            {
                "Model": model_name,
                "Accuracy": accuracy_score(y_test, predictions),
                "Macro Precision": precision,
                "Macro Recall": recall,
                "Macro F1": f1,
            }
        )

        matrix = confusion_matrix(y_test, predictions, labels=class_labels)
        matrix_frame = pd.DataFrame(
            matrix,
            index=[f"Gerçek: {label}" for label in class_labels],
            columns=[f"Tahmin: {label}" for label in class_labels],
        )
        print(f"\n{model_name} - Confusion Matrix")
        print(matrix_frame.to_string())

    results_frame = pd.DataFrame(results).set_index("Model")
    print("\nKarşılaştırmalı metrikler")
    print(results_frame.to_string(float_format=lambda value: f"{value:.4f}"))
    return results_frame


def main() -> None:
    """Tek bir stratified ayrım üzerinde iki temel deneyi çalıştırır."""
    X, targets = load_dataset()
    y = targets.squeeze(axis="columns")

    X_train, X_test, y_train, y_test = split_dataset(X, y)
    class_labels = sorted(y.unique().tolist())

    run_experiment(
        "DENEY A - Boy ve kilo dahil bütün özellikler",
        X_train,
        X_test,
        y_train,
        y_test,
        class_labels,
    )

    excluded_features = ["Height", "Weight"]
    run_experiment(
        "DENEY B - Boy ve kilo çıkarılmış özellikler",
        X_train.drop(columns=excluded_features),
        X_test.drop(columns=excluded_features),
        y_train,
        y_test,
        class_labels,
    )

    print("\nNot: Test kümesi yalnızca nihai değerlendirme metrikleri için kullanıldı.")
    print("Model seçimi veya hiperparametre ayarlaması yapılmadı.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--save-candidate",
        action="store_true",
        help="Random Forest aday Pipeline'ını eğitip artifacts klasörüne kaydeder.",
    )
    arguments = parser.parse_args()
    if arguments.save_candidate:
        train_and_save_candidate_model()
    else:
        main()
