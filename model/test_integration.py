"""Kaydedilmiş model ile tahmin katmanının entegrasyon testleri."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.data_loader import load_dataset
from model import predict as predict_module
from model.predict import (
    ARTIFACT_PATH,
    get_model_metadata,
    load_saved_pipeline,
    predict_obesity,
)


EXPECTED_FEATURES = [
    "Gender",
    "Age",
    "Height",
    "Weight",
    "family_history_with_overweight",
    "FAVC",
    "FCVC",
    "NCP",
    "CAEC",
    "SMOKE",
    "CH2O",
    "SCC",
    "FAF",
    "TUE",
    "CALC",
    "MTRANS",
]
EXPECTED_NUMERIC = ["Age", "Height", "Weight", "FCVC", "NCP", "CH2O", "FAF", "TUE"]
EXPECTED_CATEGORICAL_OPTIONS = {
    "Gender": ["Female", "Male"],
    "family_history_with_overweight": ["no", "yes"],
    "FAVC": ["no", "yes"],
    "CAEC": ["Always", "Frequently", "Sometimes", "no"],
    "SMOKE": ["no", "yes"],
    "SCC": ["no", "yes"],
    "CALC": ["Always", "Frequently", "Sometimes", "no"],
    "MTRANS": ["Automobile", "Bike", "Motorbike", "Public_Transportation", "Walking"],
}


class ModelIntegrationTests(unittest.TestCase):
    """Streamlit benzeri dış çağrılar için model sözleşmesini doğrular."""

    @classmethod
    def setUpClass(cls) -> None:
        X, targets = load_dataset()
        y = targets.squeeze(axis="columns")
        _, X_test, _, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42,
            stratify=y,
        )
        cls.real_samples = X_test.iloc[:5].copy()
        cls.real_targets = y_test.loc[cls.real_samples.index]
        cls.pipeline = load_saved_pipeline()

    def test_artifact_loads_pipeline(self) -> None:
        self.assertTrue(ARTIFACT_PATH.is_absolute())
        self.assertTrue(ARTIFACT_PATH.is_file())
        self.assertIsInstance(self.pipeline, Pipeline)
        self.assertEqual(list(self.pipeline.named_steps), ["preprocessor", "classifier"])

    def test_external_module_import(self) -> None:
        command = (
            "from model.predict import get_model_metadata, predict_obesity; "
            "assert callable(predict_obesity); "
            "assert len(get_model_metadata()['feature_names']) == 16"
        )
        result = subprocess.run(
            [sys.executable, "-c", command],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_artifact_path_is_independent_of_working_directory(self) -> None:
        original_directory = Path.cwd()
        with tempfile.TemporaryDirectory() as temporary_directory:
            try:
                os.chdir(temporary_directory)
                predict_module._loaded_pipeline = None
                loaded = load_saved_pipeline()
            finally:
                os.chdir(original_directory)
        self.assertIsInstance(loaded, Pipeline)
        self.assertEqual(ARTIFACT_PATH, ARTIFACT_PATH.resolve())

    def test_metadata_feature_contract(self) -> None:
        metadata = get_model_metadata()
        self.assertEqual(metadata["feature_names"], EXPECTED_FEATURES)
        self.assertEqual(metadata["numeric_features"], EXPECTED_NUMERIC)
        self.assertEqual(
            metadata["categorical_features"],
            list(EXPECTED_CATEGORICAL_OPTIONS),
        )
        self.assertEqual(metadata["training_row_count"], 1688)
        self.assertEqual(metadata["random_state"], 42)
        self.assertEqual(metadata["test_size"], 0.2)

    def test_metadata_categorical_options(self) -> None:
        metadata = get_model_metadata()
        self.assertEqual(metadata["categorical_options"], EXPECTED_CATEGORICAL_OPTIONS)

    def test_metadata_copy_is_isolated(self) -> None:
        metadata = get_model_metadata()
        metadata["categorical_options"]["Gender"].append("Değiştirilmiş")
        fresh_metadata = get_model_metadata()
        self.assertEqual(fresh_metadata["categorical_options"]["Gender"], ["Female", "Male"])

    def test_multiple_real_dictionary_predictions(self) -> None:
        valid_classes = set(self.pipeline.named_steps["classifier"].classes_)
        for _, row in self.real_samples.iterrows():
            with self.subTest(index=row.name):
                prediction = predict_obesity(row.to_dict())
                self.assertIsInstance(prediction, str)
                self.assertIn(prediction, valid_classes)

    def test_multiple_real_dataframe_predictions(self) -> None:
        direct_predictions = self.pipeline.predict(self.real_samples)
        wrapped_predictions = [
            predict_obesity(self.real_samples.loc[[index]])
            for index in self.real_samples.index
        ]
        self.assertEqual(wrapped_predictions, direct_predictions.tolist())

    def test_dictionary_and_dataframe_predictions_are_consistent(self) -> None:
        sample = self.real_samples.iloc[[0]]
        self.assertEqual(
            predict_obesity(sample),
            predict_obesity(sample.iloc[0].to_dict()),
        )

    def test_missing_field_error(self) -> None:
        invalid = self.real_samples.iloc[0].drop(labels=["Age"]).to_dict()
        with self.assertRaisesRegex(ValueError, "Eksik zorunlu alanlar: Age"):
            predict_obesity(invalid)

    def test_invalid_category_error(self) -> None:
        invalid = self.real_samples.iloc[0].to_dict()
        invalid["Gender"] = "Geçersiz"
        with self.assertRaisesRegex(ValueError, "Gender.*geçersiz değer"):
            predict_obesity(invalid)

    def test_invalid_numeric_value_errors(self) -> None:
        for invalid_age in ["sayı değil", float("nan"), float("inf"), True]:
            with self.subTest(value=invalid_age):
                invalid = self.real_samples.iloc[0].to_dict()
                invalid["Age"] = invalid_age
                with self.assertRaisesRegex(ValueError, "Age.*sayısal"):
                    predict_obesity(invalid)

    def test_invalid_dataframe_shape_errors(self) -> None:
        invalid_frames = [
            self.real_samples.iloc[0:0],
            self.real_samples.iloc[:2],
        ]
        for invalid_frame in invalid_frames:
            with self.subTest(row_count=len(invalid_frame)):
                with self.assertRaisesRegex(ValueError, "tam olarak bir satır"):
                    predict_obesity(invalid_frame)

    def test_extra_field_error(self) -> None:
        invalid = self.real_samples.iloc[0].to_dict()
        invalid["Beklenmeyen"] = 1
        with self.assertRaisesRegex(ValueError, "Beklenmeyen alanlar"):
            predict_obesity(invalid)

    def test_unsupported_input_type_error(self) -> None:
        with self.assertRaisesRegex(TypeError, "sözlük veya pandas DataFrame"):
            predict_obesity([self.real_samples.iloc[0].to_dict()])


if __name__ == "__main__":
    unittest.main(verbosity=2)
