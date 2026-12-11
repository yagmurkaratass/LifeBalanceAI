"""LifeBalance AI Streamlit arayüzünün temel entegrasyon testleri."""

import unittest
from pathlib import Path
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from model.predict import get_model_metadata


APP_PATH = Path(__file__).with_name("app.py")
PREDICTION_PAGE = "Obezite Düzeyi Tahmini"


class StreamlitAppTests(unittest.TestCase):
    """Sayfa açılışını, model sözleşmesini ve tahmin durumunu doğrular."""

    def open_page(self, page_name: str) -> AppTest:
        app = AppTest.from_file(str(APP_PATH)).run(timeout=30)
        app.sidebar.radio[0].set_value(page_name).run(timeout=30)
        self.assertEqual(list(app.exception), [])
        return app

    def test_all_pages_open_without_exception(self) -> None:
        pages = [
            "Ana Sayfa",
            "Veri Seti Bilgileri",
            "Veri Analizi ve Grafikler",
            "Model Karşılaştırma",
            PREDICTION_PAGE,
        ]
        for page in pages:
            with self.subTest(page=page):
                self.open_page(page)

    def test_model_comparison_uses_nine_nested_cv_results(self) -> None:
        app = self.open_page("Model Karşılaştırma")
        self.assertEqual(len(app.dataframe), 1)
        self.assertEqual(app.dataframe[0].value.shape[0], 9)
        self.assertEqual(len(app.get("vega_lite_chart")), 2)
        self.assertIn("Random Forest", app.success[0].value)
        self.assertIn("%97.71", app.success[0].value)

    def test_prediction_widgets_follow_model_metadata(self) -> None:
        app = self.open_page(PREDICTION_PAGE)
        metadata = get_model_metadata()
        numeric_widgets = {widget.label: widget for widget in app.number_input}

        height_bounds = metadata["numeric_bounds"]["Height"]
        numeric_widgets["Boy (metre)"].set_value(height_bounds["min"]).run(timeout=30)
        self.assertEqual(len(app.error), 0)
        numeric_widgets = {widget.label: widget for widget in app.number_input}
        numeric_widgets["Boy (metre)"].set_value(height_bounds["max"]).run(timeout=30)
        self.assertEqual(len(app.error), 0)

        selectboxes = {widget.label: widget for widget in app.selectbox}
        self.assertEqual(len(selectboxes["Cinsiyet"].options), len(metadata["categorical_options"]["Gender"]))
        self.assertEqual(
            len(selectboxes["Ulaşım türü"].options),
            len(metadata["categorical_options"]["MTRANS"]),
        )
        self.assertIn(metadata["model_name"], app.caption[0].value)

    def test_valid_prediction_and_bmi_are_displayed(self) -> None:
        app = self.open_page(PREDICTION_PAGE)
        app.button[0].click().run(timeout=30)

        self.assertEqual(list(app.exception), [])
        self.assertEqual(len(app.success), 1)
        self.assertIn("Modelin tahmini", app.success[0].value)
        self.assertEqual(app.metric[0].label, "Hesaplanan BKİ (referans)")
        self.assertEqual(app.metric[0].value, "24.2")

    def test_changed_input_hides_previous_prediction(self) -> None:
        app = self.open_page(PREDICTION_PAGE)
        app.button[0].click().run(timeout=30)
        self.assertEqual(len(app.success), 1)

        weight_widget = next(widget for widget in app.number_input if widget.label == "Kilo (kg)")
        weight_widget.set_value(80.0).run(timeout=30)
        self.assertEqual(len(app.success), 0)

    def test_out_of_range_input_clears_result_and_disables_prediction(self) -> None:
        app = self.open_page(PREDICTION_PAGE)
        app.button[0].click().run(timeout=30)
        self.assertEqual(len(app.success), 1)

        weight_widget = next(widget for widget in app.number_input if widget.label == "Kilo (kg)")
        weight_widget.set_value(30.0).run(timeout=30)
        self.assertEqual(len(app.success), 0)
        self.assertEqual(len(app.error), 1)
        self.assertIn("Kilo 39 ile 173 arasında olmalıdır", app.error[0].value)
        self.assertTrue(app.button[0].disabled)

    def test_unusual_profile_warning_does_not_block_prediction(self) -> None:
        app = self.open_page(PREDICTION_PAGE)
        height_widget = next(widget for widget in app.number_input if widget.label == "Boy (metre)")
        height_widget.set_value(1.98).run(timeout=30)
        weight_widget = next(widget for widget in app.number_input if widget.label == "Kilo (kg)")
        weight_widget.set_value(130.0).run(timeout=30)
        warning_text = " ".join(item.value for item in app.warning)
        self.assertIn("eğitim verisinin ortak dağılımından uzaktır", warning_text)
        app.button[0].click().run(timeout=30)
        self.assertEqual(len(app.success), 1)

    def test_validation_error_is_clear_and_stale_result_is_absent(self) -> None:
        with patch("model.predict.predict_obesity", side_effect=ValueError("Geçersiz test girdisi")):
            app = self.open_page(PREDICTION_PAGE)
            app.button[0].click().run(timeout=30)

        self.assertEqual(len(app.success), 0)
        self.assertEqual(len(app.error), 1)
        self.assertIn("Girdi doğrulanamadı", app.error[0].value)
        self.assertIn("Geçersiz test girdisi", app.error[0].value)

    def test_adult_bmi_category_is_not_used_for_minors(self) -> None:
        app = self.open_page(PREDICTION_PAGE)
        age_widget = next(widget for widget in app.number_input if widget.label == "Yaş")
        age_widget.set_value(17).run(timeout=30)

        captions = " ".join(item.value for item in app.caption)
        self.assertIn("18 yaş altında", captions)
        self.assertNotIn("Yetişkin BKİ referansına göre", captions)


if __name__ == "__main__":
    unittest.main(verbosity=2)
