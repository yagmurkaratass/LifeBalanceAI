"""LifeBalance AI PySide6 masaüstü uygulaması entegrasyon testleri."""

from __future__ import annotations

import hashlib
import os
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QSpinBox,
    QTableWidget,
)

from desktop.main import create_application
from desktop.theme import APP_STYLESHEET, COLORS, apply_light_theme
from desktop.window import MainWindow, NAVIGATION
from model.bmi_feature_experiment import LIFESTYLE_PROFILES
from model.data_loader import load_dataset
from model.predict import ARTIFACT_PATH


EXPECTED_ARTIFACT_HASH = "441f7d6cf74a2d0306dd1a8510e5983e29ade1c6a1f05e4ced32799636a64bf3"


class DesktopApplicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.app = create_application([])
        cls.window = MainWindow()
        cls.window.show()
        cls.app.processEvents()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.window.close()
        cls.app.processEvents()

    def setUp(self) -> None:
        self.window.navigate_to("overview")
        self.app.processEvents()

    def test_default_window_and_offline_status(self) -> None:
        self.assertEqual(self.window.size().width(), 1280)
        self.assertEqual(self.window.size().height(), 800)
        self.assertIn("Çevrimdışı çalışma", self.window.statusBar().currentMessage())
        self.assertTrue(self.window.windowFlags() & Qt.WindowType.WindowMaximizeButtonHint)

    def test_all_five_pages_open(self) -> None:
        self.assertEqual(len(self.window.pages), 5)
        for key, _, _ in NAVIGATION:
            with self.subTest(page=key):
                self.window.navigate_to(key)
                self.app.processEvents()
                self.assertEqual(self.window.current_page_key, key)
                self.assertTrue(self.window.nav_buttons[key].isChecked())

    def test_navigation_buttons_switch_pages(self) -> None:
        for key in ["dataset", "analysis", "models", "prediction", "overview"]:
            with self.subTest(page=key):
                self.window.nav_buttons[key].click()
                self.app.processEvents()
                self.assertEqual(self.window.current_page_key, key)

    def test_new_analysis_button_opens_prediction(self) -> None:
        overview = self.window.pages["overview"]
        overview.new_analysis_button.click()
        self.app.processEvents()
        self.assertEqual(self.window.current_page_key, "prediction")

    def test_model_page_contains_nine_results(self) -> None:
        page = self.window.pages["models"]
        tables = page.findChildren(QTableWidget)
        self.assertEqual(len(tables), 1)
        self.assertEqual(tables[0].rowCount(), 9)

    def test_overview_chart_uses_percentage_axis_and_value_labels(self) -> None:
        page = self.window.pages["overview"]
        self.assertEqual(tuple(page.chart_axis.get_ylim()), (0.0, 100.0))
        labels = [text.get_text() for text in page.chart_axis.texts]
        self.assertEqual(len(labels), 6)
        self.assertTrue(all(label.startswith("%") and "," in label for label in labels))

    def test_dataset_class_counts_keep_original_and_clean_separate(self) -> None:
        page = self.window.pages["dataset"]
        table = page.findChild(QTableWidget, "classCountTable")
        self.assertIsNotNone(table)
        self.assertEqual(table.rowCount(), 7)
        original_total = sum(int(table.item(row, 1).text()) for row in range(7))
        clean_total = sum(int(table.item(row, 2).text()) for row in range(7))
        self.assertEqual(original_total, 2111)
        self.assertEqual(clean_total, 2087)

    def test_analysis_charts_use_logical_class_order_and_axis_labels(self) -> None:
        page = self.window.pages["analysis"]
        expected = [
            "Yetersiz\nkilo", "Normal\nkilo", "Fazla kilolu\nI", "Fazla kilolu\nII",
            "Obezite\nTip I", "Obezite\nTip II", "Obezite\nTip III",
        ]
        for axis in (page.axes[0, 0], page.axes[1, 0], page.axes[1, 1]):
            self.assertEqual([tick.get_text() for tick in axis.get_xticklabels()], expected)
            self.assertTrue(axis.get_xlabel())
            self.assertTrue(axis.get_ylabel())

    def test_model_metric_toggle_and_final_row_highlight(self) -> None:
        page = self.window.pages["models"]
        page.metric_buttons["Mean Macro F1"].click()
        self.app.processEvents()
        self.assertEqual(page.active_metric, "Mean Macro F1")
        self.assertEqual(tuple(page.axis.get_ylim()), (0.0, 100.0))
        self.assertIn("Macro F1", page.axis.get_ylabel())
        self.assertTrue(all("," in page.results_table.item(row, 2).text() for row in range(9)))
        final_rows = [
            row for row in range(9)
            if page.results_table.item(row, 0).text() == "17 iç özellik (BKİ)"
            and page.results_table.item(row, 1).text() == "Random Forest"
        ]
        self.assertEqual(len(final_rows), 1)
        self.assertEqual(
            page.results_table.item(final_rows[0], 0).background().color(),
            QColor("#E8F3ED"),
        )

    def test_prediction_form_has_sixteen_inputs_and_clears_stale_result(self) -> None:
        page = self.window.pages["prediction"]
        self.assertEqual(len(page.input_widgets), 16)
        page.analyze_button.click()
        self.app.processEvents()
        self.assertTrue(page.analysis_completed)
        self.assertNotEqual(page.prediction_value.text(), "Analiz bekleniyor")
        page.input_widgets["Weight"].setValue(80.0)
        self.app.processEvents()
        self.assertFalse(page.analysis_completed)
        self.assertEqual(page.prediction_value.text(), "Analiz bekleniyor")

    def test_prediction_coded_fields_have_explanations_and_combo_arrows(self) -> None:
        page = self.window.pages["prediction"]
        for feature in ["FCVC", "CH2O", "FAF", "TUE"]:
            self.assertTrue(page.input_widgets[feature].toolTip())
        combos = page.findChildren(QComboBox)
        self.assertGreater(len(combos), 0)
        self.assertIn("QComboBox::down-arrow", self.app.styleSheet())

    def test_application_light_palette_overrides_hostile_dark_palette(self) -> None:
        dark = QPalette()
        dark.setColor(QPalette.ColorRole.Window, QColor("#101010"))
        dark.setColor(QPalette.ColorRole.Base, QColor("#080808"))
        dark.setColor(QPalette.ColorRole.Text, QColor("#000000"))
        self.app.setPalette(dark)

        apply_light_theme(self.app)

        palette = self.app.palette()
        self.assertEqual(palette.color(QPalette.ColorRole.Window), QColor(COLORS["background"]))
        self.assertEqual(palette.color(QPalette.ColorRole.Base), QColor(COLORS["card"]))
        self.assertEqual(palette.color(QPalette.ColorRole.Text), QColor(COLORS["text"]))
        self.assertEqual(self.app.property("lifeBalanceBaseStyle"), "Fusion")
        self.assertEqual(self.app.styleSheet(), APP_STYLESHEET)

    def test_combo_popup_scroll_spin_and_tooltip_theme_contract(self) -> None:
        page = self.window.pages["prediction"]
        combo = next(iter(page.findChildren(QComboBox)))
        popup_palette = combo.view().palette()
        self.assertEqual(popup_palette.color(QPalette.ColorRole.Base), QColor(COLORS["card"]))
        self.assertEqual(popup_palette.color(QPalette.ColorRole.Text), QColor(COLORS["text"]))
        self.assertEqual(
            popup_palette.color(QPalette.ColorRole.Highlight), QColor(COLORS["soft"])
        )
        disabled = self.app.palette().color(
            QPalette.ColorGroup.Disabled, QPalette.ColorRole.Text
        )
        self.assertEqual(disabled, QColor(COLORS["muted"]))
        stylesheet = self.app.styleSheet()
        for selector in [
            "QComboBox QAbstractItemView",
            "QAbstractScrollArea",
            "QScrollArea QWidget#qt_scrollarea_viewport",
            "QSpinBox::up-arrow",
            "QDoubleSpinBox::down-arrow",
            "QToolTip",
        ]:
            with self.subTest(selector=selector):
                self.assertIn(selector, stylesheet)

    def test_all_numeric_inputs_accept_direct_keyboard_entry(self) -> None:
        self.window.navigate_to("prediction")
        page = self.window.pages["prediction"]
        values = {
            "Age": 35,
            "Height": 1.85,
            "Weight": 92.5,
            "FCVC": 2.5,
            "NCP": 3.5,
            "CH2O": 2.5,
            "FAF": 2.5,
            "TUE": 1.5,
        }
        for feature, expected in values.items():
            with self.subTest(feature=feature):
                widget = page.input_widgets[feature]
                self.assertIsInstance(widget, (QSpinBox, QDoubleSpinBox))
                editor = widget.lineEdit()
                self.assertFalse(editor.isReadOnly())
                entered = str(expected).replace(".", widget.locale().decimalPoint())
                editor.setFocus()
                QTest.keyClick(editor, Qt.Key.Key_A, Qt.KeyboardModifier.ControlModifier)
                QTest.keyClicks(editor, entered)
                QTest.keyClick(editor, Qt.Key.Key_Return)
                self.app.processEvents()
                self.assertAlmostEqual(float(widget.value()), float(expected), places=2)
        page.reset_form()

    def test_navigation_tooltips_and_supported_window_sizes(self) -> None:
        for key, label, _ in NAVIGATION:
            self.assertEqual(self.window.nav_buttons[key].toolTip(), label)
        for width, height in [(1280, 800), (1366, 768), (1600, 900)]:
            with self.subTest(size=(width, height)):
                self.window.resize(width, height)
                self.window.navigate_to("prediction")
                self.app.processEvents()
                page = self.window.pages["prediction"]
                self.assertEqual(page.form_scroll.horizontalScrollBar().maximum(), 0)
                self.assertGreater(self.window.stack.width(), 0)
        self.window.resize(1280, 800)

    def test_reported_198m_130kg_four_lifestyles(self) -> None:
        page = self.window.pages["prediction"]
        for lifestyle_name, lifestyle in LIFESTYLE_PROFILES.items():
            with self.subTest(lifestyle=lifestyle_name):
                page.set_values({**lifestyle, "Height": 1.98, "Weight": 130.0})
                page.analyze()
                self.app.processEvents()
                self.assertEqual(page.prediction_value.text(), "Obezite Tip I")
                self.assertIn("33.2", page.bmi_value.text())

    def test_numeric_widgets_prevent_out_of_range_weight(self) -> None:
        page = self.window.pages["prediction"]
        weight = page.input_widgets["Weight"]
        weight.setValue(30.0)
        self.assertEqual(weight.value(), 39.0)

    def test_clear_button_restores_defaults(self) -> None:
        page = self.window.pages["prediction"]
        page.input_widgets["Weight"].setValue(120.0)
        page.analyze()
        page.clear_button.click()
        self.app.processEvents()
        self.assertEqual(page.input_widgets["Weight"].value(), 70.0)
        self.assertEqual(page.prediction_value.text(), "Analiz bekleniyor")

    def test_local_data_loads_when_network_is_unavailable(self) -> None:
        with patch("model.data_loader.fetch_ucirepo", side_effect=RuntimeError("network disabled")):
            X, targets = load_dataset()
        self.assertEqual(X.shape, (2111, 16))
        self.assertEqual(targets.shape, (2111, 1))

    def test_final_artifact_hash_is_unchanged(self) -> None:
        self.assertEqual(hashlib.sha256(ARTIFACT_PATH.read_bytes()).hexdigest(), EXPECTED_ARTIFACT_HASH)


if __name__ == "__main__":
    unittest.main(verbosity=2)
