"""Beş masaüstü sayfasının yerel PNG ekran görüntülerini üretir."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_PLATFORM", "windows:fontengine=freetype")
else:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtGui import QColor, QPainter, QPalette, QPixmap
from PySide6.QtWidgets import QApplication, QComboBox, QWidget

from desktop.main import create_application
from desktop.paths import resource_path
from desktop.window import NAVIGATION, MainWindow
from model.bmi_feature_experiment import LIFESTYLE_PROFILES


def _simulate_system_palette(theme_source: str) -> QApplication:
    """Ekran görüntüsü öncesinde Qt'ye açık veya koyu sistem paleti sunar."""
    application = QApplication.instance() or QApplication([])
    palette = QPalette()
    if theme_source == "dark-simulated":
        palette.setColor(QPalette.ColorRole.Window, QColor("#1E1E1E"))
        palette.setColor(QPalette.ColorRole.WindowText, QColor("#F0F0F0"))
        palette.setColor(QPalette.ColorRole.Base, QColor("#111111"))
        palette.setColor(QPalette.ColorRole.Text, QColor("#F0F0F0"))
        palette.setColor(QPalette.ColorRole.Button, QColor("#2A2A2A"))
        palette.setColor(QPalette.ColorRole.ButtonText, QColor("#F0F0F0"))
        color_scheme = Qt.ColorScheme.Dark
    else:
        palette.setColor(QPalette.ColorRole.Window, QColor("#F3F8F5"))
        palette.setColor(QPalette.ColorRole.Base, QColor("#FFFFFF"))
        palette.setColor(QPalette.ColorRole.Text, QColor("#20352D"))
        color_scheme = Qt.ColorScheme.Light
    application.setPalette(palette)
    set_color_scheme = getattr(application.styleHints(), "setColorScheme", None)
    if set_color_scheme is not None:
        set_color_scheme(color_scheme)
    return application


def _grab_with_popup(window: QWidget, popup: QWidget) -> QPixmap:
    """Ayrı üst seviye combo popup'ını pencere görüntüsüne birleştirir."""
    canvas = window.grab()
    popup_window = popup.window()
    relative_position = window.mapFromGlobal(popup_window.mapToGlobal(QPoint(0, 0)))
    painter = QPainter(canvas)
    painter.drawPixmap(relative_position, popup_window.grab())
    painter.end()
    return canvas


def capture_all_pages(
    theme_source: str = "light",
    output_dir: str | Path | None = None,
) -> list[str]:
    _simulate_system_palette(theme_source)
    application = create_application([])
    window = MainWindow()
    window.resize(1280, 800)
    window.show()
    application.processEvents()
    if output_dir is None:
        output_dir = Path("desktop") / "screenshots" / theme_source
    output_dir = resource_path(*Path(output_dir).parts)
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for index, (key, _, _) in enumerate(NAVIGATION, start=1):
        window.navigate_to(key)
        if key == "prediction":
            page = window.pages["prediction"]
            page.set_values(
                {
                    **LIFESTYLE_PROFILES["Dengeli referans"],
                    "Height": 1.98,
                    "Weight": 130.0,
                }
            )
            page.analyze()
        application.processEvents()
        path = output_dir / f"{index:02d}_{key}.png"
        pixmap = window.grab()
        if key == "prediction":
            combo = page.findChildren(QComboBox)[0]
            combo.showPopup()
            application.processEvents()
            pixmap = _grab_with_popup(window, combo.view())
            combo.hidePopup()
        if not pixmap.save(str(path), "PNG"):
            raise RuntimeError(f"Ekran görüntüsü kaydedilemedi: {path}")
        saved.append(str(path.relative_to(resource_path())))
    window.close()
    application.processEvents()
    return saved


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--theme-source",
        choices=["light", "dark-simulated"],
        default="light",
    )
    parser.add_argument("--output-dir")
    arguments = parser.parse_args()
    for filename in capture_all_pages(arguments.theme_source, arguments.output_dir):
        print(filename)
