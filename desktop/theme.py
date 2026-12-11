"""LifeBalance AI masaüstü tasarım sistemi."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication, QStyleFactory

from desktop.paths import desktop_asset


COLORS = {
    "primary": "#287D68",
    "primary_dark": "#1F6655",
    "pastel": "#A8D5BA",
    "background": "#F3F8F5",
    "card": "#FFFFFF",
    "text": "#20352D",
    "muted": "#65766D",
    "border": "#DCE9E2",
    "soft": "#E8F3ED",
    "neutral": "#EEF2F0",
    "warning": "#FFF7E6",
    "warning_border": "#E7C873",
}

COMBO_ARROW = desktop_asset("chevron-down.svg").as_posix()
SPIN_UP_ARROW = desktop_asset("chevron-up.svg").as_posix()


APP_STYLESHEET = f"""
QMainWindow, QWidget#appRoot, QStackedWidget#pageStack,
QWidget#overviewPage, QWidget#datasetPage, QWidget#analysisPage,
QWidget#modelsPage, QWidget#predictionPage {{
    background: {COLORS['background']};
    color: {COLORS['text']};
    font-family: "Arial";
    font-size: 13px;
}}
QWidget {{ color: {COLORS['text']}; font-family: "Arial"; }}
QFrame#sidebar {{ background: {COLORS['card']}; border-right: 1px solid {COLORS['border']}; }}
QFrame#card, QFrame#statCard, QFrame#resultCard {{
    background: {COLORS['card']};
    border: 1px solid {COLORS['border']};
    border-radius: 14px;
}}
QFrame#softCard {{ background: {COLORS['soft']}; border: 1px solid {COLORS['border']}; border-radius: 14px; }}
QLabel#pageTitle {{ font-size: 22px; font-weight: 700; color: {COLORS['text']}; }}
QLabel#pageSubtitle {{ color: {COLORS['muted']}; font-size: 12px; }}
QLabel#sectionTitle {{ font-size: 15px; font-weight: 650; color: {COLORS['text']}; }}
QLabel#statValue {{ font-size: 22px; font-weight: 750; color: {COLORS['primary']}; }}
QLabel#statLabel {{ color: {COLORS['muted']}; font-size: 11px; }}
QLabel#muted {{ color: {COLORS['muted']}; }}
QLabel#resultValue {{ font-size: 18px; font-weight: 700; color: {COLORS['text']}; }}
QLabel#warningBox {{
    background: {COLORS['warning']}; border: 1px solid {COLORS['warning_border']};
    border-radius: 10px; padding: 8px; color: #66521C;
}}
QLabel#infoBox {{
    background: {COLORS['soft']}; border: 1px solid {COLORS['pastel']};
    border-radius: 10px; padding: 8px; color: {COLORS['text']};
}}
QPushButton#navButton {{
    background: transparent; border: none; border-radius: 12px;
    min-width: 48px; min-height: 48px; padding: 5px;
}}
QPushButton#navButton:hover {{ background: #EEF6F1; }}
QPushButton#navButton:checked {{ background: #DDEEE4; border-left: 3px solid {COLORS['primary']}; }}
QPushButton#primaryButton {{
    background: {COLORS['primary']}; color: white; border: none;
    border-radius: 10px; padding: 9px 18px; font-weight: 650;
}}
QPushButton#primaryButton:hover {{ background: {COLORS['primary_dark']}; }}
QPushButton#secondaryButton {{
    background: {COLORS['card']}; color: {COLORS['primary']};
    border: 1px solid {COLORS['pastel']}; border-radius: 10px;
    padding: 9px 16px; font-weight: 600;
}}
QPushButton#secondaryButton:hover {{ background: {COLORS['soft']}; }}
QPushButton#metricToggle {{
    background: {COLORS['card']}; color: {COLORS['muted']};
    border: 1px solid {COLORS['border']}; padding: 5px 10px;
}}
QPushButton#metricToggle:checked {{
    background: {COLORS['soft']}; color: {COLORS['primary']};
    border-color: {COLORS['pastel']}; font-weight: 650;
}}
QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {COLORS['card']}; color: {COLORS['text']};
    border: 1px solid #C9DAD1; border-radius: 8px;
    min-height: 29px; padding: 2px 8px; selection-background-color: {COLORS['pastel']};
    selection-color: {COLORS['text']};
}}
QComboBox:hover, QSpinBox:hover, QDoubleSpinBox:hover {{ border-color: {COLORS['primary']}; }}
QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{ border: 2px solid {COLORS['primary']}; }}
QComboBox:disabled, QSpinBox:disabled, QDoubleSpinBox:disabled {{
    background-color: {COLORS['neutral']}; color: {COLORS['muted']};
    border-color: {COLORS['border']};
}}
QComboBox {{ padding-right: 30px; }}
QComboBox::drop-down {{
    subcontrol-origin: padding; subcontrol-position: top right;
    width: 27px; border: none; border-left: 1px solid #D7E4DD;
}}
QComboBox::down-arrow {{ image: url("{COMBO_ARROW}"); width: 10px; height: 7px; }}
QComboBox QAbstractItemView {{
    background-color: {COLORS['card']}; color: {COLORS['text']};
    border: 1px solid #C9DAD1; outline: 0;
    selection-background-color: {COLORS['soft']}; selection-color: {COLORS['text']};
}}
QComboBox QAbstractItemView::item {{ min-height: 28px; padding: 3px 8px; }}
QComboBox QAbstractItemView::item:hover,
QComboBox QAbstractItemView::item:selected {{
    background-color: {COLORS['soft']}; color: {COLORS['text']};
}}
QComboBox QAbstractItemView::item:disabled {{
    background-color: {COLORS['neutral']}; color: {COLORS['muted']};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button,
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-origin: border; width: 22px; background-color: {COLORS['card']};
    border-left: 1px solid {COLORS['border']};
}}
QSpinBox::up-button, QDoubleSpinBox::up-button {{
    subcontrol-position: top right; border-top-right-radius: 7px;
}}
QSpinBox::down-button, QDoubleSpinBox::down-button {{
    subcontrol-position: bottom right; border-bottom-right-radius: 7px;
}}
QSpinBox::up-button:hover, QDoubleSpinBox::up-button:hover,
QSpinBox::down-button:hover, QDoubleSpinBox::down-button:hover {{
    background-color: {COLORS['soft']};
}}
QSpinBox::up-arrow, QDoubleSpinBox::up-arrow {{
    image: url("{SPIN_UP_ARROW}"); width: 9px; height: 6px;
}}
QSpinBox::down-arrow, QDoubleSpinBox::down-arrow {{
    image: url("{COMBO_ARROW}"); width: 9px; height: 6px;
}}
QTableWidget {{
    background: white; alternate-background-color: #F7FAF8;
    border: 1px solid {COLORS['border']}; border-radius: 10px;
    gridline-color: {COLORS['border']}; selection-background-color: {COLORS['soft']};
}}
QHeaderView::section {{
    background: {COLORS['soft']}; color: {COLORS['text']}; border: none;
    border-bottom: 1px solid {COLORS['border']}; padding: 7px; font-weight: 650;
}}
QTabWidget::pane {{ border: 1px solid {COLORS['border']}; border-radius: 10px; background: white; }}
QTabBar::tab {{ background: transparent; color: {COLORS['muted']}; padding: 8px 14px; }}
QTabBar::tab:selected {{ color: {COLORS['primary']}; font-weight: 650; border-bottom: 2px solid {COLORS['primary']}; }}
QAbstractScrollArea {{ background-color: {COLORS['background']}; color: {COLORS['text']}; }}
QScrollArea, QScrollArea > QWidget > QWidget,
QScrollArea QWidget#qt_scrollarea_viewport {{
    border: none; background-color: {COLORS['background']}; color: {COLORS['text']};
}}
QTableWidget, QTableWidget QWidget#qt_scrollarea_viewport {{
    background-color: {COLORS['card']}; color: {COLORS['text']};
}}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 2px; }}
QScrollBar::handle:vertical {{ background: #C5D7CE; min-height: 28px; border-radius: 5px; }}
QStatusBar {{ background: {COLORS['card']}; color: {COLORS['muted']}; border-top: 1px solid {COLORS['border']}; }}
QToolTip {{
    background-color: {COLORS['text']}; color: {COLORS['card']};
    border: 1px solid {COLORS['primary']}; padding: 5px;
}}
"""


def build_light_palette() -> QPalette:
    """Windows sistem temasından bağımsız LifeBalance açık paletini oluşturur."""
    palette = QPalette()
    active_colors = {
        QPalette.ColorRole.Window: COLORS["background"],
        QPalette.ColorRole.WindowText: COLORS["text"],
        QPalette.ColorRole.Base: COLORS["card"],
        QPalette.ColorRole.AlternateBase: "#F7FAF8",
        QPalette.ColorRole.ToolTipBase: COLORS["text"],
        QPalette.ColorRole.ToolTipText: COLORS["card"],
        QPalette.ColorRole.Text: COLORS["text"],
        QPalette.ColorRole.Button: COLORS["card"],
        QPalette.ColorRole.ButtonText: COLORS["text"],
        QPalette.ColorRole.BrightText: COLORS["card"],
        QPalette.ColorRole.Highlight: COLORS["pastel"],
        QPalette.ColorRole.HighlightedText: COLORS["text"],
        QPalette.ColorRole.Link: COLORS["primary"],
        QPalette.ColorRole.PlaceholderText: COLORS["muted"],
    }
    for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive):
        for role, color in active_colors.items():
            palette.setColor(group, role, QColor(color))

    disabled_colors = dict(active_colors)
    disabled_colors.update(
        {
            QPalette.ColorRole.Base: COLORS["neutral"],
            QPalette.ColorRole.Button: COLORS["neutral"],
            QPalette.ColorRole.Text: COLORS["muted"],
            QPalette.ColorRole.WindowText: COLORS["muted"],
            QPalette.ColorRole.ButtonText: COLORS["muted"],
            QPalette.ColorRole.Highlight: COLORS["border"],
            QPalette.ColorRole.HighlightedText: COLORS["muted"],
        }
    )
    for role, color in disabled_colors.items():
        palette.setColor(QPalette.ColorGroup.Disabled, role, QColor(color))
    return palette


def apply_light_theme(application: QApplication) -> None:
    """Yerel popup'lar dahil tüm uygulamaya sabit açık tema uygular."""
    fusion = QStyleFactory.create("Fusion")
    if fusion is not None:
        application.setStyle(fusion)
        application.setProperty("lifeBalanceBaseStyle", "Fusion")
    set_color_scheme = getattr(application.styleHints(), "setColorScheme", None)
    if set_color_scheme is not None:
        set_color_scheme(Qt.ColorScheme.Light)
    application.setPalette(build_light_palette())
    application.setStyleSheet(APP_STYLESHEET)
