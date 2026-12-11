"""LifeBalance AI ana masaüstü penceresi ve navigasyonu."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QIcon
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QSizePolicy,
    QSpacerItem,
    QStackedWidget,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)

from desktop.pages.analysis import AnalysisPage
from desktop.pages.dataset import DatasetPage
from desktop.pages.models import ModelsPage
from desktop.pages.overview import OverviewPage
from desktop.pages.prediction import PredictionPage
from desktop.paths import desktop_asset
from desktop.widgets import NavButton


NAVIGATION = [
    ("overview", "Genel Bakış", "overview.svg"),
    ("dataset", "Veri Seti Bilgileri", "dataset.svg"),
    ("analysis", "Veri Analizi ve Grafikler", "analysis.svg"),
    ("models", "Model Karşılaştırma", "models.svg"),
    ("prediction", "Obezite Düzeyi Tahmini", "prediction.svg"),
]


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("lifeBalanceMainWindow")
        self.setWindowTitle("LifeBalance AI")
        self.setWindowIcon(QIcon(str(desktop_asset("logo.svg"))))
        self.resize(1280, 800)
        self.setMinimumSize(1024, 680)
        root_widget = QWidget()
        root_widget.setObjectName("appRoot")
        root = QHBoxLayout(root_widget)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)
        root.addWidget(self._build_sidebar())

        self.stack = QStackedWidget()
        self.stack.setObjectName("pageStack")
        self.pages = {
            "overview": OverviewPage(),
            "dataset": DatasetPage(),
            "analysis": AnalysisPage(),
            "models": ModelsPage(),
            "prediction": PredictionPage(),
        }
        for key, _, _ in NAVIGATION:
            page = self.pages[key]
            page.setProperty("pageKey", key)
            self.stack.addWidget(page)
        self.pages["overview"].new_analysis_requested.connect(
            lambda: self.navigate_to("prediction")
        )
        root.addWidget(self.stack, 1)
        self.setCentralWidget(root_widget)

        status = QStatusBar()
        status.setSizeGripEnabled(True)
        status.showMessage("LifeBalance AI v1.0   ·   Çevrimdışı çalışma   ·   Nihai model: Random Forest + BKİ")
        self.setStatusBar(status)
        self.navigate_to("overview")

    def _build_sidebar(self) -> QFrame:
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setFixedWidth(82)
        layout = QVBoxLayout(sidebar)
        layout.setContentsMargins(12, 14, 12, 12)
        layout.setSpacing(8)

        logo = QSvgWidget(str(desktop_asset("logo.svg")))
        logo.setFixedSize(48, 48)
        logo.setToolTip("LifeBalance AI")
        logo_row = QHBoxLayout()
        logo_row.addStretch(1)
        logo_row.addWidget(logo)
        logo_row.addStretch(1)
        layout.addLayout(logo_row)
        layout.addSpacing(8)

        self.nav_group = QButtonGroup(self)
        self.nav_group.setExclusive(True)
        self.nav_buttons: dict[str, NavButton] = {}
        for index, (key, label, icon_name) in enumerate(NAVIGATION):
            button = NavButton(QIcon(str(desktop_asset(icon_name))), label)
            button.setProperty("pageKey", key)
            button.clicked.connect(lambda checked=False, page_key=key: self.navigate_to(page_key))
            self.nav_group.addButton(button, index)
            self.nav_buttons[key] = button
            row = QHBoxLayout()
            row.addStretch(1)
            row.addWidget(button)
            row.addStretch(1)
            layout.addLayout(row)
        layout.addItem(QSpacerItem(1, 1, QSizePolicy.Policy.Minimum, QSizePolicy.Policy.Expanding))

        offline = QLabel("●")
        offline.setAlignment(Qt.AlignmentFlag.AlignCenter)
        offline.setStyleSheet("color:#287D68; font-size:18px;")
        offline.setToolTip("Çevrimdışı çalışma hazır")
        layout.addWidget(offline)
        return sidebar

    @property
    def current_page_key(self) -> str:
        return str(self.stack.currentWidget().property("pageKey"))

    def navigate_to(self, page_key: str) -> None:
        if page_key not in self.pages:
            raise KeyError(f"Bilinmeyen sayfa: {page_key}")
        self.stack.setCurrentWidget(self.pages[page_key])
        self.nav_buttons[page_key].setChecked(True)
