"""Genel Bakış dashboard sayfası."""

from __future__ import annotations

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Signal, Qt
from PySide6.QtSvgWidgets import QSvgWidget
from PySide6.QtWidgets import QGridLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from desktop.paths import desktop_asset, resource_path
from desktop.theme import COLORS
from desktop.widgets import Card, PageHeader, StatCard, muted_label, section_title


class OverviewPage(QWidget):
    new_analysis_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("overviewPage")
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 16)
        root.setSpacing(12)
        root.addWidget(PageHeader("Genel Bakış", "LifeBalance AI · yerel makine öğrenmesi sağlık paneli"))

        stats = QHBoxLayout()
        stats.setSpacing(10)
        for value, label in [
            ("%97,80", "Nested CV doğruluğu"),
            ("%97,71", "Macro F1"),
            ("2.087", "Temiz kayıt"),
            ("7", "Hedef sınıf"),
        ]:
            stats.addWidget(StatCard(value, label), 1)
        root.addLayout(stats)

        middle = QHBoxLayout()
        middle.setSpacing(12)
        chart_card = Card()
        chart_card.layout.addWidget(section_title("BKİ dahil algoritma performansı"))
        chart_card.layout.addWidget(self._build_chart(), 1)
        middle.addWidget(chart_card, 3)

        action_card = Card(soft=True)
        action_layout = QVBoxLayout()
        action_layout.setSpacing(8)
        action_layout.addStretch(1)
        icon = QSvgWidget(str(desktop_asset("heart.svg")))
        icon.setFixedSize(90, 90)
        icon_row = QHBoxLayout()
        icon_row.addStretch(1)
        icon_row.addWidget(icon)
        icon_row.addStretch(1)
        action_layout.addLayout(icon_row)
        title = QLabel("Yeni bir profil analiz edin")
        title.setObjectName("sectionTitle")
        title.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        action_layout.addWidget(title)
        note = muted_label("16 kullanıcı girdisiyle çevrimdışı model tahmini", wrap=True)
        note.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        action_layout.addWidget(note)
        self.new_analysis_button = QPushButton("Yeni Analiz")
        self.new_analysis_button.setObjectName("primaryButton")
        self.new_analysis_button.setAccessibleName("Yeni Analiz")
        self.new_analysis_button.clicked.connect(self.new_analysis_requested.emit)
        action_layout.addWidget(self.new_analysis_button)
        action_layout.addStretch(1)
        action_card.layout.addLayout(action_layout)
        middle.addWidget(action_card, 1)
        root.addLayout(middle, 1)

        model_card = Card()
        model_grid = QGridLayout()
        model_grid.setContentsMargins(0, 0, 0, 0)
        model_grid.setHorizontalSpacing(18)
        model_grid.addWidget(section_title("Nihai model · Random Forest + Pipeline içi BKİ"), 0, 0)
        model_grid.addWidget(
            muted_label(
                "Kullanıcı 16 alan girer; BKİ model Pipeline’ında 17. özellik olarak hesaplanır. "
                "Sonuçlar duplicate-aware nested CV iç doğrulamasıdır, klinik doğrulama değildir."
            ),
            1,
            0,
        )
        badge = QLabel("Çevrimdışı · 2.087 kayıt")
        badge.setStyleSheet(
            f"background:{COLORS['soft']}; color:{COLORS['primary']}; "
            "border-radius:9px; padding:7px 11px; font-weight:650;"
        )
        model_grid.addWidget(badge, 0, 1, 2, 1)
        model_card.layout.addLayout(model_grid)
        root.addWidget(model_card)

    def _build_chart(self) -> FigureCanvasQTAgg:
        results = pd.read_csv(resource_path("model", "bmi_experiment_results", "bmi_nested_summary.csv"))
        figure = Figure(figsize=(6.6, 2.6), dpi=100, facecolor="white")
        axis = figure.add_subplot(111)
        self.chart_axis = axis
        positions = range(len(results))
        accuracy_bars = axis.bar(
            list(positions),
            results["Mean Accuracy"] * 100,
            width=0.38,
            color=COLORS["pastel"],
            label="Accuracy",
        )
        f1_bars = axis.bar(
            [value + 0.38 for value in positions],
            results["Mean Macro F1"] * 100,
            width=0.38,
            color=COLORS["primary"],
            label="Macro F1",
        )
        axis.set_xticks([value + 0.19 for value in positions])
        axis.set_xticklabels(results["Model"], fontsize=8)
        axis.set_ylim(0, 100)
        axis.set_ylabel("Yüzde (%)", fontsize=8)
        for bars in (accuracy_bars, f1_bars):
            axis.bar_label(
                bars,
                labels=[f"%{bar.get_height():.2f}".replace(".", ",") for bar in bars],
                padding=2,
                fontsize=7,
            )
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(
            frameon=False,
            fontsize=8,
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2,
        )
        axis.tick_params(axis="y", labelsize=8)
        figure.tight_layout(pad=0.8, rect=(0, 0, 1, 0.92))
        canvas = FigureCanvasQTAgg(figure)
        canvas.setMinimumHeight(220)
        return canvas
