"""Dokuz gerçek nested CV sonucunun karşılaştırma sayfası."""

from __future__ import annotations

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QHeaderView,
    QHBoxLayout,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from desktop.paths import resource_path
from desktop.theme import COLORS
from desktop.widgets import Card, PageHeader, StatCard, muted_label, section_title


EXPERIMENT_LABELS = {
    "Duplicate-aware - all 16 features": "16 özellik",
    "Duplicate-aware - no Height/Weight": "14 özellik",
    "Duplicate-aware - all 16 features + BMI": "17 iç özellik (BKİ)",
}


def load_all_results() -> pd.DataFrame:
    base = pd.read_csv(resource_path("model", "final_results", "robust_nested_summary.csv"))
    bmi = pd.read_csv(resource_path("model", "bmi_experiment_results", "bmi_nested_summary.csv"))
    combined = pd.concat([base, bmi], ignore_index=True, sort=False)
    combined["Deney"] = combined["Experiment"].map(EXPERIMENT_LABELS)
    return combined


class ModelsPage(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("modelsPage")
        self.results = load_all_results()
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 16)
        root.setSpacing(10)
        root.addWidget(PageHeader("Model Karşılaştırma", "14, 16 ve BKİ dahil 17 iç özellikli duplicate-aware nested CV"))

        stats = QHBoxLayout()
        stats.addWidget(StatCard("Random Forest", "Nihai model"), 1)
        stats.addWidget(StatCard("%97,80", "BKİ dahil Accuracy"), 1)
        stats.addWidget(StatCard("%97,71", "BKİ dahil Macro F1"), 1)
        stats.addWidget(StatCard("5×3", "Outer × inner fold"), 1)
        root.addLayout(stats)

        content = QHBoxLayout()
        content.setSpacing(12)
        chart_card = Card()
        chart_header = QHBoxLayout()
        self.chart_title = section_title("Accuracy karşılaştırması")
        chart_header.addWidget(self.chart_title)
        chart_header.addStretch(1)
        self.metric_group = QButtonGroup(self)
        self.metric_group.setExclusive(True)
        self.metric_buttons: dict[str, QPushButton] = {}
        for metric, label in [("Mean Accuracy", "Accuracy"), ("Mean Macro F1", "Macro F1")]:
            button = QPushButton(label)
            button.setObjectName("metricToggle")
            button.setCheckable(True)
            button.setProperty("metric", metric)
            button.clicked.connect(lambda checked=False, selected=metric: self.set_metric(selected))
            self.metric_group.addButton(button)
            self.metric_buttons[metric] = button
            chart_header.addWidget(button)
        self.metric_buttons["Mean Accuracy"].setChecked(True)
        chart_card.layout.addLayout(chart_header)
        chart_card.layout.addWidget(self._build_chart(), 1)
        content.addWidget(chart_card, 5)

        table_card = Card()
        table_card.layout.addWidget(section_title("Dokuz gerçek sonuç"))
        self.results_table = QTableWidget(len(self.results), 4)
        table = self.results_table
        table.setObjectName("modelResultsTable")
        table.setHorizontalHeaderLabels(["Deney", "Model", "Accuracy", "Macro F1"])
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        table.setWordWrap(False)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setStretchLastSection(True)
        for row_index, row in self.results.iterrows():
            values = [
                row["Deney"],
                row["Model"],
                f"%{row['Mean Accuracy'] * 100:.2f}".replace(".", ","),
                f"%{row['Mean Macro F1'] * 100:.2f}".replace(".", ","),
            ]
            is_final = row["Deney"] == "17 iç özellik (BKİ)" and row["Model"] == "Random Forest"
            for column_index, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                if is_final:
                    item.setBackground(QColor(COLORS["soft"]))
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)
                table.setItem(row_index, column_index, item)
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        table.setSizeAdjustPolicy(QAbstractItemView.SizeAdjustPolicy.AdjustIgnored)
        table.resizeRowsToContents()
        table_card.layout.addWidget(table, 1)
        content.addWidget(table_card, 6)
        root.addLayout(content, 1)
        root.addWidget(
            muted_label(
                "Bu değerler iç nested CV sonuçlarıdır; harici klinik doğrulama veya tam veri artifact’ının bağımsız test skoru değildir."
            )
        )

    def _build_chart(self) -> FigureCanvasQTAgg:
        self.figure = Figure(figsize=(5.5, 4.2), dpi=100, facecolor="white")
        self.axis = self.figure.add_subplot(111)
        self.chart_canvas = FigureCanvasQTAgg(self.figure)
        self.set_metric("Mean Accuracy")
        return self.chart_canvas

    def set_metric(self, metric: str) -> None:
        if metric not in {"Mean Accuracy", "Mean Macro F1"}:
            raise ValueError(f"Bilinmeyen metrik: {metric}")
        if not hasattr(self, "axis"):
            return
        self.active_metric = metric
        self.metric_buttons[metric].setChecked(True)
        label = "Accuracy" if metric == "Mean Accuracy" else "Macro F1"
        self.chart_title.setText(f"{label} karşılaştırması")
        axis = self.axis
        axis.clear()
        pivot = self.results.pivot(index="Model", columns="Deney", values=metric) * 100
        order = ["14 özellik", "16 özellik", "17 iç özellik (BKİ)"]
        models = ["Decision Tree", "Logistic Regression", "Random Forest"]
        pivot = pivot.reindex(index=models, columns=order)
        width = 0.23
        colors = ["#D8E3DE", COLORS["pastel"], COLORS["primary"]]
        positions = list(range(len(models)))
        for experiment_index, (experiment, color) in enumerate(zip(order, colors)):
            offset = (experiment_index - 1) * width
            bars = axis.bar(
                [position + offset for position in positions],
                pivot[experiment].tolist(),
                width=width,
                color=color,
                label=experiment,
            )
            axis.bar_label(
                bars,
                labels=[f"%{bar.get_height():.2f}".replace(".", ",") for bar in bars],
                padding=2,
                fontsize=6.5,
                rotation=90,
            )
        axis.set_xticks(positions)
        axis.set_xticklabels(models)
        axis.set_ylim(0, 100)
        axis.set_xlabel("")
        axis.set_ylabel(f"{label} (%)")
        axis.tick_params(axis="x", rotation=18, labelsize=8)
        axis.tick_params(axis="y", labelsize=8)
        axis.grid(axis="y", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.legend(
            title="Deney",
            fontsize=7,
            title_fontsize=8,
            frameon=False,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.17),
            ncol=3,
        )
        self.figure.tight_layout(pad=0.8, rect=(0, 0.10, 1, 1))
        self.chart_canvas.draw_idle()
