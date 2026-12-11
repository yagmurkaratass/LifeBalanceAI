"""Gerçek veri setinden üretilen Matplotlib analiz sayfası."""

from __future__ import annotations

import pandas as pd
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import QVBoxLayout, QWidget

from desktop.paths import resource_path
from desktop.theme import COLORS
from desktop.widgets import Card, PageHeader, muted_label


CLASS_ORDER = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]
CLASS_LABELS = [
    "Yetersiz\nkilo",
    "Normal\nkilo",
    "Fazla kilolu\nI",
    "Fazla kilolu\nII",
    "Obezite\nTip I",
    "Obezite\nTip II",
    "Obezite\nTip III",
]


class AnalysisPage(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("analysisPage")
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 16)
        root.setSpacing(10)
        root.addWidget(
            PageHeader(
                "Veri Analizi ve Grafikler",
                "Orijinal yerel UCI veri seti · 2.111 kayıt · keşifsel analiz",
            )
        )
        card = Card()
        card.layout.addWidget(self._build_figure(), 1)
        card.layout.addWidget(
            muted_label(
                "Grafikler 2.111 kayıtlı orijinal veri setinden üretilir; ilişki gösterir, neden-sonuç veya klinik kanıt göstermez. "
                "Veri büyük ölçüde sentetiktir."
            )
        )
        root.addWidget(card, 1)

    def _build_figure(self) -> FigureCanvasQTAgg:
        data = pd.read_csv(resource_path("data", "ObesityDataSet_raw_and_data_sinthetic.csv"))
        data["BMI"] = data["Weight"] / data["Height"].pow(2)
        classes = CLASS_ORDER
        short = CLASS_LABELS
        figure = Figure(figsize=(10, 6), dpi=100, facecolor="white")
        axes = figure.subplots(2, 2)
        self.axes = axes

        counts = data["NObeyesdad"].value_counts().reindex(classes)
        axes[0, 0].bar(short, counts, color=COLORS["primary"])
        axes[0, 0].set_title("Sınıf dağılımı", fontsize=10, weight="bold")
        axes[0, 0].set_xlabel("Hedef sınıf", fontsize=8)
        axes[0, 0].set_ylabel("Kayıt sayısı", fontsize=8)
        axes[0, 0].tick_params(axis="x", labelrotation=0, labelsize=6.5)

        axes[0, 1].hist(data["Age"], bins=20, color=COLORS["pastel"], edgecolor="white")
        axes[0, 1].axvline(data["Age"].median(), color=COLORS["primary"], linewidth=1.5)
        axes[0, 1].set_title("Yaş dağılımı · ortanca 22,8", fontsize=10, weight="bold")
        axes[0, 1].set_xlabel("Yaş", fontsize=8)
        axes[0, 1].set_ylabel("Kayıt sayısı", fontsize=8)

        bmi_groups = [data.loc[data["NObeyesdad"].eq(name), "BMI"] for name in classes]
        box = axes[1, 0].boxplot(bmi_groups, tick_labels=short, patch_artist=True, showfliers=False)
        for patch in box["boxes"]:
            patch.set_facecolor(COLORS["pastel"])
        axes[1, 0].set_title("Sınıfa göre BKİ", fontsize=10, weight="bold")
        axes[1, 0].set_xlabel("Hedef sınıf", fontsize=8)
        axes[1, 0].set_ylabel("BKİ (kg/m²)", fontsize=8)
        axes[1, 0].tick_params(axis="x", labelrotation=0, labelsize=6.5)

        faf_mean = data.groupby("NObeyesdad")["FAF"].mean().reindex(classes)
        axes[1, 1].bar(short, faf_mean, color="#6FAF98")
        axes[1, 1].set_title("Ortalama fiziksel aktivite", fontsize=10, weight="bold")
        axes[1, 1].set_xlabel("Hedef sınıf", fontsize=8)
        axes[1, 1].set_ylabel("Ortalama FAF kodu (0–3)", fontsize=8)
        axes[1, 1].tick_params(axis="x", labelrotation=0, labelsize=6.5)

        for axis in axes.flat:
            axis.grid(axis="y", alpha=0.18)
            axis.spines[["top", "right"]].set_visible(False)
            axis.tick_params(axis="y", labelsize=7)
        figure.tight_layout(pad=1.2)
        return FigureCanvasQTAgg(figure)
