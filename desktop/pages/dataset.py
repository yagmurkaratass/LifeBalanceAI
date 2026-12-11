"""Veri Seti Bilgileri sayfası."""

from __future__ import annotations

import pandas as pd
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QHeaderView,
    QHBoxLayout,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from desktop.paths import resource_path
from desktop.widgets import Card, PageHeader, StatCard, muted_label, section_title


CLASS_ROWS = [
    ("Yetersiz kilo", "Insufficient_Weight"),
    ("Normal kilo", "Normal_Weight"),
    ("Fazla kilolu I", "Overweight_Level_I"),
    ("Fazla kilolu II", "Overweight_Level_II"),
    ("Obezite Tip I", "Obesity_Type_I"),
    ("Obezite Tip II", "Obesity_Type_II"),
    ("Obezite Tip III", "Obesity_Type_III"),
]


FEATURE_GROUPS = {
    "Kişisel Bilgiler": [
        ("Gender", "Cinsiyet", "Kategorik"),
        ("Age", "Yaş", "Sayısal"),
        ("Height", "Boy (metre)", "Sayısal"),
        ("Weight", "Kilo (kg)", "Sayısal"),
        ("family_history_with_overweight", "Ailede fazla kilo öyküsü", "Kategorik"),
    ],
    "Beslenme": [
        ("FAVC", "Yüksek kalorili yiyecek tüketimi", "Kategorik"),
        ("FCVC", "Sebze tüketim sıklığı", "Sayısal"),
        ("NCP", "Ana öğün sayısı", "Sayısal"),
        ("CAEC", "Öğün arası atıştırma", "Kategorik"),
        ("CH2O", "Su tüketimi", "Sayısal"),
        ("CALC", "Alkol tüketimi", "Kategorik"),
    ],
    "Yaşam Tarzı": [
        ("SMOKE", "Sigara kullanımı", "Kategorik"),
        ("SCC", "Kalori takibi", "Kategorik"),
        ("FAF", "Fiziksel aktivite", "Sayısal"),
        ("TUE", "Teknoloji kullanımı", "Sayısal"),
        ("MTRANS", "Ulaşım türü", "Kategorik"),
    ],
}


class DatasetPage(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("datasetPage")
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 16)
        root.setSpacing(12)
        root.addWidget(PageHeader("Veri Seti Bilgileri", "UCI 544 · kaynak, kalite ve 16 giriş özelliği"))

        stats = QHBoxLayout()
        stats.setSpacing(10)
        for value, label in [
            ("2.111", "Orijinal kayıt"),
            ("2.087", "Temiz kayıt"),
            ("24", "Kaldırılan tekrar"),
            ("0", "Eksik değer"),
        ]:
            stats.addWidget(StatCard(value, label), 1)
        root.addLayout(stats)

        content = QHBoxLayout()
        content.setSpacing(12)
        table_card = Card()
        table_card.layout.addWidget(section_title("Özellik sözlüğü"))
        tabs = QTabWidget()
        tabs.setObjectName("featureTabs")
        tabs.setMaximumHeight(235)
        for group_name, rows in FEATURE_GROUPS.items():
            table = QTableWidget(len(rows), 3)
            table.setHorizontalHeaderLabels(["Sütun", "Anlam", "Tür"])
            table.setAlternatingRowColors(True)
            table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
            table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
            table.verticalHeader().setVisible(False)
            header = table.horizontalHeader()
            header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
            for row_index, values in enumerate(rows):
                for column_index, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
                    table.setItem(row_index, column_index, item)
            table.resizeRowsToContents()
            tabs.addTab(table, group_name)
        table_card.layout.addWidget(tabs)
        table_card.layout.addWidget(section_title("Hedef sınıf kayıtları"))
        table_card.layout.addWidget(
            muted_label("Orijinal 2.111 kayıt ve exact tekrarları kaldırılmış 2.087 temiz kayıt ayrı gösterilir.")
        )
        class_table = self._build_class_table()
        table_card.layout.addWidget(class_table, 1)
        content.addWidget(table_card, 3)

        info_card = Card(soft=True)
        info_card.layout.addWidget(section_title("Kaynak ve lisans"))
        info_card.layout.addWidget(
            muted_label(
                "Estimation of Obesity Levels Based on Eating Habits and Physical Condition\n\n"
                "UCI Machine Learning Repository · Dataset 544\nDOI: 10.24432/C5H31Z\n\n"
                "Lisans: Creative Commons Attribution 4.0 International (CC BY 4.0)"
            )
        )
        info_card.layout.addWidget(section_title("Bilimsel not"))
        info_card.layout.addWidget(
            muted_label(
                "Kayıtların yaklaşık %77’si sentetiktir. Hedef sınıflar boy ve kilodan türeyen "
                "BKİ ile yakından ilişkilidir. Sonuçlar tüm topluma genellenemez."
            )
        )
        info_card.layout.addStretch(1)
        content.addWidget(info_card, 1)
        root.addLayout(content, 1)

    @staticmethod
    def _build_class_table() -> QTableWidget:
        data = pd.read_csv(resource_path("data", "ObesityDataSet_raw_and_data_sinthetic.csv"))
        clean = data.drop_duplicates(keep="first")
        original_counts = data["NObeyesdad"].value_counts()
        clean_counts = clean["NObeyesdad"].value_counts()
        table = QTableWidget(len(CLASS_ROWS), 3)
        table.setObjectName("classCountTable")
        table.setHorizontalHeaderLabels(["Hedef sınıf", "Orijinal (2.111)", "Temiz (2.087)"])
        table.setAlternatingRowColors(True)
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.setSelectionMode(QTableWidget.SelectionMode.NoSelection)
        table.verticalHeader().setVisible(False)
        header = table.horizontalHeader()
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        for row_index, (label, raw_class) in enumerate(CLASS_ROWS):
            values = [label, int(original_counts[raw_class]), int(clean_counts[raw_class])]
            for column_index, value in enumerate(values):
                item = QTableWidgetItem(str(value))
                alignment = Qt.AlignmentFlag.AlignVCenter
                alignment |= Qt.AlignmentFlag.AlignLeft if column_index == 0 else Qt.AlignmentFlag.AlignCenter
                item.setTextAlignment(alignment)
                table.setItem(row_index, column_index, item)
        table.resizeRowsToContents()
        return table
