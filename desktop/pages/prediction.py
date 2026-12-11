"""16 girdili obezite düzeyi tahmin sayfası."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import QSignalBlocker, Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from desktop.widgets import Card, PageHeader, button_row, muted_label, section_title
from model.predict import assess_profile_support, get_model_metadata, predict_obesity


CLASS_TR = {
    "Insufficient_Weight": "Yetersiz kilo",
    "Normal_Weight": "Normal kilo",
    "Overweight_Level_I": "Fazla kilolu · Seviye I",
    "Overweight_Level_II": "Fazla kilolu · Seviye II",
    "Obesity_Type_I": "Obezite Tip I",
    "Obesity_Type_II": "Obezite Tip II",
    "Obesity_Type_III": "Obezite Tip III",
}
DISPLAY = {
    "Female": "Kadın",
    "Male": "Erkek",
    "yes": "Evet",
    "no": "Hayır / Hiç",
    "Sometimes": "Bazen",
    "Frequently": "Sık sık",
    "Always": "Her zaman",
    "Public_Transportation": "Toplu taşıma",
    "Walking": "Yürüyerek",
    "Automobile": "Otomobil",
    "Motorbike": "Motosiklet",
    "Bike": "Bisiklet",
}
DEFAULTS = {
    "Gender": "Female",
    "Age": 22,
    "Height": 1.70,
    "Weight": 70.0,
    "family_history_with_overweight": "yes",
    "FAVC": "yes",
    "FCVC": 2.0,
    "NCP": 3.0,
    "CAEC": "Sometimes",
    "SMOKE": "no",
    "CH2O": 2.0,
    "SCC": "no",
    "FAF": 1.0,
    "TUE": 1.0,
    "CALC": "no",
    "MTRANS": "Public_Transportation",
}

FIELD_HELP = {
    "FCVC": "Sebze tüketim sıklığı: 1 = hiç, 2 = bazen, 3 = her zaman.",
    "CH2O": "Günlük su tüketimi: 1 = 1 litreden az, 2 = 1–2 litre, 3 = 2 litreden fazla.",
    "FAF": "Fiziksel aktivite sıklığı: 0 = yok, 1 = haftada 1–2 gün, 2 = haftada 2–4 gün, 3 = haftada 4–5 gün.",
    "TUE": "Teknolojik cihaz kullanımı: 0 = günde 0–2 saat, 1 = 3–5 saat, 2 = 5 saatten fazla.",
}


class PredictionPage(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("predictionPage")
        self.metadata = get_model_metadata()
        self.input_widgets: dict[str, QWidget] = {}
        self.analysis_completed = False

        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 16)
        root.setSpacing(9)
        root.addWidget(
            PageHeader(
                "Obezite Düzeyi Tahmini",
                "16 kullanıcı girdisi · BKİ model Pipeline’ında otomatik hesaplanır",
            )
        )

        medical = QLabel(
            "Bu uygulama tıbbi teşhis aracı değildir. Sonuç, akademik makine öğrenmesi modelinin çıktısıdır."
        )
        medical.setObjectName("infoBox")
        medical.setWordWrap(True)
        root.addWidget(medical)

        scroll = QScrollArea()
        self.form_scroll = scroll
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        form_host = QWidget()
        form_grid = QGridLayout(form_host)
        form_grid.setContentsMargins(0, 2, 0, 2)
        form_grid.setHorizontalSpacing(12)
        form_grid.setVerticalSpacing(10)

        personal = self._group_card(
            "Kişisel bilgiler",
            [
                ("Gender", "Cinsiyet"),
                ("Age", "Yaş"),
                ("Height", "Boy (metre)"),
                ("Weight", "Kilo (kg)"),
                ("family_history_with_overweight", "Ailede fazla kilo öyküsü"),
            ],
        )
        nutrition = self._group_card(
            "Beslenme alışkanlıkları",
            [
                ("FAVC", "Yüksek kalorili yiyecek"),
                ("FCVC", "Sebze tüketimi (1–3)"),
                ("NCP", "Ana öğün sayısı"),
                ("CAEC", "Öğün arası atıştırma"),
                ("CH2O", "Su tüketimi (1–3)"),
                ("CALC", "Alkol tüketimi"),
            ],
        )
        activity = self._group_card(
            "Fiziksel aktivite",
            [("FAF", "Aktivite sıklığı (0–3)"), ("TUE", "Teknoloji kullanımı (0–2)")],
        )
        lifestyle = self._group_card(
            "Yaşam tarzı",
            [
                ("SMOKE", "Sigara kullanımı"),
                ("SCC", "Kalori takibi"),
                ("MTRANS", "Ulaşım türü"),
            ],
        )
        form_grid.addWidget(personal, 0, 0)
        form_grid.addWidget(nutrition, 0, 1)
        form_grid.addWidget(activity, 1, 0)
        form_grid.addWidget(lifestyle, 1, 1)
        code_guide = QLabel(
            "Kodlama rehberi  ·  Sebze: 1 hiç, 2 bazen, 3 her zaman   |   "
            "Su: 1 <1 L, 2 1–2 L, 3 >2 L\n"
            "Aktivite: 0 yok, 1 haftada 1–2 gün, 2 haftada 2–4 gün, 3 haftada 4–5 gün   |   "
            "Teknoloji: 0 günde 0–2 saat, 1 günde 3–5 saat, 2 günde >5 saat"
        )
        code_guide.setObjectName("infoBox")
        code_guide.setAccessibleName("Sayısal kodlama rehberi")
        code_guide.setTextFormat(Qt.TextFormat.PlainText)
        code_guide.setWordWrap(True)
        form_grid.addWidget(code_guide, 2, 0, 1, 2)
        form_grid.setColumnStretch(0, 1)
        form_grid.setColumnStretch(1, 1)
        scroll.setWidget(form_host)
        root.addWidget(scroll, 1)

        self.support_message = QLabel("")
        self.support_message.setWordWrap(True)
        self.support_message.setMinimumHeight(38)
        self.support_message.setAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)
        self.support_message.hide()
        root.addWidget(self.support_message)

        results = QHBoxLayout()
        results.setSpacing(10)
        prediction_card = Card()
        prediction_card.setObjectName("resultCard")
        prediction_card.layout.addWidget(muted_label("MODEL TAHMİNİ", wrap=False))
        self.prediction_value = QLabel("Analiz bekleniyor")
        self.prediction_value.setObjectName("resultValue")
        self.prediction_value.setAccessibleName("Model tahmini")
        prediction_card.layout.addWidget(self.prediction_value)
        prediction_card.layout.addWidget(muted_label("BKİ kuralıyla değiştirilmez."))
        results.addWidget(prediction_card, 1)

        bmi_card = Card()
        bmi_card.setObjectName("resultCard")
        bmi_card.layout.addWidget(muted_label("BKİ REFERANSI", wrap=False))
        self.bmi_value = QLabel("—")
        self.bmi_value.setObjectName("resultValue")
        self.bmi_value.setAccessibleName("BKİ referansı")
        bmi_card.layout.addWidget(self.bmi_value)
        bmi_card.layout.addWidget(muted_label("Model tahmininden ayrı yetişkin referansı."))
        results.addWidget(bmi_card, 1)

        self.analyze_button = QPushButton("Analiz Et")
        self.analyze_button.setObjectName("primaryButton")
        self.analyze_button.setAccessibleName("Analiz Et")
        self.analyze_button.clicked.connect(self.analyze)
        self.clear_button = QPushButton("Formu Temizle")
        self.clear_button.setObjectName("secondaryButton")
        self.clear_button.setAccessibleName("Formu Temizle")
        self.clear_button.clicked.connect(self.reset_form)
        result_column = QVBoxLayout()
        result_column.addLayout(results)
        result_column.addWidget(button_row(self.clear_button, self.analyze_button))
        root.addLayout(result_column)
        self.reset_form()

    def _group_card(self, title: str, fields: list[tuple[str, str]]) -> Card:
        card = Card()
        card.layout.setContentsMargins(14, 11, 14, 11)
        card.layout.setSpacing(6)
        card.layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        card.layout.addWidget(section_title(title))
        form = QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(5)
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        for feature, label in fields:
            widget = self._create_widget(feature)
            label_widget = QLabel(label)
            label_widget.setObjectName("formLabel")
            if feature in FIELD_HELP:
                label_widget.setText(f"{label}  ⓘ")
                label_widget.setToolTip(FIELD_HELP[feature])
                widget.setToolTip(FIELD_HELP[feature])
            form.addRow(label_widget, widget)
        card.layout.addLayout(form)
        return card

    def _create_widget(self, feature: str) -> QWidget:
        if feature in self.metadata["categorical_features"]:
            widget = QComboBox()
            for raw in self.metadata["categorical_options"][feature]:
                widget.addItem(DISPLAY.get(raw, raw), raw)
            widget.currentIndexChanged.connect(self._input_changed)
        else:
            bounds = self.metadata["numeric_bounds"][feature]
            if feature == "Age":
                widget = QSpinBox()
                widget.setRange(int(bounds["min"]), int(bounds["max"]))
                widget.valueChanged.connect(self._input_changed)
            else:
                widget = QDoubleSpinBox()
                widget.setRange(float(bounds["min"]), float(bounds["max"]))
                widget.setDecimals(2 if feature in {"Height", "Weight"} else 1)
                widget.setSingleStep(0.01 if feature == "Height" else 0.5)
                widget.valueChanged.connect(self._input_changed)
        widget.setObjectName(f"input_{feature}")
        widget.setAccessibleName(feature)
        self.input_widgets[feature] = widget
        return widget

    def values(self) -> dict[str, Any]:
        values: dict[str, Any] = {}
        for feature in self.metadata["feature_names"]:
            widget = self.input_widgets[feature]
            if isinstance(widget, QComboBox):
                values[feature] = widget.currentData()
            else:
                values[feature] = widget.value()
        return values

    def set_values(self, values: dict[str, Any]) -> None:
        for feature, value in values.items():
            if feature not in self.input_widgets:
                continue
            widget = self.input_widgets[feature]
            blocker = QSignalBlocker(widget)
            if isinstance(widget, QComboBox):
                index = widget.findData(value)
                if index >= 0:
                    widget.setCurrentIndex(index)
            else:
                widget.setValue(value)
            del blocker
        self._input_changed()

    def reset_form(self) -> None:
        self.set_values(DEFAULTS)
        self.clear_result()
        self._update_bmi_reference()

    def clear_result(self) -> None:
        self.analysis_completed = False
        self.prediction_value.setText("Analiz bekleniyor")
        self.support_message.clear()
        self.support_message.hide()

    def _input_changed(self, *_: Any) -> None:
        self.clear_result()
        self._update_bmi_reference()

    def _update_bmi_reference(self) -> None:
        if "Height" not in self.input_widgets or "Weight" not in self.input_widgets:
            return
        height = float(self.input_widgets["Height"].value())
        weight = float(self.input_widgets["Weight"].value())
        bmi = weight / height**2
        if bmi < 18.5:
            category = "Yetersiz kilo"
        elif bmi < 25:
            category = "Normal aralık"
        elif bmi < 30:
            category = "Fazla kilolu"
        elif bmi < 35:
            category = "Obezite Tip I"
        elif bmi < 40:
            category = "Obezite Tip II"
        else:
            category = "Obezite Tip III"
        self.bmi_value.setText(f"{bmi:.1f} · {category}")

    def analyze(self) -> None:
        values = self.values()
        try:
            prediction = predict_obesity(values)
            support = assess_profile_support(values)
        except (TypeError, ValueError, OSError) as error:
            self.prediction_value.setText("Girdi doğrulanamadı")
            self.support_message.setObjectName("warningBox")
            self.support_message.setText(str(error))
            self.support_message.style().unpolish(self.support_message)
            self.support_message.style().polish(self.support_message)
            self.support_message.show()
            return

        self.prediction_value.setText(CLASS_TR.get(prediction, prediction))
        self.analysis_completed = True
        if support["status"] == "far":
            self.support_message.setObjectName("warningBox")
            self.support_message.setText(
                "Bu profil eğitim verisinin ortak dağılımından uzaktır. Sonucu temkinli yorumlayın; "
                "uyarı model tahminini değiştirmez."
            )
            self.support_message.show()
        elif support["status"] == "unusual":
            self.support_message.setObjectName("infoBox")
            self.support_message.setText(
                "Bu profil eğitim verisinde görece az temsil edilmektedir. Bilgi amaçlıdır; tahmini değiştirmez."
            )
            self.support_message.show()
        else:
            self.support_message.hide()
        self.support_message.style().unpolish(self.support_message)
        self.support_message.style().polish(self.support_message)
