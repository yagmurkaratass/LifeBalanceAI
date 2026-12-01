"""Kayıtlı deney CSV'lerinden rapor ve sunum grafikleri üretir."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Iterable

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "lifebalanceai_matplotlib"),
)

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


RESULTS_DIR = Path(__file__).resolve().parent / "final_results"
FIGURES_DIR = RESULTS_DIR / "figures"

SUMMARY_CSV = RESULTS_DIR / "robust_nested_summary.csv"
CONFUSION_CSV = RESULTS_DIR / "robust_nested_confusion_matrices.csv"
TUNING_CSV = RESULTS_DIR / "training_cv_candidate_evidence.csv"
MANUAL_RF_CSV = RESULTS_DIR / "manual_profile_predictions.csv"
MANUAL_LOGISTIC_CSV = RESULTS_DIR / "final_logistic_manual_predictions.csv"

ALL_FEATURES = "Duplicate-aware - all 16 features"
NO_HEIGHT_WEIGHT = "Duplicate-aware - no Height/Weight"
MODEL_ORDER = ["Logistic Regression", "Decision Tree", "Random Forest"]
EXPERIMENT_LABELS = {
    ALL_FEATURES: "Boy/kilo dahil",
    NO_HEIGHT_WEIGHT: "Boy/kilo hariç",
}
MODEL_LABELS = {
    "Logistic Regression": "Logistic Regression",
    "Decision Tree": "Decision Tree",
    "Random Forest": "Random Forest",
}
CLASS_ORDER = [
    "Insufficient_Weight",
    "Normal_Weight",
    "Overweight_Level_I",
    "Overweight_Level_II",
    "Obesity_Type_I",
    "Obesity_Type_II",
    "Obesity_Type_III",
]
CLASS_LABELS = {
    "Insufficient_Weight": "Yetersiz kilo",
    "Normal_Weight": "Normal kilo",
    "Overweight_Level_I": "Fazla kilo I",
    "Overweight_Level_II": "Fazla kilo II",
    "Obesity_Type_I": "Obezite I",
    "Obesity_Type_II": "Obezite II",
    "Obesity_Type_III": "Obezite III",
}

PRIMARY = "#233B50"
SECONDARY = "#336B87"
ACCENT = "#A5793F"
LIGHT = "#DCE6EC"
GRID = "#D9D9D9"


def configure_style() -> None:
    """Tüm görseller için tutarlı akademik stili ayarlar."""
    sns.set_theme(style="whitegrid")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 8.5,
            "axes.titlesize": 11,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "figure.titlesize": 12,
            "axes.edgecolor": "#555555",
            "axes.linewidth": 0.7,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "grid.alpha": 0.75,
            "svg.fonttype": "none",
        }
    )


def require_columns(frame: pd.DataFrame, columns: Iterable[str], source: Path) -> None:
    """Kaynak CSV'nin gerekli sütunları içerdiğini doğrular."""
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"{source.name} içinde eksik sütunlar: {', '.join(missing)}")


def save_figure(fig: plt.Figure, stem: str) -> tuple[Path, Path]:
    """Bir figürü 300 DPI PNG ve vektörel SVG olarak kaydeder."""
    png_path = FIGURES_DIR / f"{stem}.png"
    svg_path = FIGURES_DIR / f"{stem}.svg"
    fig.savefig(png_path, dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(svg_path, format="svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return png_path, svg_path


def add_protocol_note(fig: plt.Figure, text: str) -> None:
    """Bilimsel protokol notunu figürün altına ekler."""
    fig.text(0.01, 0.015, text, ha="left", va="bottom", fontsize=6.5, color="#444444")


def add_percent_labels(ax: plt.Axes, bars) -> None:
    """Sütunların üzerine yüzde değerlerini yazar."""
    ax.bar_label(
        bars,
        labels=[f"%{bar.get_height() * 100:.1f}" for bar in bars],
        padding=3,
        fontsize=7.5,
    )


def comparison_bar_chart(
    summary: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    stem: str,
) -> tuple[Path, Path]:
    """Boy/kilo dahil ve hariç deneyleri gruplanmış sütunlarla karşılaştırır."""
    pivot = summary.pivot(index="Model", columns="Experiment", values=metric).reindex(MODEL_ORDER)
    x = np.arange(len(MODEL_ORDER))
    width = 0.34

    fig, ax = plt.subplots(figsize=(7.16, 3.75))
    bars_all = ax.bar(
        x - width / 2,
        pivot[ALL_FEATURES],
        width,
        label=EXPERIMENT_LABELS[ALL_FEATURES],
        color=PRIMARY,
    )
    bars_without = ax.bar(
        x + width / 2,
        pivot[NO_HEIGHT_WEIGHT],
        width,
        label=EXPERIMENT_LABELS[NO_HEIGHT_WEIGHT],
        color=ACCENT,
    )
    add_percent_labels(ax, bars_all)
    add_percent_labels(ax, bars_without)
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Algoritma")
    ax.set_xticks(x, [MODEL_LABELS[name] for name in MODEL_ORDER])
    ax.set_ylim(0.50, 1.02)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(loc="lower left", frameon=True)
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    add_protocol_note(
        fig,
        "Duplicate-aware nested CV iç doğrulamasıdır; harici veya klinik doğrulama değildir.",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save_figure(fig, stem)


def confusion_matrix_chart(
    confusion: pd.DataFrame,
    experiment: str,
    model: str,
    title: str,
    stem: str,
) -> tuple[Path, Path]:
    """Kayıtlı toplu out-of-fold confusion matrix sayımlarını çizer."""
    selected = confusion.loc[
        confusion["Experiment"].eq(experiment) & confusion["Model"].eq(model)
    ]
    matrix = (
        selected.pivot(index="Actual", columns="Predicted", values="Count")
        .reindex(index=CLASS_ORDER, columns=CLASS_ORDER)
        .fillna(0)
        .astype(int)
    )
    if matrix.to_numpy().sum() == 0:
        raise ValueError(f"Confusion matrix bulunamadı: {experiment} / {model}")

    fig, ax = plt.subplots(figsize=(7.16, 5.35))
    sns.heatmap(
        matrix,
        annot=True,
        fmt="d",
        cmap=sns.light_palette(SECONDARY, as_cmap=True),
        cbar_kws={"label": "Kayıt sayısı"},
        linewidths=0.4,
        linecolor="white",
        square=True,
        ax=ax,
    )
    ax.set_title(title, fontweight="bold", pad=10)
    ax.set_xlabel("Tahmin edilen sınıf")
    ax.set_ylabel("Gerçek sınıf")
    ax.set_xticklabels([CLASS_LABELS[name] for name in CLASS_ORDER], rotation=35, ha="right")
    ax.set_yticklabels([CLASS_LABELS[name] for name in CLASS_ORDER], rotation=0)
    add_protocol_note(
        fig,
        "Beş dış fold'un birleştirilmiş OOF sayımlarıdır; bağımsız test veya klinik kanıt değildir.",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    return save_figure(fig, stem)


def tuning_before_after_chart(evidence: pd.DataFrame) -> tuple[Path, Path]:
    """CSV'de aynı protokolle bulunan tek tam önce/sonra çiftini gösterir."""
    candidate_names = [
        "Baseline Random Forest - no Height/Weight",
        "Optimized Random Forest - no Height/Weight",
    ]
    selected = evidence.set_index("Candidate").reindex(candidate_names)
    if selected["CV Macro F1"].isna().any():
        raise ValueError("Boy/kilo hariç Random Forest önce/sonra sonuçları eksik.")

    values = selected["CV Macro F1"].to_numpy(dtype=float)
    labels = ["Optimizasyon öncesi", "Optimizasyon sonrası"]
    colors = [SECONDARY, ACCENT]
    fig, ax = plt.subplots(figsize=(5.1, 3.65))
    bars = ax.bar(labels, values, color=colors, width=0.58)
    add_percent_labels(ax, bars)
    difference = values[1] - values[0]
    ax.text(
        0.5,
        min(values) - 0.025,
        f"Fark: {difference * 100:+.2f} yüzde puan",
        ha="center",
        va="top",
        fontsize=8,
        color="#333333",
    )
    ax.set_title("Boy/Kilo Hariç Rastgele Orman: Hiperparametre Optimizasyonu", fontweight="bold")
    ax.set_ylabel("CV Macro F1")
    ax.set_ylim(0.76, 0.87)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    add_protocol_note(
        fig,
        "Aynı %80 eğitim verisindeki 5 katlı stratified CV sonuçlarıdır. Optimizasyon iyileşme sağlamamıştır.",
    )
    fig.tight_layout(rect=(0, 0.10, 1, 1))
    return save_figure(fig, "05_hyperparameter_before_after_macro_f1")


def class_metric_chart(confusion: pd.DataFrame) -> tuple[Path, Path]:
    """Kayıtlı OOF confusion matrix sayımlarından sınıf metriklerini türetir."""
    selected = confusion.loc[
        confusion["Experiment"].eq(ALL_FEATURES)
        & confusion["Model"].eq("Logistic Regression")
    ]
    matrix = (
        selected.pivot(index="Actual", columns="Predicted", values="Count")
        .reindex(index=CLASS_ORDER, columns=CLASS_ORDER)
        .fillna(0)
        .to_numpy(dtype=float)
    )
    true_positive = np.diag(matrix)
    precision = np.divide(
        true_positive,
        matrix.sum(axis=0),
        out=np.zeros_like(true_positive),
        where=matrix.sum(axis=0) != 0,
    )
    recall = np.divide(
        true_positive,
        matrix.sum(axis=1),
        out=np.zeros_like(true_positive),
        where=matrix.sum(axis=1) != 0,
    )
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(true_positive),
        where=(precision + recall) != 0,
    )

    x = np.arange(len(CLASS_ORDER))
    width = 0.25
    fig, ax = plt.subplots(figsize=(7.16, 4.15))
    ax.bar(x - width, precision, width, label="Kesinlik", color=PRIMARY)
    ax.bar(x, recall, width, label="Duyarlılık", color=SECONDARY)
    ax.bar(x + width, f1, width, label="F1", color=ACCENT)
    for index, value in enumerate(f1):
        ax.text(index + width, value + 0.006, f"{value:.2f}", ha="center", va="bottom", fontsize=6.5)
    ax.set_title("Nihai Lojistik Regresyon: Sınıf Bazlı Performans", fontweight="bold")
    ax.set_xlabel("Obezite sınıfı")
    ax.set_ylabel("Skor")
    ax.set_xticks(x, [CLASS_LABELS[name] for name in CLASS_ORDER], rotation=30, ha="right")
    ax.set_ylim(0.78, 1.015)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.legend(ncol=3, loc="lower left")
    ax.grid(axis="x", visible=False)
    sns.despine(ax=ax)
    add_protocol_note(
        fig,
        "Metrikler kayıtlı nested-CV OOF confusion matrix sayımlarından türetilmiştir; model yeniden çalıştırılmamıştır.",
    )
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    return save_figure(fig, "06_logistic_class_metrics")


def nested_cv_error_bars(summary: pd.DataFrame) -> tuple[Path, Path]:
    """Nested CV ortalamalarını standart sapma hata çubuklarıyla gösterir."""
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 3.75), sharey=True)
    x = np.arange(len(MODEL_ORDER))
    offsets = [-0.11, 0.11]
    metric_specs = [
        ("Mean Accuracy", "Accuracy Std", "Doğruluk", PRIMARY),
        ("Mean Macro F1", "Macro F1 Std", "Macro F1", ACCENT),
    ]

    for ax, experiment in zip(axes, [ALL_FEATURES, NO_HEIGHT_WEIGHT]):
        selected = summary.loc[summary["Experiment"].eq(experiment)].set_index("Model").reindex(MODEL_ORDER)
        for offset, (mean_col, std_col, label, color) in zip(offsets, metric_specs):
            ax.errorbar(
                x + offset,
                selected[mean_col],
                yerr=selected[std_col],
                fmt="o",
                markersize=5,
                capsize=3,
                elinewidth=1.1,
                color=color,
                label=label,
            )
        ax.set_title(EXPERIMENT_LABELS[experiment], fontweight="bold", fontsize=9.5)
        ax.set_xticks(x, ["LR", "DT", "RF"])
        ax.set_xlabel("Algoritma")
        ax.grid(axis="x", visible=False)
        sns.despine(ax=ax)

    axes[0].set_ylabel("Nested CV skoru (ortalama ± std)")
    axes[0].set_ylim(0.54, 0.99)
    axes[0].yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    axes[1].legend(loc="lower right")
    fig.suptitle("İç İçe Çapraz Doğrulama Sonuçları ve Katlar Arası Değişkenlik", fontweight="bold")
    add_protocol_note(
        fig,
        "Hata çubukları 5 dış fold arasındaki standart sapmayı gösterir; harici doğrulama değildir.",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.93))
    return save_figure(fig, "07_nested_cv_error_bars")


def manual_profile_table(
    manual_rf: pd.DataFrame,
    manual_logistic: pd.DataFrame,
) -> tuple[Path, Path]:
    """Eski RF ve nihai Logistic Regression manuel profil tahminlerini karşılaştırır."""
    rf = manual_rf.loc[
        manual_rf["Model"].eq("Current artifact - baseline RF"),
        ["Weight", "BMI", "Prediction"],
    ].rename(columns={"Prediction": "Eski Random Forest"})
    logistic = manual_logistic.loc[
        manual_logistic["Within Training Weight Range"].eq(True),
        ["Weight", "Prediction"],
    ].rename(columns={"Prediction": "Nihai Logistic Regression"})
    merged = rf.merge(logistic, on="Weight", how="inner", validate="one_to_one").sort_values("Weight")
    if merged.empty:
        raise ValueError("Eski RF ve nihai Logistic Regression için ortak manuel profil kaydı yok.")

    rows = []
    for row in merged.itertuples(index=False):
        rf_prediction = getattr(row, "_2")
        logistic_prediction = getattr(row, "_3")
        rows.append(
            [
                f"{row.Weight:g}",
                f"{row.BMI:.1f}",
                CLASS_LABELS.get(rf_prediction, rf_prediction),
                CLASS_LABELS.get(logistic_prediction, logistic_prediction),
                "Aynı" if rf_prediction == logistic_prediction else "Farklı",
            ]
        )

    fig, ax = plt.subplots(figsize=(7.16, 3.45))
    ax.axis("off")
    table = ax.table(
        cellText=rows,
        colLabels=["Kilo (kg)", "BKİ", "Eski Rastgele Orman", "Nihai Lojistik Regresyon", "Sonuç"],
        cellLoc="center",
        colLoc="center",
        loc="center",
        colWidths=[0.11, 0.09, 0.27, 0.31, 0.12],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(7.8)
    table.scale(1, 1.45)
    for (row, column), cell in table.get_celld().items():
        cell.set_edgecolor("#C7C7C7")
        cell.set_linewidth(0.55)
        if row == 0:
            cell.set_facecolor(PRIMARY)
            cell.set_text_props(color="white", fontweight="bold")
        elif row % 2 == 0:
            cell.set_facecolor("#F2F5F7")
        if row > 0 and column == 4 and cell.get_text().get_text() == "Farklı":
            cell.set_facecolor("#F3E3D1")
            cell.set_text_props(fontweight="bold", color="#6B3F1F")
    ax.set_title(
        "Sabit Manuel Profil: Eski Rastgele Orman ve Nihai Lojistik Regresyon",
        fontweight="bold",
        pad=12,
    )
    add_protocol_note(
        fig,
        "Manuel profil bir davranış kontrolüdür; bilimsel performans veya doğruluk ölçümü değildir.",
    )
    fig.tight_layout(rect=(0, 0.08, 1, 0.96))
    return save_figure(fig, "08_manual_profile_comparison_table")


def manifest_row(
    figure_id: int,
    title: str,
    stem: str,
    sources: str,
    protocol: str,
    explanation: str,
    limitation: str,
) -> dict[str, object]:
    """Manifest için tek bir izlenebilirlik kaydı oluşturur."""
    return {
        "Grafik No": figure_id,
        "Başlık": title,
        "PNG": f"{stem}.png",
        "SVG": f"{stem}.svg",
        "Kaynak CSV": sources,
        "Değerlendirme Protokolü": protocol,
        "Bilimsel Açıklama": explanation,
        "Sınırlılık": limitation,
    }


def main() -> None:
    """Sekiz bilimsel görseli ve kaynak manifestini üretir."""
    configure_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    summary = pd.read_csv(SUMMARY_CSV)
    confusion = pd.read_csv(CONFUSION_CSV)
    tuning = pd.read_csv(TUNING_CSV)
    manual_rf = pd.read_csv(MANUAL_RF_CSV)
    manual_logistic = pd.read_csv(MANUAL_LOGISTIC_CSV)

    require_columns(
        summary,
        [
            "Experiment", "Model", "Mean Accuracy", "Accuracy Std",
            "Mean Macro F1", "Macro F1 Std",
        ],
        SUMMARY_CSV,
    )
    require_columns(confusion, ["Experiment", "Model", "Actual", "Predicted", "Count"], CONFUSION_CSV)
    require_columns(tuning, ["Candidate", "CV Macro F1"], TUNING_CSV)
    require_columns(manual_rf, ["Model", "Weight", "BMI", "Prediction"], MANUAL_RF_CSV)
    require_columns(
        manual_logistic,
        ["Weight", "BMI", "Within Training Weight Range", "Prediction"],
        MANUAL_LOGISTIC_CSV,
    )

    comparison_bar_chart(
        summary,
        "Mean Accuracy",
        "Tekrara Duyarlı İç İçe Çapraz Doğrulamada Doğruluk Karşılaştırması",
        "Ortalama doğruluk",
        "01_accuracy_comparison",
    )
    comparison_bar_chart(
        summary,
        "Mean Macro F1",
        "Tekrara Duyarlı İç İçe Çapraz Doğrulamada Makro F1 Karşılaştırması",
        "Ortalama Makro F1",
        "02_macro_f1_comparison",
    )
    confusion_matrix_chart(
        confusion,
        ALL_FEATURES,
        "Logistic Regression",
        "Nihai Lojistik Regresyon: İç İçe Çapraz Doğrulama Karmaşıklık Matrisi",
        "03_logistic_confusion_matrix",
    )
    confusion_matrix_chart(
        confusion,
        NO_HEIGHT_WEIGHT,
        "Random Forest",
        "Boy/Kilo Hariç Rastgele Orman: İç İçe Çapraz Doğrulama Karmaşıklık Matrisi",
        "04_rf_no_height_weight_confusion_matrix",
    )
    tuning_before_after_chart(tuning)
    class_metric_chart(confusion)
    nested_cv_error_bars(summary)
    manual_profile_table(manual_rf, manual_logistic)

    manifest = pd.DataFrame(
        [
            manifest_row(
                1,
                "Accuracy karşılaştırması",
                "01_accuracy_comparison",
                SUMMARY_CSV.name,
                "Duplicate-aware 5 dış fold nested CV",
                "Üç algoritmanın boy/kilo dahil ve hariç ortalama Accuracy değerlerini karşılaştırır.",
                "İç doğrulamadır; harici veya klinik doğrulama değildir.",
            ),
            manifest_row(
                2,
                "Macro F1 karşılaştırması",
                "02_macro_f1_comparison",
                SUMMARY_CSV.name,
                "Duplicate-aware 5 dış fold nested CV",
                "Sınıflara eşit ağırlık veren Macro F1 ile iki özellik deneyini karşılaştırır.",
                "Veri setinin büyük sentetik bileşeni genellenebilirliği sınırlar.",
            ),
            manifest_row(
                3,
                "Nihai Logistic Regression confusion matrix",
                "03_logistic_confusion_matrix",
                CONFUSION_CSV.name,
                "Duplicate-aware nested CV toplu OOF tahminleri",
                "16 özellikli nihai adayın sınıflar arası karışma yapısını kayıt sayılarıyla gösterir.",
                "Aynı veri üzerindeki iç doğrulama tahminleridir; bağımsız test kanıtı değildir.",
            ),
            manifest_row(
                4,
                "Boy/kilo hariç Random Forest confusion matrix",
                "04_rf_no_height_weight_confusion_matrix",
                CONFUSION_CSV.name,
                "Duplicate-aware nested CV toplu OOF tahminleri",
                "Yaşam tarzı odaklı adayın sınıf bazındaki karışmalarını gösterir.",
                "Boy ve kilo kaldırıldığında hedef sınıfları ayırmak belirgin biçimde zorlaşır.",
            ),
            manifest_row(
                5,
                "Hiperparametre optimizasyonu öncesi ve sonrası",
                "05_hyperparameter_before_after_macro_f1",
                TUNING_CSV.name,
                "%80 eğitim verisinde 5 katlı stratified CV",
                "CSV'de aynı protokolle bulunan boy/kilo hariç Random Forest çiftini karşılaştırır.",
                "Diğer model-deney çiftlerinin eksiksiz önce/sonra değerleri mevcut CSV'lerde yoktur.",
            ),
            manifest_row(
                6,
                "Nihai Logistic Regression sınıf metrikleri",
                "06_logistic_class_metrics",
                CONFUSION_CSV.name,
                "Duplicate-aware nested CV toplu OOF confusion matrix",
                "Precision, Recall ve F1 kayıtlı confusion matrix sayımlarından deterministik olarak türetilir.",
                "Model yeniden çalıştırılmamıştır; sonuçlar harici doğrulama değildir.",
            ),
            manifest_row(
                7,
                "Nested CV standart sapmaları",
                "07_nested_cv_error_bars",
                SUMMARY_CSV.name,
                "Duplicate-aware 5 dış fold nested CV",
                "Accuracy ve Macro F1 ortalamalarını fold'lar arası standart sapmayla birlikte gösterir.",
                "Hata çubukları belirsizlik aralığı değil, fold standart sapmasıdır.",
            ),
            manifest_row(
                8,
                "Manuel profil tahmin karşılaştırması",
                "08_manual_profile_comparison_table",
                f"{MANUAL_RF_CSV.name}; {MANUAL_LOGISTIC_CSV.name}",
                "Sabit kullanıcı profili davranış kontrolü",
                "Ortak kilo değerlerinde eski Random Forest ve nihai Logistic Regression tahminlerini gösterir.",
                "Manuel senaryo bilimsel performans veya model doğruluğu ölçümü değildir.",
            ),
        ]
    )
    manifest_path = FIGURES_DIR / "figure_manifest.csv"
    manifest.to_csv(manifest_path, index=False, encoding="utf-8-sig")

    print(f"Görsel klasörü: {FIGURES_DIR}")
    print("Oluşturulan grafik: 8")
    print("PNG dosyası: 8 (300 DPI)")
    print("SVG dosyası: 8")
    print(f"Manifest: {manifest_path.name} ({len(manifest)} satır)")


if __name__ == "__main__":
    main()
