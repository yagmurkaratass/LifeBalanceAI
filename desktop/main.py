"""``python -m desktop.main`` giriş noktası."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

# Bazı Windows otomasyon/uzak masaüstü oturumlarında DirectWrite glifleri
# kare olarak çizilebiliyor. Qt'nin yerel FreeType seçeneği Türkçe metinleri
# tutarlı işler; kullanıcı tarafından verilmiş bir platform ayarını ezmeyiz.
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_PLATFORM", "windows:fontengine=freetype")

from PySide6.QtGui import QFont
from PySide6.QtWidgets import QApplication, QTableWidget

from desktop.theme import apply_light_theme
from desktop.window import MainWindow


def create_application(argv: list[str] | None = None) -> QApplication:
    application = QApplication.instance()
    if application is None:
        application = QApplication(argv if argv is not None else sys.argv)
    application.setApplicationName("LifeBalance AI")
    application.setApplicationVersion("1.0.0")
    application.setOrganizationName("LifeBalance AI")
    application.setFont(QFont("Segoe UI", 10))
    apply_light_theme(application)
    return application


def main() -> int:
    application = create_application()
    if "--package-smoke-test" in sys.argv:
        argument_index = sys.argv.index("--package-smoke-test")
        try:
            output_path = Path(sys.argv[argument_index + 1]).resolve()
        except IndexError as error:
            raise SystemExit("--package-smoke-test için çıktı yolu gereklidir.") from error
        return run_package_smoke_test(application, output_path)
    window = MainWindow()
    window.show()
    return application.exec()


def run_package_smoke_test(application: QApplication, output_path: Path) -> int:
    """Paketlenmiş uygulamanın yerel kaynaklarını ve ana akışını doğrular."""
    window = MainWindow()
    window.show()
    application.processEvents()
    opened_pages: list[str] = []
    for page_key in window.pages:
        window.navigate_to(page_key)
        application.processEvents()
        opened_pages.append(window.current_page_key)

    prediction_page = window.pages["prediction"]
    prediction_page.set_values({"Height": 1.98, "Weight": 130.0})
    prediction_page.analyze()
    application.processEvents()

    dataset_page = window.pages["dataset"]
    model_page = window.pages["models"]
    result = {
        "application": application.applicationName(),
        "version": application.applicationVersion(),
        "frozen": bool(getattr(sys, "frozen", False)),
        "working_directory": str(Path.cwd()),
        "pages": opened_pages,
        "dataset_class_rows": dataset_page.findChild(QTableWidget, "classCountTable").rowCount(),
        "model_result_rows": model_page.results_table.rowCount(),
        "analysis_axes": int(window.pages["analysis"].axes.size),
        "prediction_198cm_130kg": prediction_page.prediction_value.text(),
        "bmi_reference": prediction_page.bmi_value.text(),
        "support_message": prediction_page.support_message.text(),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    window.close()
    application.processEvents()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
