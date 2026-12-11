"""Yerel SVG logodan çok çözünürlüklü Windows ICO dosyası üretir."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage, QPainter
from PySide6.QtSvg import QSvgRenderer


ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "desktop" / "assets" / "logo.svg"
OUTPUT = ROOT / "desktop" / "assets" / "lifebalance.ico"
SIZES = (16, 24, 32, 48, 64, 128, 256)


def render_svg(size: int) -> Image.Image:
    renderer = QSvgRenderer(str(SOURCE))
    if not renderer.isValid():
        raise RuntimeError(f"SVG logo yüklenemedi: {SOURCE}")
    canvas = QImage(size, size, QImage.Format.Format_ARGB32)
    canvas.fill(QColor(Qt.GlobalColor.transparent))
    painter = QPainter(canvas)
    renderer.render(painter)
    painter.end()
    rgba = canvas.convertToFormat(QImage.Format.Format_RGBA8888)
    return Image.frombytes("RGBA", (size, size), bytes(rgba.bits()))


def main() -> None:
    images = [render_svg(size) for size in SIZES]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    images[-1].save(OUTPUT, format="ICO", append_images=images[:-1], sizes=[(s, s) for s in SIZES])
    print(f"ICO oluşturuldu: {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
