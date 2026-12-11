"""Geliştirme ve gelecekteki PyInstaller paketi için kaynak yolları."""

from __future__ import annotations

import sys
from pathlib import Path


def project_root() -> Path:
    """Kaynak ağacının veya PyInstaller geçici paket kökünün yolunu döndürür."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)
    return Path(__file__).resolve().parent.parent


def resource_path(*parts: str) -> Path:
    return project_root().joinpath(*parts)


def desktop_asset(name: str) -> Path:
    return resource_path("desktop", "assets", name)
