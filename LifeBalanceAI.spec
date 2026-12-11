# -*- mode: python ; coding: utf-8 -*-

from pathlib import Path

from PyInstaller.utils.hooks import collect_submodules


ROOT = Path(SPECPATH)
APP_NAME = "LifeBalance AI"

datas = [
    (str(ROOT / "desktop" / "assets"), "desktop/assets"),
    (str(ROOT / "data" / "ObesityDataSet_raw_and_data_sinthetic.csv"), "data"),
    (str(ROOT / "model" / "artifacts" / "random_forest_bmi_pipeline.joblib"), "model/artifacts"),
    (str(ROOT / "model" / "bmi_experiment_results" / "bmi_nested_summary.csv"), "model/bmi_experiment_results"),
    (str(ROOT / "model" / "final_results" / "robust_nested_summary.csv"), "model/final_results"),
]

hiddenimports = [
    "model.feature_engineering",
    "matplotlib.backends.backend_qtagg",
]
hiddenimports += collect_submodules("sklearn", filter=lambda name: ".tests" not in name)

a = Analysis(
    [str(ROOT / "desktop" / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={"matplotlib": {"backends": ["QtAgg"]}},
    runtime_hooks=[],
    excludes=["streamlit", "pyarrow", "pytest", "IPython", "notebook", "tkinter", "PyQt5", "PyQt6"],
    noarchive=False,
    optimize=1,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=str(ROOT / "desktop" / "assets" / "lifebalance.ico"),
    version=str(ROOT / "installer" / "windows_version_info.txt"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name=APP_NAME,
)
