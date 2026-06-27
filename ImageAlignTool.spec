# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller 設定（ネイティブGUI版を単体アプリ化）。

ビルド:
    pip install -r requirements-build.txt
    pyinstaller ImageAlignTool.spec

成果物:
    dist/ImageAlignTool.app   (macOS)
    dist/ImageAlignTool/      (Windows/Linux は同名フォルダ + 実行ファイル)
"""

block_cipher = None

a = Analysis(
    ["gui_qt.py"],
    pathex=["."],
    binaries=[],
    datas=[],
    hiddenimports=["src"],
    hookspath=[],
    runtime_hooks=[],
    excludes=["streamlit", "tkinter"],  # GUI版はStreamlit不要
    cipher=block_cipher,
)
pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="ImageAlignTool",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,  # ウィンドウアプリ（コンソール非表示）
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="ImageAlignTool",
)
app = BUNDLE(
    coll,
    name="ImageAlignTool.app",
    icon=None,
    bundle_identifier="com.example.imagealigntool",
)
