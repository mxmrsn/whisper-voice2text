# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec for the whisper dictation utility.

Produces a one-folder build under dist/whisper/. On Windows it bundles the
NVIDIA cuDNN/cuBLAS DLLs (when those packages are installed) so the EXE can run
on the GPU without a system-wide CUDA install; on CPU-only machines those
collections are simply skipped.
"""
import sys

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

block_cipher = None

# Native libraries. The nvidia.* packages only exist on CUDA installs, so each
# collection is best-effort — a CPU-only build skips them cleanly.
binaries = []
for pkg in ("ctranslate2", "nvidia.cublas", "nvidia.cudnn"):
    try:
        binaries += collect_dynamic_libs(pkg)
    except Exception:
        pass

# Bundled resources + faster-whisper's packaged data (e.g. tokenizer assets).
datas = [("icon.png", "."), ("icon.ico", ".")]
datas += collect_data_files("faster_whisper")

hiddenimports = collect_submodules("ctranslate2")
# rapidfuzz is imported lazily inside a function, so collect it explicitly.
hiddenimports += collect_submodules("rapidfuzz")

a = Analysis(
    ["dictate.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="whisper",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    console=False,  # GUI app: no console window
    disable_windowed_traceback=False,
    icon="icon.ico" if sys.platform == "win32" else None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="whisper",
)
