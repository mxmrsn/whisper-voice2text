#!/usr/bin/env python3
"""Cross-platform build script for the whisper dictation utility.

Usage:
    python build.py

Produces a standalone one-folder build in dist/whisper/. Works on Windows,
macOS, and Linux using the current Python interpreter's PyInstaller.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPEC = ROOT / "whisper.spec"


def main():
    if not SPEC.exists():
        sys.exit(f"Spec file not found: {SPEC}")

    for name in ("build", "dist"):
        path = ROOT / name
        if path.exists():
            print(f"Cleaning {name}/ ...")
            shutil.rmtree(path)

    print("Running PyInstaller...")
    try:
        subprocess.run(
            [sys.executable, "-m", "PyInstaller", "--noconfirm", str(SPEC)],
            check=True,
            cwd=ROOT,
        )
    except subprocess.CalledProcessError as e:
        sys.exit(f"\nBuild failed (PyInstaller exited with {e.returncode}).")
    except FileNotFoundError:
        sys.exit(
            "\nPyInstaller is not installed for this interpreter.\n"
            f"Install it with: {sys.executable} -m pip install pyinstaller"
        )

    exe_name = "whisper.exe" if sys.platform == "win32" else "whisper"
    output = ROOT / "dist" / "whisper" / exe_name
    if output.exists():
        print(f"\nBuild successful: {output}")
        print("Zip the 'dist/whisper' folder to share.")
    else:
        sys.exit("\nBuild failed: expected output not found.")


if __name__ == "__main__":
    main()
