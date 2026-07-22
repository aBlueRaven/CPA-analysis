#!/usr/bin/env python3
"""
One-time installer for CPA Python Analysis.

Creates a virtual environment named '.env' in the project folder and installs
packages from requirements.txt.
"""

from __future__ import annotations

import os
import subprocess
import sys


PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
VENV_PATH = os.path.join(PROJECT_ROOT, ".env")
REQUIREMENTS_PATH = os.path.join(PROJECT_ROOT, "requirements.txt")


def run(cmd: list[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.check_call(cmd)


def venv_executable(name: str) -> str:
    scripts_dir = "Scripts" if os.name == "nt" else "bin"
    exe_name = f"{name}.exe" if os.name == "nt" else name
    return os.path.join(VENV_PATH, scripts_dir, exe_name)


def main() -> None:
    print("\n=== CPA Python Analysis Installer ===\n")

    if not os.path.isfile(REQUIREMENTS_PATH):
        raise FileNotFoundError(f"Missing dependency file: {REQUIREMENTS_PATH}")

    if not os.path.exists(VENV_PATH):
        print("Creating virtual environment...")
        run([sys.executable, "-m", "venv", VENV_PATH])
    else:
        print("Virtual environment already exists; reusing it.")

    python_path = venv_executable("python")

    print("\nUpgrading pip...")
    run([python_path, "-m", "pip", "install", "--upgrade", "pip"])

    print("\nInstalling required packages from requirements.txt...\n")
    run([python_path, "-m", "pip", "install", "-r", REQUIREMENTS_PATH])

    print("\n=== Installation complete! ===")
    print("Virtual environment located at:")
    print(f"  {VENV_PATH}\n")
    print("To run the GUI:")
    print("  python launch_gui.py\n")


if __name__ == "__main__":
    main()
