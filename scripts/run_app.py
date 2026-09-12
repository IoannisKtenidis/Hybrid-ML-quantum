"""Convenience launcher for the HQ-MedVision Streamlit Dashboard."""

import subprocess
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
APP_PATH = ROOT_DIR / "src" / "app" / "streamlit_app.py"

if __name__ == "__main__":
    print(f"[*] Launching HQ-MedVision Streamlit App from: {APP_PATH}...")
    cmd = [sys.executable, "-m", "streamlit", "run", str(APP_PATH)]
    try:
        subprocess.run(cmd)
    except KeyboardInterrupt:
        print("\n[*] Application shutdown requested.")
