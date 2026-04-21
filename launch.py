"""
launch.py — single-command launcher for Agent 12: Model Visualizer.

Usage:
    python launch.py

Matches the project pattern: each agent is a standalone app with a single
launch script. This wraps `streamlit run app/main.py` and opens the browser.
"""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
APP = ROOT / "app" / "main.py"

if not APP.exists():
    print(f"ERROR: {APP} not found.")
    sys.exit(1)

print("=" * 60)
print("  AGENT 12 — MODEL VISUALIZER")
print("=" * 60)
print(f"  App:  {APP}")
print(f"  URL:  http://localhost:8501")
print("=" * 60)
print()

# Streamlit handles browser opening + hot reload itself
subprocess.run(
    [sys.executable, "-m", "streamlit", "run", str(APP)],
    cwd=ROOT,
)
