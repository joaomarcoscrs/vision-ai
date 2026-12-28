"""Resolve every asset relative to this file, even from outside this directory."""

from pathlib import Path
import os

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
DATA = Path(os.environ.get("LOGO_CHECK_DATA", ROOT / "data"))
OUT = Path(os.environ.get("LOGO_CHECK_OUTPUT", ROOT / "outputs"))
