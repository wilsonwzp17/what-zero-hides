"""The figure index is shared by the renderer and the offline viewer."""

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INDEX = Path(__file__).with_name("catalog.json")
FIGURES = json.loads(INDEX.read_text(encoding="utf-8"))
PALETTE_FILE = Path(__file__).with_name("palette.json")
PALETTE = json.loads(PALETTE_FILE.read_text(encoding="utf-8"))
FORMATS = ("png", "svg", "pdf")
