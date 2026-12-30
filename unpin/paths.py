"""Folders of the project. Each of them can be moved with an environment variable."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = Path(os.environ.get("UNPIN_DATA", ROOT / "data"))
NETS = Path(os.environ.get("UNPIN_NETS", ROOT / "nets"))
RESULTS = Path(os.environ.get("UNPIN_RESULTS", ROOT / "results"))
