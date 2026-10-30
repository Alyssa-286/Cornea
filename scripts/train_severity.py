from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cornea_ml.train import main_severity


if __name__ == "__main__":
    raise SystemExit(main_severity())
