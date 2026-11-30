"""Import the repository's standalone inference modules without duplicating them."""

import sys
from pathlib import Path

INFERENCE = Path(__file__).resolve().parents[1] / "inference"
if str(INFERENCE) not in sys.path:
    sys.path.insert(0, str(INFERENCE))
