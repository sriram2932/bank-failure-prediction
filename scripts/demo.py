"""Train on the sample data and score a few made up banks."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bank_failure_prediction.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["train"]))
