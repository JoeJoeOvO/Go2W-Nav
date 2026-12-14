"""Evaluate a frozen conditional flow with its bound AE."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from go2w_nav.terrain_free_loco.prior.cli import evaluate_main


if __name__ == "__main__":
    evaluate_main(conditional=True)
