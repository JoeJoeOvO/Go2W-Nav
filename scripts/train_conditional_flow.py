"""Train the shared motion prior from audited skill trajectories."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from go2w_nav.terrain_free_loco.prior.cli import train_main
from go2w_nav.terrain_free_loco.prior.data import contiguous_indices


if __name__ == "__main__":
    train_main(conditional=True)
