"""Play the 10 Hz Skill Planner or probe a frozen actor."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from go2w_nav.algorithms.hybrid_ppo.cli import main

if __name__ == "__main__":
    main(play=True)
