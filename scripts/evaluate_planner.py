"""Evaluate a Planner checkpoint; accepts train_planner arguments including --resume."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from go2w_nav.multi_terrain_nav.train import main

if __name__ == "__main__":
    if "--evaluate" not in sys.argv:
        sys.argv.append("--evaluate")
    main()
