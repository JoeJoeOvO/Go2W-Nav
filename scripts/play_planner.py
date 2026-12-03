"""Local entry point for latent Planner playback."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from go2w_nav.multi_terrain_nav.play import main

if __name__ == '__main__':
    main()
