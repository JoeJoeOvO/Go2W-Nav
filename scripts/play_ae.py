"""Replay a skill through a frozen AE using its existing command-sweep player."""
import argparse
import runpy
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog="Additional options are forwarded to play_<skill>.py (for example --cycles 1 --device cuda:0).")
    parser.add_argument("--skill", choices=("gait", "climb", "jump"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--ae", type=Path, required=True)
    args, remaining = parser.parse_known_args()
    for path in (args.checkpoint, args.ae):
        if not path.is_file():
            parser.error(f"File does not exist: {path}")
    player = Path(__file__).with_name(f"play_{args.skill}.py")
    sys.argv = [str(player), "--checkpoint", str(args.checkpoint), "--ae", str(args.ae), *remaining]
    runpy.run_path(str(player), run_name="__main__")


if __name__ == "__main__":
    main()
