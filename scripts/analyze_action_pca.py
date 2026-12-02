"""Analyze gait/climb/jump action shards on CPU."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from go2w_nav.terrain_free_loco.evaluation.pca import analyze
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
analyze(args.data,args.output)
