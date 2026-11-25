"""Run notebook 14's exhaustive three-stock experiment."""
from pathlib import Path
import argparse
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from basket3_johansen import run_experiment

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=8)
    parser.add_argument('--screen-only',action='store_true',help='Complete exhaustive screening and report strict missing-price blockage')
    args = parser.parse_args()
    if args.screen_only:
        from basket3_screening import run_screening
        print(run_screening(ROOT,workers=args.workers))
    else:
        print(run_experiment(ROOT,workers=args.workers))
