"""Run formation-ranked top10/top50 three-stock rank1+rank2 basket experiments."""
from pathlib import Path
import argparse
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from basket3_topk import run_topk

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metric',choices=['half_life','trace_strength'],default='half_life')
    args=parser.parse_args()
    base,runs=run_topk(ROOT,metric=args.metric)
    for k,folder in runs.items():print(f'Top {k}: {folder}')
