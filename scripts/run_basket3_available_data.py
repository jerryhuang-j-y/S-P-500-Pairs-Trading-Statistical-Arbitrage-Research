"""Run notebook14's appendix-only available-data sensitivity backtest."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from basket3_available_data import run_available_data

if __name__=='__main__':
    print(run_available_data(ROOT))
