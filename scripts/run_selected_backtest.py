"""Run only the frozen zero-cost strategy; never launches a grid search."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from selected_backtest import run_selected
if __name__ == '__main__':
    run, folder, winner, params = run_selected(ROOT)
    print(winner.to_string())
    print(f'Records: {folder}')
