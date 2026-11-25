"""Run notebook 13's full-period experiment without a notebook kernel."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from pca_dbscan_johansen import run_experiment

if __name__ == '__main__':
    print(run_experiment(ROOT))
