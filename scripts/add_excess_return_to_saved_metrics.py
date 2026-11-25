"""Add the excess-return column to existing metric CSVs, without simulations."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METRIC_FILES = {'summary.csv', 'grid_summary.csv', 'backtest_summary.csv',
                'window_summary.csv', 'performance_metrics.csv', 'execution_comparison.csv'}


def update_saved_metrics(root=ROOT / 'outputs'):
    updated = []
    for path in root.rglob('*.csv'):
        if path.name not in METRIC_FILES:
            continue
        frame = pd.read_csv(path)
        required = ['Annualized Return', 'Annualized Risk-Free Return']
        if all(name in frame.columns for name in required):
            excess = frame[required[0]] - frame[required[1]]
            if 'Annualized Excess Return' in frame:
                continue
            frame.insert(frame.columns.get_loc(required[1]) + 1,
                         'Annualized Excess Return', excess)
        elif len(frame.columns) == 2 and all(name in frame.iloc[:, 0].values for name in required):
            # Series-style metric tables, e.g. the Kalman experiment.
            if 'Annualized Excess Return' in frame.iloc[:, 0].values:
                continue
            values = frame.set_index(frame.columns[0]).iloc[:, 0]
            frame.loc[len(frame)] = ['Annualized Excess Return',
                                    float(values[required[0]]) - float(values[required[1]])]
        else:
            continue
        temporary = path.with_suffix('.tmp')
        frame.to_csv(temporary, index=False)
        temporary.replace(path)
        updated.append(path)
    return updated


if __name__ == '__main__':
    updated = update_saved_metrics()
    print(f'Updated {len(updated)} saved metric tables; no backtests or searches executed.')
