"""Section 02 fixed reference and optional seven-parameter searches."""
from pathlib import Path

import yaml

from joint_grid_search import GridSearch, HOLDOUT_START, parameter_id


def load_baseline(project, *, variant=1):
    config = yaml.safe_load((Path(project) / 'configs/baseline.yaml').read_text())
    if variant not in (1, 2):
        raise ValueError('Choose baseline 1 or 2')
    if variant == 2:
        config['parameters']['entry_z'] = config['baseline_2']['entry_z']
    return config


def baseline_engine(project, *, grid=False, training=False, variant=1):
    config = load_baseline(project, variant=variant)
    settings = config['backtest']
    name = 'baseline' if variant == 1 else 'baseline_2'
    if grid:
        name += '_training_grid' if training else '_full_grid'
    return GridSearch(
        project, output=Path(project) / 'outputs' / name,
        cost_bps=settings['cost_bps_per_leg'], initial_capital=settings['initial_capital'],
        idle_interest=settings['idle_interest'],
        end_exclusive=HOLDOUT_START if training else settings['end_exclusive'],
        parameters=None if grid else config['parameters'],
        grid_ranges=config['grid'] if grid else None)


def run_baseline(project, *, variant=1):
    engine = baseline_engine(project, variant=variant)
    p = engine.parameters
    if not engine.complete(p):
        engine.load_data().run_batch(p['formation_months'], p['trading_months'])
    return engine.folder / parameter_id(p)


def baseline_comparison(folders):
    """Read completed runs, checking that both used the same schedule and selections."""
    import json
    import pandas as pd

    for filename in ('windows.csv', 'selected_pairs.csv'):
        pd.testing.assert_frame_equal(*(pd.read_csv(folder / filename) for folder in folders))

    columns = {}
    for number, folder in enumerate(folders, start=1):
        settings = json.loads((folder.parent / 'search_manifest.json').read_text())
        row = pd.read_csv(folder / 'summary.csv').iloc[0]
        start = settings['initial_capital']
        net = pd.read_csv(folder / 'trades.csv')['Net P/L ($)'].sum()
        ending = pd.read_csv(folder / 'portfolio_daily.csv')['Equity'].iloc[-1]
        columns[f'Baseline {number}'] = {
            'Evaluation period': f"{row['First Trading Date']} – {row['Last Trading Date']}",
            'Formation / trading months': f"{row['formation_months']} / {row['trading_months']}",
            'Return correlation': f"> {row['correlation_threshold']:.2f}",
            'Engle–Granger significance': f"{row['eg_significance']:.0%}",
            'Entry threshold': f"{row['entry_z']:g}σ",
            'Exit / stop': f"{row['exit_z']:g}σ / {row['stop_z']:g}σ",
            'Transaction cost per leg': f"{settings['cost_bps_per_leg']:g} bp",
            'Idle cash interest': 'DGS3MO' if settings['idle_interest'] else 'None',
            'Starting equity': f'${start:,.2f}',
            'Ending equity': f'${ending:,.2f}',
            'Cumulative return': f"{row['Cumulative Return']:.2%}",
            'Annualized return': f"{row['Annualized Return']:.3%}",
            'Annualized volatility': f"{row['Annualized Volatility']:.3%}",
            'Treasury benchmark': f"{row['Annualized Risk-Free Return']:.3%}",
            'Annualized excess return': f"{row['Annualized Excess Return']:.3%}",
            'Sharpe ratio': f"{row['Sharpe Ratio']:.3f}",
            'Maximum drawdown': f"{row['Maximum Drawdown']:.3%}",
            'Completed trades': f"{row['Number of Trades']:,}",
            'Win rate': f"{row['Win Rate']:.2%}",
            'Average holding sessions': f"{row['Average Holding Sessions']:.2f}",
            'Average capital utilization': f"{row['Capital Utilization']:.2%}",
            'Transaction costs': f"${row['Transaction Costs ($)']:,.2f}",
            'Interest earned': f"${row['Interest ($)']:,.2f}",
            'Net trading P&L': f'${net:,.2f}',
        }
    return pd.DataFrame(columns)
