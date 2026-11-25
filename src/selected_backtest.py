"""Frozen YAML configuration and single-strategy rolling evaluation."""
from pathlib import Path
import json
import pandas as pd
import yaml
from joint_grid_search import GridSearch, PARAMETER_NAMES, parameter_id, atomic_csv, write_json


def load_config(project):
    config = yaml.safe_load((Path(project) / 'configs/best_sharpe_zero_cost.yaml').read_text())
    p, settings = config['parameters'], config['backtest']
    if set(p) != set(PARAMETER_NAMES):
        raise ValueError('Expected exactly the seven strategy parameters')
    if not (isinstance(p['formation_months'], int) and isinstance(p['trading_months'], int)
            and 0 < p['trading_months'] <= p['formation_months']
            and 0 <= p['correlation_threshold'] < 1 and p['eg_significance'] in (.01, .05)
            and 0 <= p['exit_z'] < p['entry_z'] < p['stop_z']):
        raise ValueError('Invalid strategy parameters')
    if settings['cost_bps_per_leg'] != 0:
        raise ValueError('This configuration is for the zero-cost strategy')
    return config


def selected_result(project):
    """Resolve the explicit YAML result pointer; never rank extended results."""
    project = Path(project)
    config = load_config(project)
    pointer = project / config['backtest']['output_root'] / 'latest_result.json'
    saved = json.loads(pointer.read_text())
    if saved['config'] != config:
        raise ValueError('YAML changed; rerun the selected backtest first')
    run = project / saved['run']
    folder = run / parameter_id(config['parameters'])
    winner = pd.read_csv(folder / 'summary.csv').iloc[0]
    params = json.loads((folder / 'parameters.json').read_text())
    return run, folder, winner, params


def run_selected(project):
    project = Path(project).resolve()
    config = load_config(project)
    p, b = config['parameters'], config['backtest']
    source = project / config['selection']['source_root'] / config['selection']['source_run']
    original = json.loads((source / parameter_id(p) / 'parameters.json').read_text())
    if any(original[k] != v for k, v in p.items()):
        raise ValueError('YAML does not match the recorded training winner')
    engine = GridSearch(project, output=project / b['output_root'],
                        cost_bps=b['cost_bps_per_leg'], initial_capital=b['initial_capital'],
                        end_exclusive=b['end_exclusive'], parameters=p).load_data()
    if not engine.complete(p):
        audit = engine.folder / parameter_id(p) / 'pair_daily.csv.gz'
        if audit.exists():
            audit.unlink()  # Rebuild an incomplete run without duplicate audit rows.
        engine.run_batch(p['formation_months'], p['trading_months'],
                         [(p['entry_z'], p['exit_z'], p['stop_z'])])
    result = pd.read_csv(engine.folder / parameter_id(p) / 'summary.csv')
    atomic_csv(result, engine.folder / 'backtest_summary.csv', index=False)
    write_json(engine.folder / 'selection_manifest.json', config)
    write_json(project / b['output_root'] / 'latest_result.json',
               {'config': config, 'run': str(engine.folder.relative_to(project))})
    return selected_result(project)
