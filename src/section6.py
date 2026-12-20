"""Shared Baseline 2 replay and Treasury-relative tables for section 06."""
import pandas as pd

from pairs_strategy_experiments import Rules, calendar, summary


def baseline_rule(**changes):
    """Keep the saved 1.5 / 0.5 / 4 schedule except for explicit rule changes."""
    return Rules(schedule="Baseline 2", **changes)


def comparison(results, index_name):
    """Show each experiment against the first row using the 08_1 reporting periods."""
    curves = pd.DataFrame({label: path for label, (path, _) in results.items()})
    if not curves.index.equals(calendar()[0].index) or curves.isna().any().any():
        raise ValueError("Expected complete returns on all reference sessions")
    stats = summary(curves)
    delta = stats.Full - stats.Full.iloc[0]
    changes = [f"{value:+.3f}" for value in delta]
    changes[0] = "—"
    return pd.DataFrame({
        "Round trips": [int(n.sum() if isinstance(n, pd.Series) else n) for _, n in results.values()],
        "Full Sharpe": stats.Full.map("{:.3f}".format),
        "Change vs. EG": changes,
        "Early Sharpe": stats["Pre-3y"].map("{:.3f}".format),
        "Late Sharpe": stats["Last 3y"].map("{:.3f}".format),
        "CAGR": stats["CAGR %"].map("{:.2f}%".format),
        "Max drawdown": stats["Drawdown %"].map("{:.2f}%".format),
    }).rename_axis(index_name)
