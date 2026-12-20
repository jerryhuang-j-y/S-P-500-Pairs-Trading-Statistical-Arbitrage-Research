"""Replay one Baseline 2 adjustment and compare matched windows."""
import pandas as pd

from experiment_replay import run_variants
from pairs_strategy_experiments import calendar, simultaneous_sharpe_bound


def variant(inputs, **options):
    """Only the requested rule and its matched control are evaluated."""
    curves, audit, _, _ = run_variants(inputs, {"Test": options} if options else {})
    if options.get("entry_open") or options.get("exit_open"):
        counts = audit.groupby(["Window", "A", "B"]).Trades.nunique()
        if counts.ne(1).any():
            raise ValueError("Moving fills changed the number of trades")
    label = "Test" if options else "Baseline 2"
    return curves[label], int(audit.loc[audit.Rule == label, "Trades"].sum())


def stability(results):
    """Compare compounded window returns and joint lower bounds for the menu."""
    daily, bills = calendar()
    curves = pd.DataFrame({label: path for label, (path, _) in results.items()})
    excess = curves.sub(bills, axis=0)
    bounds = simultaneous_sharpe_bound(excess.iloc[:, 1:], excess["Baseline 2"])
    growth = (1 + curves).groupby(daily.Window).prod()
    delta = growth.iloc[:, 1:].sub(growth["Baseline 2"], axis=0)
    return pd.DataFrame({
        "Windows ahead": (delta > 1e-12).sum(),
        "Windows behind": (delta < -1e-12).sum(),
        "95% lower bound on Δ Sharpe": bounds.round(3),
    })
