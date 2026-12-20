"""Apply the Section 08 exit engine to the saved Baseline 2 paper orders."""

import numpy as np
import pandas as pd

from baseline import run_baseline
from experiment_metrics import moments, paired_blocks, report, window_effects
from experiment_replay import bars, load_replay
from pairs_strategy_experiments import Funding, replay_events

BASE = "Baseline 2"
STALL = "Stalled exit"


def run(root, *, block_size=2, seed=624):
    _, _, fee, daily, pairs, _, rates = load_replay(root)
    folder = run_baseline(root)
    paper = pd.read_csv(folder / "pair_daily.csv.gz", parse_dates=["Date"])
    accounts = paper.groupby(["Window", "A", "B"])
    blocks, exits = [], []
    for window, days in daily.groupby("Window"):
        idx = days.index
        rf = rates.loc[idx].to_numpy()
        paths = {BASE: [], STALL: []}
        for _, pair in pairs.loc[pairs.Window == window].iterrows():
            ledger = accounts.get_group((window, pair.A, pair.B)).set_index("Date")
            assert ledger.index.equals(idx)
            px = np.column_stack([bars(root, t, "historical").loc[idx, "Adj Close"]
                                  for t in (pair.A, pair.B)])
            events = ledger.Position.where(ledger.Action.notna()).to_numpy()
            entries = np.flatnonzero(np.isfinite(events) & (events != 0))
            # The first order is already known. Only post-fill z values enter the exit test.
            z = ledger.z.shift().to_numpy()
            for label, rule in ((BASE, "shadow"), (STALL, "stalled exit")):
                completed = np.zeros(len(idx), dtype=int)
                nav, count = replay_events(px, z, events, rf, pair.Beta, rule,
                                           Funding(fee=fee), completed=completed)
                assert count == len(entries) == completed.sum()
                paths[label].append(nav)
                if label == BASE:
                    original = np.flatnonzero(completed)
                else:
                    for entry, end, actual in zip(entries, original, np.flatnonzero(completed), strict=True):
                        assert entry < actual <= end
                        exits.append((window, pair.A, pair.B, idx[entry], end - entry,
                                      actual - entry, ledger.Action.iloc[end]))
        returns = {}
        for name, values in paths.items():
            nav = np.mean(values, axis=0) if values else np.cumprod(1 + rf)
            returns[name] = nav / np.r_[1., nav[:-1]] - 1
        blocks.append(pd.DataFrame(returns, index=idx))
    curves = pd.concat(blocks)
    np.testing.assert_allclose(curves[BASE], daily["Net Return"], atol=1e-12, rtol=0)
    audit = pd.DataFrame(exits, columns=["Window", "A", "B", "Entry Date", "Original",
                                         "Actual", "Exit Reason"])
    saved = pd.read_csv(folder / "trades.csv", parse_dates=["Entry Date"])
    keys = ["Window", "A", "B", "Entry Date", "Exit Reason"]
    check = audit.merge(saved, on=keys, how="inner", validate="one_to_one")
    assert len(check) == len(audit) == len(saved)
    assert check.Original.eq(check["Holding Sessions"]).all()
    summary = report(curves, rates)
    summary["Trades"] = len(audit)
    summary["Mean holding sessions"] = [audit.Original.mean(), audit.Actual.mean()]
    return summary, audit, window_effects(curves, daily.Window), uncertainty(
        curves, rates, daily.Window, block_size, seed
    )


def uncertainty(curves, rates, windows, block_size=2, seed=624):
    blocks = [moments(curves[name], rates, windows).to_numpy() for name in (BASE, STALL)]
    draws = paired_blocks(*blocks, size=block_size, seed=seed)
    return pd.Series(np.quantile(draws[:, 0], [.025, .975]), index=["Lower Δ Sharpe", "Upper Δ Sharpe"])


def outcomes(audit):
    """Only positions with a baseline exit later than the first possible stall fill."""
    eligible = audit.loc[audit.Original > 10].copy()
    eligible["Timing"] = np.select(
        [eligible.Actual == 10, eligible.Actual < eligible.Original],
        ["Tenth close", "Later close"], default="No earlier exit")
    table = pd.crosstab(eligible.Timing, eligible["Exit Reason"])
    table["Trades"] = table.sum(axis=1)
    table["Convergence rate"] = table["Mean reversion"] / table.Trades
    table["Stop rate"] = table["Stop loss"] / table.Trades
    saved = eligible.Original - eligible.Actual
    table["Mean sessions saved"] = saved.groupby(eligible.Timing).mean()
    return table
