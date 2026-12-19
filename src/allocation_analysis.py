"""Attribution for fixed Baseline 2 pair accounts."""

from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd

from allocation_experiments import (
    KEYS,
    METHODS,
    formation_features,
    simulate_allocation,
)
from baseline import load_baseline, run_baseline
from experiment_metrics import scores
from risk_free import load_treasury_yields, treasury_daily_returns


class AllocationInputs(NamedTuple):
    folder: Path
    portfolio: pd.DataFrame
    daily: pd.DataFrame
    trades: pd.DataFrame
    selected: pd.DataFrame
    windows: pd.DataFrame
    saved: pd.Series
    rates: pd.Series
    features: pd.DataFrame
    capital: float
    treasury: pd.Series


def load_allocation(root):
    """Load the saved pair accounts and their formation features."""
    treasury = load_treasury_yields(root / "data/risk_free/DGS3MO.csv")
    settings2 = load_baseline(root, variant=2)["backtest"]
    assert settings2["idle_interest"] and settings2["cost_bps_per_leg"] == 3
    folder2 = run_baseline(root, variant=2)
    capital2 = settings2["initial_capital"]
    portfolio2 = pd.read_csv(
        folder2 / "portfolio_daily.csv", index_col="Date", parse_dates=["Date"]
    )
    daily2 = pd.read_csv(folder2 / "pair_daily.csv.gz", parse_dates=["Date"])
    trades2 = pd.read_csv(folder2 / "trades.csv", parse_dates=["Entry Date", "Exit Date"])
    selected2 = pd.read_csv(folder2 / "selected_pairs.csv")
    windows2 = pd.read_csv(folder2 / "window_summary.csv")
    saved2 = pd.read_csv(folder2 / "summary.csv").iloc[0]

    features = formation_features(root, selected2, windows2)
    return AllocationInputs(
        folder2,
        portfolio2,
        daily2,
        trades2,
        selected2,
        windows2,
        saved2,
        treasury_daily_returns(portfolio2.index, treasury),
        features,
        capital2,
        treasury,
    )


def run_allocation(inputs, method):
    """Reconcile the equal allocation before changing a single budget rule."""
    _, portfolio2, daily2, trades2, selected2, windows2, saved2, _, features, capital2, treasury = (
        inputs
    )
    runs = {
        label: simulate_allocation(
            portfolio2, daily2, trades2, selected2, windows2, features, rule, capital2, treasury
        )
        for label, rule in [("Baseline 2", METHODS[0]), (method, method)]
    }
    control = runs["Baseline 2"]
    for col in ["Equity", "Net Return", "Costs ($)", "Interest ($)", "Turnover"]:
        np.testing.assert_allclose(control[0][col], portfolio2[col], atol=1e-7)
    np.testing.assert_allclose(control[-1]["Sharpe Ratio"], saved2["Sharpe Ratio"])
    return runs


def compare_allocation(root, method):
    inputs = load_allocation(root)
    return run_allocation(inputs, method), *inputs[:8]


group = "Industry Group"
pnl = "Net P/L ($)"
interest = "Interest ($)"


def attribute_allocation(run, portfolio2, trades2, windows2):
    start = windows2.set_index("Window")["Initial Capital"]
    path, ledger, stats, budgets = run[:4]
    bstart = stats.set_index("Window")["Initial Capital"]
    growth = 1 + stats.set_index("Window")["Return"]
    future = growth.iloc[::-1].cumprod().iloc[::-1] / growth
    gap = path.Equity.iloc[-1] - portfolio2.Equity.iloc[-1]
    interest_gap = path[interest].sum() - portfolio2[interest].sum()
    trade_gap = ledger[pnl].sum() - trades2[pnl].sum()
    np.testing.assert_allclose(gap, trade_gap + interest_gap)
    print(
        f"Ending wealth difference ${gap:,.2f} = net trades ${trade_gap:,.2f} + idle interest ${interest_gap:,.2f}"
    )

    match = KEYS + ["Entry Date", "Exit Date", "Direction"]
    t = trades2[match + [pnl]].merge(
        ledger[match + [pnl]], on=match, validate="1:1", suffixes=("_base", "_new")
    )
    assert len(t) == len(trades2) == len(ledger)
    t = t.merge(budgets[KEYS + [group, "Weight"]], on=KEYS, validate="m:1")
    t["Pair"] = ["–".join(sorted(pair)) for pair in zip(t.A, t.B)]
    t["Base weight"] = 1 / t.Window.map(windows2.set_index("Window")["Selected Pairs"])
    t["Direct $"] = t[pnl + "_new"] - t[pnl + "_base"]
    t["Impact $"] = (
        t[pnl + "_new"] * t.Window.map(start / bstart) - t[pnl + "_base"]
    ) * t.Window.map(future)
    t.loc[t["Impact $"].abs() < 1e-7, "Impact $"] = 0.0
    cash_impact = (
        path.groupby("Window")[interest].sum() * start / bstart
        - portfolio2.groupby("Window")[interest].sum()
    ) * future
    window_impact = (
        (growth - 1 - windows2.set_index("Window")["Cumulative Return"]) * start * future
    )
    np.testing.assert_allclose(
        t.groupby("Window")["Impact $"].sum().reindex(start.index, fill_value=0) + cash_impact,
        window_impact,
        atol=1e-6,
    )
    np.testing.assert_allclose(window_impact.sum(), gap)
    print(
        f"After isolating allocation changes, trades explain ${t['Impact $'].sum():,.2f} and interest ${cash_impact.sum():,.2f}."
    )
    return t, window_impact, cash_impact


def concentration(values):
    pos = values[values > 1e-6].sort_values(ascending=False)
    neg = values[values < -1e-6]
    return {
        "Helped": len(pos),
        "Hurt": len(neg),
        "Flat": len(values) - len(pos) - len(neg),
        "Gains $": pos.sum(),
        "Offsets $": neg.sum(),
        "Top 1 / gains": pos.head(1).sum() / pos.sum(),
        "Top 5 / gains": pos.head(5).sum() / pos.sum(),
        "Top 5 $": pos.head(5).sum(),
        "To reach 50%": int((pos.cumsum() < 0.5 * pos.sum()).sum() + 1),
    }


def variance_parts(w, accounts, path, capital, weights, start, rf2):
    dates = path.index
    equity = accounts.pivot(index="Date", columns=["A", "B"], values="Equity").reindex(dates)
    assert equity.notna().all().all()
    base = start.loc[w] / len(equity.columns)
    previous = equity.shift(fill_value=base)
    prior_nav = path.Equity.shift(fill_value=capital)
    scale = weights.reindex(equity.columns) * capital / base
    contributions = (equity - previous * (1 + rf2.loc[dates].to_numpy()[:, None])) * scale
    contributions = contributions.div(prior_nav, axis=0)
    np.testing.assert_allclose(
        contributions.sum(axis=1), path["Net Return"] - rf2.loc[dates], atol=1e-10
    )
    industries = (
        accounts.drop_duplicates(["A", "B"])
        .set_index(["A", "B"])[group]
        .reindex(equity.columns)
        .to_numpy()
    )
    same = industries[:, None] == industries[None, :]
    diagonal = np.eye(len(industries), dtype=bool)
    shared = np.array([[bool(set(a) & set(b)) for b in equity.columns] for a in equity.columns])
    cov = contributions.cov().to_numpy() * 252 * 10000
    parts = {
        "Individual": cov[diagonal].sum(),
        "Shared stock": cov[same & shared & ~diagonal].sum(),
        "Same group, distinct stocks": cov[same & ~shared].sum(),
        "Different groups": cov[~same].sum(),
    }
    np.testing.assert_allclose(
        sum(parts.values()), contributions.sum(axis=1).var() * 252 * 10000, atol=1e-8
    )
    return parts | {
        "Volatility": path["Net Return"].std() * np.sqrt(252),
        "Largest pair": weights.max(),
    }


def shuffled_allocations(daily2, name_weights, start, r_name, rf2, draws=10000):
    rng = np.random.default_rng(60305)
    total = np.zeros((draws, 3))
    for w, accounts in daily2.groupby("Window"):
        eq = accounts.pivot(index="Date", columns=["A", "B"], values="Equity")
        weights = (
            name_weights.loc[name_weights.Window.eq(w)]
            .set_index(["A", "B"])
            .Weight.reindex(eq.columns)
            .to_numpy()
        )
        paths = eq.to_numpy().T * len(weights) / start[w]
        np.testing.assert_allclose(weights @ paths, (1 + r_name.loc[eq.index]).cumprod(), atol=1e-9)
        shuffled = rng.permuted(np.tile(weights, (draws, 1)), axis=1)
        nav = np.einsum("ij,jk->ik", shuffled, paths)
        ret = np.diff(nav, axis=1, prepend=1.0)
        ret[:, 1:] /= nav[:, :-1]
        total[:, 0] += np.log(nav[:, -1])
        total[:, 1] += ret.sum(axis=1)
        total[:, 2] += (ret**2).sum(axis=1)
    n = len(r_name)
    return scores(np.column_stack([np.full(draws, n), total, np.full(draws, np.log1p(rf2).sum())]))[
        :, 0
    ]


def allocation_summary(runs):
    metrics = pd.DataFrame({label: run[-1] for label, run in runs.items()})
    return metrics.loc[
        [
            "Annualized Return",
            "Annualized Volatility",
            "Sharpe Ratio",
            "Maximum Drawdown",
            "Number of Trades",
            "Transaction Costs ($)",
        ]
    ]


def budget_changes(run, windows):
    """Show the fraction invested, concentration and performance by window."""
    _, _, stats, weights, _ = run
    budget = weights.groupby("Window").Weight.agg(["sum", "max"])
    budget.columns = ["Allocated", "Largest pair"]
    budget["Funded pairs"] = weights.Weight.gt(0).groupby(weights.Window).sum()
    budget["Return change"] = (
        stats.set_index("Window")["Return"] - windows.set_index("Window")["Cumulative Return"]
    )
    return budget


def industry_concentration(windows2, folder2, selected2, saved2):
    rng = np.random.default_rng(603)

    def hhi(counts):
        return np.square(counts / counts.sum(axis=-1, keepdims=True)).sum(axis=-1)

    def random_hhi(pool, n):
        draws = rng.multivariate_hypergeometric(pool.to_numpy(dtype=int), int(n), size=3000)
        return hhi(draws).mean()

    records = []
    for _, row in windows2.iterrows():
        w = row.Window
        key = (row["Formation Start"] + "_" + row["Formation End Exclusive"]).replace("-", "")
        cand = pd.read_csv(folder2.parent / "formation_cache" / f"{key}_comparisons.csv")
        eligible = cand.loc[cand.Status.eq("OK")]
        screened = eligible.loc[eligible.Correlation.gt(saved2["correlation_threshold"])]
        chosen = selected2.loc[selected2.Window.eq(w)]
        counts = (
            pd.concat(
                [s[group].value_counts() for s in (eligible, screened, chosen)],
                axis=1,
                keys=["Eligible", "Screened", "Selected"],
            )
            .fillna(0)
            .astype(int)
        )
        assert (counts.Eligible >= counts.Screened).all() and (
            counts.Screened >= counts.Selected
        ).all()
        n = len(chosen)
        lead = counts.Selected.idxmax()
        sizes = counts.Selected[counts.Selected.gt(0)]
        g = len(sizes)
        legs = pd.concat([chosen.A, chosen.B]).value_counts()
        records.append(
            {
                "Window": w,
                "Start": row["Trading Start"],
                "Pairs": n,
                "Groups": g,
                "Largest group": lead,
                "Count": sizes.max(),
                "Base share": sizes.max() / n,
                "Equal share": 1 / g,
                "Moved": 0.5 * (sizes / n - 1 / g).abs().sum(),
                "Most used": legs.idxmax(),
                "Uses": legs.max(),
                "Eligible HHI": hhi(counts.Eligible.to_numpy()),
                "Screen HHI": hhi(counts.Screened.to_numpy()),
                "Selected HHI": hhi(counts.Selected.to_numpy()),
                "Random eligible": random_hhi(counts.Eligible, n),
                "Random screened": random_hhi(counts.Screened, n),
                "Random screen size": random_hhi(counts.Eligible, len(screened)),
            }
        )
    return pd.DataFrame(records).set_index("Window")


def key_set(frame):
    return set(frame[KEYS].itertuples(index=False, name=None))


def allocation_directory(root, folder2):
    out2 = root / "outputs/capital_allocation_baseline_2" / folder2.parent.name / folder2.name
    out2.mkdir(parents=True, exist_ok=True)
    return out2


def allocation_variance(inputs, run, label, *, stock_budgets=False):
    """Attribute variance for matched pair accounts using their opening budgets."""
    path, _, stats, weights = run[:4]
    initial = inputs.windows.set_index("Window")["Initial Capital"]
    adjusted = stats.set_index("Window")["Initial Capital"]
    accounts = inputs.daily.merge(
        inputs.selected[KEYS + ["Industry Group"]], on=KEYS, validate="m:1"
    )
    rows = []
    for window, book in accounts.groupby("Window"):
        target = weights.loc[weights.Window.eq(window)].set_index(["A", "B"]).Weight
        equal = target * 0 + 1 / len(target)
        for method, portfolio, capital, allocation in [
            ("Baseline 2", inputs.portfolio, initial[window], equal),
            (label, path, adjusted[window], target),
        ]:
            daily = portfolio.loc[portfolio.Window.eq(window)]
            parts = variance_parts(window, book, daily, capital, allocation, initial, inputs.rates)
            row = {"Window": window, "Method": method}
            if stock_budgets:
                totals = pd.concat(
                    [allocation.groupby(level=leg).sum() for leg in ["A", "B"]], axis=1
                )
                row["Largest stock budget"] = totals.sum(axis=1).max()
            rows.append(row | parts)
    return pd.DataFrame(rows)
