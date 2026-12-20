"""Hedge study calculations and figures."""

from functools import partial
from itertools import product

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

import experiment_metrics as em
from allocation_analysis import concentration
from baseline import load_baseline
from experiment_metrics import differences, moments, paired_blocks
from hedge_replay import exposures, opening, replay_book, restore_extreme, restore_reg
from joint_grid_search import performance_metrics
from pairs_strategy_experiments import market, price
from risk_free import treasury_daily_returns


def hedge_settings(root):
    settings = load_baseline(root, variant=2)["backtest"]
    initial = settings["initial_capital"]
    fee = settings["cost_bps_per_leg"] / 10000
    assert fee == 0.0003 and settings["idle_interest"]
    return initial, fee


def hedge_directory(root, folder):
    out = root / "outputs/equal_dollar_hedge" / folder.parent.name / folder.name
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_hedge_accounts(folder):
    selected = pd.read_csv(folder / "selected_pairs.csv")
    daily = pd.read_csv(folder / "pair_daily.csv.gz", parse_dates=["Date"])
    trades = pd.read_csv(folder / "trades.csv", parse_dates=["Entry Date", "Exit Date"])
    saved = pd.read_csv(folder / "portfolio_daily.csv", parse_dates=["Date"], index_col="Date")
    windows = pd.read_csv(folder / "window_summary.csv", index_col="Window")
    return selected, daily, trades, saved, windows


def load_hedge_prices(saved, selected):
    rates = treasury_daily_returns(saved.index)
    symbols = sorted(set(selected.A) | set(selected.B))
    prices = pd.DataFrame({s: price(s, "historical").reindex(saved.index) for s in symbols})
    return rates, prices


def verify_hedge_replay(base, equal, saved, eg, dollar, trades):
    keys = ["Window", "A", "B", "Entry Date", "Exit Date", "Direction"]
    for path in [base, equal]:
        assert path.index.equals(saved.index)
        np.testing.assert_array_equal(path["Active Pairs"], saved["Active Pairs"])
    for col in ["Equity", "Net Return", "Costs ($)", "Interest ($)", "Turnover"]:
        np.testing.assert_allclose(base[col], saved[col], atol=1e-8)
    for ledger in [eg, dollar]:
        pd.testing.assert_frame_equal(
            ledger[keys].sort_values(keys, ignore_index=True),
            trades[keys].sort_values(keys, ignore_index=True),
        )
    np.testing.assert_allclose(
        eg.set_index(keys)["Net P/L ($)"].sort_index(),
        trades.set_index(keys)["Net P/L ($)"].sort_index(),
        atol=1e-7,
    )
    np.testing.assert_allclose(
        dollar["Entry Price A"] * dollar["Units A"], -dollar["Entry Price B"] * dollar["Units B"]
    )
    return keys


def matched_ledgers(args, saved):
    """Reconstruct both hedge books on the saved trades for comparison and attribution."""
    _, _, trades, *_ = args
    base, eg = replay_book(*args, sizing=lambda pair: pair.Beta)
    equal, dollar = replay_book(*args, sizing=lambda pair: 1.0)
    keys = verify_hedge_replay(base, equal, saved, eg, dollar, trades)
    return base, eg, equal, dollar, keys


def hedge_metrics(base, eg, initial, equal, dollar):
    metrics = pd.DataFrame(
        {
            "Baseline 2": performance_metrics(base, eg, initial),
            "Equal dollars": performance_metrics(equal, dollar, initial),
        }
    )
    return metrics


def save_hedge_results(metrics, out, equal, dollar):
    metrics.to_csv(out / "metrics.csv")
    equal.to_csv(out / "portfolio_daily.csv")
    dollar.to_csv(out / "trades.csv", index=False)


def show_hedge_metrics(metrics):
    view = metrics.loc[
        [
            "Cumulative Return",
            "Annualized Return",
            "Annualized Volatility",
            "Sharpe Ratio",
            "Maximum Drawdown",
            "Number of Trades",
            "Win Rate",
            "Turnover (x)",
            "Transaction Costs ($)",
        ]
    ]
    display(
        view.style.format("{:,.3f}").format(
            "{:.2%}",
            subset=(
                [
                    "Cumulative Return",
                    "Annualized Return",
                    "Annualized Volatility",
                    "Maximum Drawdown",
                    "Win Rate",
                ],
                slice(None),
            ),
        )
    )


def plot_hedge_performance(base, equal, initial):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 6), layout="constrained")
    for label, path, color in [
        ("Baseline 2", base, "#596577"),
        ("Equal dollars", equal, "#08796e"),
    ]:
        axes[0].plot(path.index, 100 * (path.Equity / initial - 1), label=label, color=color)
        axes[1].plot(
            path.index,
            100 * (path.Equity / path.Equity.cummax().clip(lower=initial) - 1),
            color=color,
        )
    axes[0].legend()
    for ax, label in zip(axes, ["Cumulative return (%)", "Drawdown (%)"]):
        ax.set_ylabel(label)
        ax.grid(alpha=0.2)
    plt.show()


def trade_effects(eg, keys, dollar, fee):
    assert eg.Beta.gt(0).all()
    np.testing.assert_array_equal(eg[keys], dollar[keys])
    t = eg[keys + ["Beta", "Exit Reason"]].copy()
    t["Pair"] = ["–".join(sorted(p)) for p in zip(t.A, t.B)]
    t["Imbalance"] = t.Direction * (1 - t.Beta) / (1 + t.Beta)
    ra = eg["Exit Price A"] / eg["Entry Price A"] - 1
    rb = eg["Exit Price B"] / eg["Entry Price B"] - 1
    t["Common move"] = (ra + rb) / 2
    t["Gross effect"] = -t.Imbalance * t["Common move"] / (1 + fee)
    t["Fee effect"] = (
        eg["Costs ($)"] / eg["Entry Equity ($)"] - dollar["Costs ($)"] / dollar["Entry Equity ($)"]
    )
    t["Return change"] = dollar["Net Return"] - eg["Net Return"]
    np.testing.assert_allclose(t["Gross effect"] + t["Fee effect"], t["Return change"], atol=1e-12)
    return t


def market_returns(saved):
    spy = market().pct_change(fill_method=None).reindex(saved.index)
    assert spy.notna().all()
    return spy


def portfolio_exposure(base, rates, spy, equal):
    exposure = pd.DataFrame(
        {"Baseline 2": exposures(base, rates, spy), "Equal dollars": exposures(equal, rates, spy)}
    )
    return exposure


def show_exposure(t, exposure):
    print(
        f"Average absolute entry imbalance across trades fell from {t.Imbalance.abs().mean():.2%} to zero."
    )
    display(exposure.round(5))


def show_trade_effects(t):
    print("Average net trade return change, in basis points")
    display((10000 * t[["Gross effect", "Fee effect", "Return change"]].mean()).round(3))


def wealth_attribution(base, initial, equal, dollar, eg, t, windows):
    start, alt = opening(base, initial), opening(equal, initial)
    growth = equal.groupby("Window").Equity.last() / alt
    future = growth.iloc[::-1].cumprod().iloc[::-1] / growth
    t["Direct $"] = dollar["Net P/L ($)"] - eg["Net P/L ($)"]
    t["Impact $"] = (
        dollar["Net P/L ($)"] * t.Window.map(start / alt) - eg["Net P/L ($)"]
    ) * t.Window.map(future)
    cash = (
        equal.groupby("Window")["Interest ($)"].sum() * start / alt
        - base.groupby("Window")["Interest ($)"].sum()
    ) * future
    w = windows[["Trading Start", "Selected Pairs"]].copy()
    w["Return change"] = growth - base.groupby("Window").Equity.last() / start
    w["Impact $"] = w["Return change"] * start * future
    w["Interest impact $"] = cash
    gap = equal.Equity.iloc[-1] - base.Equity.iloc[-1]
    np.testing.assert_allclose(
        w["Impact $"],
        t.groupby("Window")["Impact $"].sum().reindex(w.index, fill_value=0) + cash,
        atol=1e-6,
    )
    np.testing.assert_allclose(w["Impact $"].sum(), gap)
    pair = t.groupby("Pair")["Impact $"].sum().sort_values(ascending=False)
    return cash, w, gap, pair


def impact_concentration(t, pair, w):
    summary = pd.DataFrame(
        {
            k: concentration(x)
            for k, x in [("Trades", t["Impact $"]), ("Pairs", pair), ("Windows", w["Impact $"])]
        }
    ).T
    return summary


def save_attribution(t, out, pair, w):
    t.to_csv(out / "trade_impact.csv", index=False)
    pair.to_csv(out / "pair_impact.csv")
    w.to_csv(out / "window_impact.csv")


def show_concentration(gap, t, cash, summary):
    print(
        f"Ending wealth difference USD {gap:,.2f} including trade impact {t['Impact $'].sum():,.2f} and interest impact {cash.sum():,.2f}"
    )
    display(
        summary.style.format(
            {
                "Helped": "{:.0f}",
                "Hurt": "{:.0f}",
                "Gains $": "{:,.0f}",
                "Offsets $": "{:,.0f}",
                "Top 1 / gains": "{:.1%}",
                "Top 5 / gains": "{:.1%}",
            }
        )
    )


def largest_effects(t, eg, dollar):
    focus = pd.concat([t.nlargest(5, "Impact $"), t.nsmallest(5, "Impact $")]).copy()
    focus["Entry Date"] = focus["Entry Date"].dt.date
    focus["Base return"] = eg["Net Return"]
    focus["Equal return"] = dollar["Net Return"]
    return focus


def show_largest_effects(focus):
    display(
        focus[
            [
                "Pair",
                "Entry Date",
                "Beta",
                "Imbalance",
                "Common move",
                "Base return",
                "Equal return",
                "Impact $",
            ]
        ]
        .style.hide(axis="index")
        .format(
            {
                "Beta": "{:.4f}",
                "Imbalance": "{:+.1%}",
                "Common move": "{:+.2%}",
                "Base return": "{:+.2%}",
                "Equal return": "{:+.2%}",
                "Impact $": "{:+,.0f}",
            }
        )
    )


def plot_attribution(pair, w):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, values, title in [
        (axes[0], pd.concat([pair.head(), pair.tail()]), "Largest pair gains and losses"),
        (axes[1], w["Impact $"], "Windows including interest"),
    ]:
        values.plot.barh(ax=ax, color=np.where(values > 0, "#08796e", "#b95031"))
        ax.invert_yaxis()
        ax.axvline(0, color="0.3", lw=0.8)
        ax.set(title=title, xlabel="Contribution to ending wealth (USD)")
    plt.show()


def hedge_comparison(base, rates, initial, equal):
    compare = partial(em.compare_paths, reference=base["Net Return"], rates=rates, capital=initial)
    restore = partial(
        em.restored_windows,
        test=equal["Net Return"],
        reference=base["Net Return"],
        windows=equal.Window,
        compare=compare,
    )
    return compare, restore


def window_stress(w, restore):
    best = w["Impact $"].nlargest(5).index
    stress = pd.DataFrame(
        {f"Restore {k} best": restore(best[:k]) for k in [0, 1, 2, 3, 5]}
        | {
            "Restore worst": restore(w["Impact $"].nsmallest(1).index),
        }
    ).T
    return best, stress


def show_window_stress(best, restore, w, stress):
    print("Best windows in order", list(best))
    print(
        "Minimum Sharpe gain when restoring any single window",
        round(min(restore([i])["Δ Sharpe"] for i in w.index), 4),
    )
    display(stress.round(4))


def restore_hedges(args, compare):
    checks = {}
    for label, rule in [
        ("Restore REG–FRT", restore_reg),
        ("Restore all 75/25 or more extreme", restore_extreme),
    ]:
        hybrid, hybrid_trades = replay_book(*args, sizing=rule)
        checks[label] = compare(hybrid["Net Return"]) | {
            "Volatility": hybrid["Net Return"].std() * np.sqrt(252)
        }
    extreme = pd.DataFrame(checks).T
    return extreme


def window_volatility(equal, base, w):
    w = w.copy()
    w["Vol change"] = (
        equal.groupby("Window")["Net Return"].std() - base.groupby("Window")["Net Return"].std()
    ) * np.sqrt(252)
    return w


def show_extreme_hedges(t, extreme):
    severe = t.Imbalance.abs().ge(0.5)
    print(
        f"{severe.sum()} of {len(t)} trades had at least a 75/25 split. Impact USD {t.loc[severe, 'Impact $'].sum():,.2f}."
    )
    display(extreme.round(4))


def plot_hedge_volatility(t, w):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4), layout="constrained")
    axes[0].scatter(
        t.Imbalance.abs() * 100, t["Return change"] * 100, s=23, alpha=0.65, color="#376e99"
    )
    axes[0].axvline(50, color="0.5", ls="--")
    axes[0].set(xlabel="Absolute entry imbalance (%)", ylabel="Trade return change (pp)")
    axes[1].bar(
        w.index, w["Vol change"] * 100, color=np.where(w["Vol change"] < 0, "#08796e", "#b95031")
    )
    axes[1].set(xticks=w.index, xlabel="Trading window", ylabel="Annualized volatility change (pp)")
    for ax in axes:
        ax.axhline(0, color="0.3", lw=0.8)
    plt.show()


def complete_window_moments(windows, base, equal, rates):
    complete = windows.index[~windows.Shortened]
    n = len(complete)
    b, e = [
        moments(path["Net Return"], rates, base.Window).loc[complete].to_numpy()
        for path in (base, equal)
    ]
    return complete, n, b, e


def observed_change(b, e, compare, equal, complete):
    observed = differences(b[None], e[None])[0]
    np.testing.assert_allclose(
        observed[0], compare(equal.loc[equal.Window.isin(complete), "Net Return"])["Δ Sharpe"]
    )
    return observed


def bootstrap_hedges(b, e):
    draws = {size: paired_blocks(b, e, size, 6100 + size) for size in (1, 2, 4)}
    return draws


def hedge_intervals(draws, observed):
    intervals = pd.DataFrame(
        [
            {
                "Block (windows)": size,
                "Measure": name,
                "Change": observed[i],
                "Low": np.quantile(d[:, i], 0.025),
                "High": np.quantile(d[:, i], 0.975),
            }
            for size, d in draws.items()
            for i, name in enumerate(["Sharpe", "Volatility"])
        ]
    )
    return intervals


def show_hedge_intervals(intervals):
    formatted = intervals.copy()
    formatted.loc[formatted.Measure.eq("Volatility"), ["Change", "Low", "High"]] *= 100
    display(
        formatted.style.hide(axis="index").format(
            {"Change": "{:+.3f}", "Low": "{:+.3f}", "High": "{:+.3f}"}
        )
    )


def swap_years(n, e, b, observed):
    assert n % 2 == 0
    swap = np.repeat(np.array(list(product([False, True], repeat=n // 2))), 2, axis=1)[:, :, None]
    swaps = differences(np.where(swap, e, b), np.where(swap, b, e))
    tail = (swaps[:, 0] >= observed[0] - 1e-12).mean()
    return swaps, tail


def plot_hedge_intervals(draws, observed):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for i, (ax, label, scale) in enumerate(
        zip(axes, ["Sharpe change", "Volatility change (pp)"], [1, 100])
    ):
        ax.hist(draws[2][:, i] * scale, bins=50, color="#6898b7")
        ax.axvline(0, color="#a43b26", label="No change")
        ax.axvline(observed[i] * scale, color="#143956", ls="--", label="Observed")
        ax.set(xlabel=label, ylabel="One-year block samples")
        ax.legend()
    plt.show()
