"""Screen study calculations and figures."""

from dataclasses import replace

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

import pairs_strategy_experiments as ex
from baseline import load_baseline, run_baseline
from experiment_metrics import report
from risk_free import treasury_daily_returns


def screen_settings(root):
    cfg = load_baseline(root, variant=2)
    settings = cfg["backtest"]
    fee = settings["cost_bps_per_leg"] / 10_000
    assert fee == 0.0003 and settings["idle_interest"]
    return fee


def load_screen_book(root):
    folder = run_baseline(root, variant=2)
    daily = pd.read_csv(folder / "portfolio_daily.csv", index_col="Date", parse_dates=["Date"])
    pairs = pd.read_csv(folder / "selected_pairs.csv")
    rf = treasury_daily_returns(daily.index)
    keys = ["Window", "A", "B"]
    return daily, pairs, rf, keys


def verify_inherited_pairs(rules, keys, pairs):
    book_folder = ex.book_path(rules.schedule)
    assert book_folder.name.endswith("entry_z_3_exit_z_0.5_stop_z_4_reentry_retreat_1")
    grid_pairs = pd.read_csv(book_folder / "selected_pairs.csv")
    fields = keys + ["Industry Group Code", "Beta", "Spread Mean", "Spread Std"]
    pd.testing.assert_frame_equal(
        grid_pairs[fields].sort_values(keys).reset_index(drop=True),
        pairs[fields].sort_values(keys).reset_index(drop=True),
    )


def screen_scenarios(portfolio_variants, rules, funding):
    portfolios, counts, schedules = {}, {}, {}
    for screen, label in [(False, "Control"), (True, "Screen")]:
        live, blended, exits, funded, amounts = portfolio_variants(screen, rules)
        schedules[label] = amounts
        portfolios["Pairs / " + label] = live
        portfolios["08_1 / " + label] = blended
        counts["Pairs / " + label] = int(exits.sum())
        counts["08_1 / " + label] = int(exits[funded].sum())
        if not screen:
            reference, trips, allocation = ex.funded_portfolio(
                rules, "trading profit gate", 0.1, funding
            )
            np.testing.assert_allclose(blended, reference, atol=1e-12)
            assert exits[funded].sum() == trips.sum()
            pd.testing.assert_series_equal(amounts, allocation)
    return portfolios, counts, schedules


def screen_returns(portfolios, daily):
    comparison = pd.DataFrame(portfolios)[
        ["Pairs / Control", "Pairs / Screen", "08_1 / Control", "08_1 / Screen"]
    ]
    assert comparison.index.equals(daily.index) and np.isfinite(comparison).all().all()
    return comparison


def show_funding_schedule(schedules):
    print("Funded half-year windows in the SPY allocation")
    print(pd.DataFrame(schedules).sum().astype(int).to_string())


def screen_metrics(comparison, rf, counts):
    stats = report(comparison, rf)
    stats["Trades"] = pd.Series(counts)
    return stats


def plot_screen(comparison, rf):
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.7), sharey=True, layout="constrained")
    for ax, prefix, title in zip(
        axes,
        ["Pairs", "08_1"],
        ["Industry-balanced pairs", "Conditional pairs funding with 10% SPY"],
    ):
        for variant, color in [("Control", "#586d80"), ("Screen", "#087e75")]:
            r = comparison[f"{prefix} / {variant}"]
            ax.plot(r.index, (1 + r).cumprod() - 1, color=color, label=variant, lw=1.6)
        ax.plot(rf.index, (1 + rf).cumprod() - 1, color="#bd792d", ls="--", lw=1.2, label="Bills")
        ax.set_title(title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(axis="y", alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, loc="upper left")
    axes[0].set_ylabel("Cumulative net return")
    plt.show()


def sizing_scenarios(budgets, hedges, rules, portfolio_variants, counts, comparison):
    sizing_returns, sizing_counts, funded_windows = {}, {}, {}
    for screen, label in [(False, "Control"), (True, "Screen")]:
        for budget, method in budgets.items():
            for hedge, sizing in hedges.items():
                variant = replace(rules, budget=method, hedge=sizing)
                live, blended, exits, funded, amounts = portfolio_variants(screen, variant)
                assert exits.sum() == counts["Pairs / " + label]
                if variant == rules:
                    np.testing.assert_allclose(live, comparison["Pairs / " + label])
                    np.testing.assert_allclose(blended, comparison["08_1 / " + label])
                for portfolio, series, trades_done, windows in [
                    ("Pairs", live, exits.sum(), len(amounts)),
                    ("Pairs + SPY", blended, exits[funded].sum(), amounts.sum()),
                ]:
                    key = portfolio, budget, hedge, label
                    sizing_returns[key] = series
                    sizing_counts[key] = int(trades_done)
                    funded_windows[key] = int(windows)
    return sizing_returns, sizing_counts, funded_windows


def sizing_summary(sizing_returns, rf, sizing_counts, funded_windows):
    sizing_stats = report(sizing_returns, rf).rename(columns={"Adjusted Sharpe": "Project"})
    sizing_stats.index.names = ["Portfolio", "Budget", "Hedge", "Screen"]
    sizing_stats["Trades"] = pd.Series(sizing_counts)
    sizing_stats["Windows"] = pd.Series(funded_windows)
    sizing_stats = sizing_stats.sort_index()
    return sizing_stats


def plot_sizing(sizing_stats):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True, layout="constrained")
    for ax, portfolio in zip(axes, ["Pairs", "Pairs + SPY"]):
        data = sizing_stats.loc[portfolio, "Project"].unstack("Screen")
        y = np.arange(len(data))
        for offset, label, color in [(-0.18, "Control", "#8796a5"), (0.18, "Screen", "#087e75")]:
            bars = ax.barh(y + offset, data[label], height=0.32, label=label, color=color)
            ax.bar_label(bars, fmt="%.3f", padding=3, fontsize=8)
        ax.set_title(portfolio)
        ax.set_xlabel("Project Sharpe")
        ax.set_yticks(y, [f"{b}  ·  {h}" for b, h in data.index])
        ax.set_xlim(0, sizing_stats.Project.max() * 1.17)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.25)
    axes[0].invert_yaxis()
    axes[0].legend(loc="lower center", bbox_to_anchor=(0.5, 1.07), ncol=2, frameon=False)
    plt.show()
