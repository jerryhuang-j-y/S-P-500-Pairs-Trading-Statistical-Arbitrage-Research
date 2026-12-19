"""Grid study calculations and figures."""

import json
from functools import partial
from itertools import combinations
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from IPython.display import Markdown, display
from matplotlib.ticker import PercentFormatter

from experiment_books import swept_winner
from experiment_metrics import report
from joint_grid_search import GridSearch
from pairs_strategy_experiments import sharpe as daily_excess_sharpe
from risk_free import treasury_daily_returns


def load_grid_settings(root):
    CONFIG_PATH = root / "configs" / "reentry_grid_search.yaml"
    config = yaml.safe_load(CONFIG_PATH.read_text())
    settings = config["backtest"]
    return config, settings


def show_parameters(parameters):
    print(f"{len(parameters):,} feasible configurations")
    display(parameters.head())


def run_grid(RUN_GRID, root, settings, config):
    search = None
    if RUN_GRID:
        search = GridSearch(
            root,
            output=root / settings["output_root"],
            cost_bps=settings["cost_bps_per_leg"],
            initial_capital=settings["initial_capital"],
            end_exclusive=settings["end_exclusive"],
            grid_ranges=config["grid"],
        )
        print(f"Run folder {search.folder}")
        grid_results = search.run(max_workers=settings["max_workers"])
        print(grid_results["Status"].value_counts().to_string())
        print(search.folder / "grid_summary.csv")
        if not grid_results["Status"].eq("complete").all():
            raise RuntimeError(
                "The grid is incomplete. See the saved summary for configuration status."
            )
    return search


def load_saved_grid(root, RUN_GRID, search):
    CONFIG = root / "configs" / "reentry_grid_search.yaml"
    RUN_ID = "734dc00f6754140c8cc8"
    run = (
        search.folder
        if RUN_GRID
        else root / yaml.safe_load(CONFIG.read_text())["backtest"]["output_root"] / RUN_ID
    )
    manifest = json.loads((run / "search_manifest.json").read_text())
    grid = pd.read_csv(run / "grid_summary.csv")
    return run, manifest, grid


def verify_parameter_grid(grid, manifest):
    match_keys = [
        "formation_months",
        "trading_months",
        "correlation_threshold",
        "eg_significance",
        "entry_z",
        "exit_z",
        "stop_z",
    ]
    methods = {
        "retreat_1": "1σ retreat",
        "retreat_0.5": "0.5σ retreat",
        "quadratic": "Quadratic",
    }
    grid["Method"] = grid["reentry_method"].map(methods)
    assert grid["Status"].eq("complete").all()
    assert grid["Method"].notna().all()
    params = [*match_keys, "reentry_method"]
    expected = pd.DataFrame(manifest["parameters"])
    pd.testing.assert_frame_equal(
        grid[params].sort_values(params).reset_index(drop=True),
        expected[params].sort_values(params).reset_index(drop=True),
        check_dtype=False,
    )
    assert (
        grid[["First Trading Date", "Last Trading Date", "Trading Sessions"]].nunique().eq(1).all()
    )
    return match_keys, methods, params


def rank_grid(grid, params):
    metric = "Return / Volatility"
    assert grid["Annualized Volatility"].gt(0).all()
    grid[metric] = grid["Annualized Return"] / grid["Annualized Volatility"]
    assert np.isfinite(grid[metric]).all()
    grid = grid.sort_values(
        [metric, "Annualized Volatility", "Maximum Drawdown", *params],
        ascending=[False, True, True] + [True] * len(params),
    )
    return metric, grid


def show_grid_coverage(grid, manifest):
    display(
        Markdown(
            f"**{len(grid):,} completed configurations** · "
            f"{grid['First Trading Date'].iloc[0]} to {grid['Last Trading Date'].iloc[0]} · "
            f"{manifest['cost_bps_per_leg']:g} bps per leg per fill"
        )
    )


def show_rankings(metric, match_keys, grid):
    returns = [
        "Annualized Return",
        "Annualized Volatility",
        "Cumulative Return",
        "Maximum Drawdown",
    ]
    formats = {column: "{:.2%}" for column in returns} | {
        metric: "{:.3f}",
        "Transaction Costs ($)": "${:,.0f}",
        "Turnover (x)": "{:.1f}",
    }
    ranking = [
        *match_keys,
        "Method",
        metric,
        "Annualized Return",
        "Annualized Volatility",
        "Maximum Drawdown",
        "Number of Trades",
        "Re-entry Trades",
    ]
    display(grid[ranking].head(15).reset_index(drop=True).style.format(formats))
    return formats


def show_winner(grid, metric):
    winner = grid.iloc[0]
    display(
        Markdown(
            f"The best configuration uses **{winner['Method']}** with **{winner[metric]:.3f}** return / volatility, **{winner['Annualized Return']:.2%}** annualized net return, "
            f"**{winner['Annualized Volatility']:.2%}** annualized volatility, "
            f"and **{winner['Maximum Drawdown']:.2%}** maximum drawdown."
        )
    )
    return winner


def match_methods(grid, match_keys, metric, methods):
    matched = grid.pivot(index=match_keys, columns="Method", values=metric)[list(methods.values())]
    assert matched.notna().all().all()
    return matched


def method_summary(grid, matched, metric):
    best = grid.drop_duplicates("Method").set_index("Method").loc[matched.columns]
    summary = (
        grid.groupby("Method")
        .agg(
            Configurations=(metric, "size"),
            **{
                "Median return / volatility": (metric, "median"),
                "Median volatility": ("Annualized Volatility", "median"),
                "Median drawdown": ("Maximum Drawdown", "median"),
                "Median re-entries": ("Re-entry Trades", "median"),
                "Median turnover (x)": ("Turnover (x)", "median"),
                "Median costs ($)": ("Transaction Costs ($)", "median"),
            },
        )
        .loc[matched.columns]
    )
    summary["Best return / volatility"] = best[metric]
    counts = grid.groupby("Method")[["Re-entry Trades", "Re-entry Stop Exits"]].sum()
    summary["Protective stop share"] = counts["Re-entry Stop Exits"] / counts["Re-entry Trades"]
    return best, summary


def show_methods(summary):
    display(
        summary.style.format(
            {
                "Median return / volatility": "{:+.3f}",
                "Best return / volatility": "{:+.3f}",
                "Median volatility": "{:.2%}",
                "Median drawdown": "{:.2%}",
                "Median re-entries": "{:.1f}",
                "Median turnover (x)": "{:.1f}",
                "Median costs ($)": "${:,.0f}",
                "Protective stop share": "{:.1%}",
            }
        )
    )


def method_differences(matched):
    comparisons = []
    for left, right in combinations(matched.columns, 2):
        delta = matched[left] - matched[right]
        tie = np.isclose(delta, 0, atol=1e-10, rtol=0)
        comparisons.append(
            {
                "Method A": left,
                "Method B": right,
                "A wins": int(((delta > 0) & ~tie).sum()),
                "Ties": int(tie.sum()),
                "B wins": int(((delta < 0) & ~tie).sum()),
                "Median A minus B": delta.median(),
            }
        )
    head_to_head = pd.DataFrame(comparisons)
    return head_to_head


def show_differences(head_to_head):
    display(head_to_head.style.format({"Median A minus B": "{:+.3f}"}))


def show_median_difference(summary, winner, matched):
    median_method = summary["Median return / volatility"].idxmax()
    display(
        Markdown(
            f"**{winner['Method']}** has the highest individual return / volatility. "
            f"**{median_method}** has the highest median return / volatility across the {len(matched)} matched settings."
        )
    )


def plot_method_scores(matched):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    matched.boxplot(ax=ax, grid=False)
    ax.set(
        ylabel="Annualized return / volatility", title="Return / volatility across matched settings"
    )
    plt.show()


def schedule_scores(grid, metric):
    schedules = grid.pivot_table(
        index="formation_months", columns="trading_months", values=metric, aggfunc="median"
    )
    return schedules


def plot_schedule_scores(schedules):
    fig, ax = plt.subplots(figsize=(6, 4))
    image = ax.imshow(schedules, cmap="viridis", aspect="auto")
    ax.set(
        xticks=range(len(schedules.columns)),
        xticklabels=schedules.columns,
        yticks=range(len(schedules.index)),
        yticklabels=schedules.index,
        xlabel="Trading months",
        ylabel="Formation months",
        title="Median return / volatility by schedule",
    )
    for (i, j), value in np.ndenumerate(schedules.to_numpy()):
        if np.isfinite(value):
            color = "white" if image.norm(value) < 0.55 else "black"
            ax.text(j, i, f"{value:.2f}", ha="center", va="center", color=color)
    fig.colorbar(image, ax=ax, label="Median return / volatility")
    plt.show()


def parameter_sensitivity(grid, metric):
    parameter_summary = pd.concat(
        {
            name: grid.groupby(name)[metric].agg(Configurations="size", Median="median", Best="max")
            for name in ["correlation_threshold", "entry_z", "exit_z", "stop_z"]
        },
        names=["Parameter", "Value"],
    )
    return parameter_summary


def show_sensitivity(parameter_summary):
    display(parameter_summary.style.format({"Median": "{:+.3f}", "Best": "{:+.3f}"}))


def plot_winners(paths):
    fig, (equity_ax, drawdown_ax) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for method, (return_path, drawdown) in paths.items():
        color = equity_ax.plot(return_path, label=method)[0].get_color()
        drawdown_ax.plot(drawdown, color=color)
    equity_ax.set(
        ylabel="Cumulative net return", title="Highest return / volatility by re-entry method"
    )
    drawdown_ax.set(ylabel="Drawdown", xlabel="Date")
    for ax in (equity_ax, drawdown_ax):
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.axhline(0, color="0.6", linewidth=0.7)
        ax.grid(alpha=0.2)
    equity_ax.legend()
    fig.tight_layout()
    plt.show()


def winner_performance(histories, best, initial):
    paths = {}
    for method, equity in histories.items():
        return_path = equity / initial - 1
        drawdown = equity / equity.cummax().clip(lower=initial) - 1
        np.testing.assert_allclose(return_path.iloc[-1], best.at[method, "Cumulative Return"])
        paths[method] = return_path, drawdown
    return paths


def load_winner_paths(best, run):
    histories = {}
    for method, row in best.iterrows():
        # Resolve the configuration folder relative to this run so the notebook is portable.
        folder = run / Path(row["Output Folder"]).name
        daily = pd.read_csv(folder / "portfolio_daily.csv", parse_dates=["Date"]).set_index("Date")
        assert daily.index.is_unique and daily.index.is_monotonic_increasing
        histories[method] = daily["Equity"]
    return histories


def show_winners(best, match_keys, metric, formats):
    display(
        best[
            [
                *match_keys,
                metric,
                "Annualized Volatility",
                "Cumulative Return",
                "Annualized Return",
                "Maximum Drawdown",
                "Transaction Costs ($)",
                "Re-entry Trades",
            ]
        ].style.format(formats)
    )


def load_funding_grid(root):
    run = root / "outputs/reentry_grid_search/734dc00f6754140c8cc8"
    grid = pd.read_csv(run / "grid_summary.csv")
    assert len(grid) == 1056 and grid.Status.eq("complete").all()
    return run, grid


def select_winners(grid):
    winner = grid.loc[grid["Sharpe Ratio"].idxmax()]
    zero_rank = grid.loc[(grid["Annualized Return"] / grid["Annualized Volatility"]).idxmax()]
    return winner, zero_rank


def show_funding_winners(winner, zero_rank, grid):
    fields = [
        "entry_z",
        "exit_z",
        "stop_z",
        "Annualized Return",
        "Annualized Volatility",
        "Annualized Risk-Free Return",
        "Sharpe Ratio",
        "Turnover (x)",
    ]
    display(
        pd.DataFrame(
            {"Best vs Treasury": winner[fields], "Best vs zero (notebook 06_15)": zero_rank[fields]}
        ).T
    )
    print(f"Positive project Sharpes: {(grid['Sharpe Ratio'] > 0).sum()} / {len(grid)}")


def load_winner(run, winner):
    folder = run / Path(winner["Output Folder"]).name
    daily = pd.read_csv(folder / "portfolio_daily.csv", index_col="Date", parse_dates=["Date"])
    return folder, daily


def load_cash_history(daily, folder):
    rf = treasury_daily_returns(daily.index)
    audit = pd.read_csv(folder / "pair_daily.csv.gz", parse_dates=["Date"])
    return rf, audit


def verify_idle_balances(daily, audit, rf):
    sweep = partial(swept_winner, daily=daily, audit=audit, rf=rf)
    base, idle = sweep(0)
    np.testing.assert_allclose(base, daily["Net Return"], atol=1e-12)
    return sweep, base, idle


def funding_scenarios(base, sweep):
    cases = {
        "Grid winner, no sweep": base,
        "Grid winner, half yield": sweep(0.5)[0],
        "Grid winner, full yield": sweep(1)[0],
    }
    return cases


def funding_metrics(cases, rf):
    table = report(cases, rf)
    table["Daily excess Sharpe"] = [daily_excess_sharpe(r - rf) for r in cases.values()]
    return table


def window_growth(cases, daily):
    growth = (1 + pd.DataFrame(cases)).groupby(daily.Window).prod()
    return growth


def show_cash_effects(idle, daily, growth):
    display(
        pd.DataFrame(
            {
                "Idle share": idle.groupby(daily.Window).mean(),
                "Return change": growth.iloc[:, -1] - growth.iloc[:, 0],
            }
        ).round(4)
    )
