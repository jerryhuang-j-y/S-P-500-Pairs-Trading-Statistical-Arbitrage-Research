"""Discount study calculations and figures."""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

import experiment_metrics as em
from allocation_analysis import concentration
from allocation_experiments import REPEATED_STOCKS
from experiment_metrics import moments, paired_blocks, sharpe


def discount_capital(windows2):
    control2 = "Baseline 2"
    start = windows2.set_index("Window")["Initial Capital"]
    capital2 = start.iloc[0]
    return control2, start, capital2


def verify_stock_weights(selected2, name_weights):
    legs = selected2.melt(id_vars="Window", value_vars=["A", "B"], value_name="Stock")
    freq = legs.groupby(["Window", "Stock"]).size()
    for leg in ["A", "B"]:
        name_weights["Count " + leg] = freq.reindex(
            pd.MultiIndex.from_frame(name_weights[["Window", leg]])
        ).to_numpy()
    name_weights["Raw"] = 1 / name_weights[["Count A", "Count B"]].max(axis=1)
    name_weights["Equal"] = 1 / name_weights.groupby("Window").A.transform("size")
    np.testing.assert_allclose(
        name_weights.Weight, name_weights.Raw / name_weights.groupby("Window").Raw.transform("sum")
    )
    np.testing.assert_allclose(name_weights.groupby("Window").Weight.sum(), 1.0)


def show_example_weights(name_weights):
    display(
        name_weights.loc[
            name_weights.Window.eq(7), ["A", "B", "Count A", "Count B", "Raw", "Equal", "Weight"]
        ]
        .style.hide(axis="index")
        .format({"Raw": "{:.3f}", "Equal": "{:.1%}", "Weight": "{:.1%}"})
    )


def impact_columns():
    group, pnl = "Industry Group", "Net P/L ($)"
    cols = [
        "Window",
        "Pair",
        group,
        "Entry Date",
        "Base weight",
        "Weight",
        pnl + "_base",
        "Direct $",
        "Impact $",
    ]
    return group, pnl, cols


def discount_concentration(nt, nw):
    npairs = nt.groupby("Pair")["Impact $"].sum().sort_values(ascending=False)
    nsummary = pd.DataFrame(
        {
            "Trades": concentration(nt["Impact $"]),
            "Traded pairs": concentration(npairs),
            "Windows incl. interest": concentration(nw),
        }
    ).T
    return npairs, nsummary


def save_discount_impacts(nt, out2, npairs):
    nt.to_csv(out2 / "repeat_trade_attribution.csv", index=False)
    npairs.to_csv(out2 / "repeat_pair_attribution.csv")


def extreme_trades(nt, cols):
    nranked = nt.sort_values("Impact $", ascending=False)
    examples = pd.concat([nranked.head(5), nranked.tail(5).iloc[::-1]])[cols].copy()
    examples["Entry Date"] = examples["Entry Date"].dt.date
    return examples


def show_extreme_trades(examples, pnl):
    display(
        examples.style.hide(axis="index").format(
            {
                "Base weight": "{:.1%}",
                "Weight": "{:.1%}",
                pnl + "_base": "{:,.0f}",
                "Direct $": "{:+,.0f}",
                "Impact $": "{:+,.0f}",
            }
        )
    )


def show_discount_pairs(npairs, nt):
    top_pairs = pd.DataFrame(
        {"Discount impact ($)": npairs, "Trades": nt.groupby("Pair").size()}
    ).sort_values("Discount impact ($)", ascending=False)
    display(pd.concat([top_pairs.head(), top_pairs.tail()]).round(2))


def discount_windows(name_stats, windows2, name_weights, nw, nc):
    name_windows = name_stats.set_index("Window")[["Return", "Original selected pairs"]].copy()
    name_windows["Start"] = windows2.set_index("Window")["Trading Start"]
    name_windows["Moved"] = (
        (0.5 * (name_weights.Weight - name_weights.Equal).abs()).groupby(name_weights.Window).sum()
    )
    name_windows["Impact $"] = nw
    name_windows["Interest impact $"] = nc
    name_windows["Return change"] = (
        name_windows.Return - windows2.set_index("Window")["Cumulative Return"]
    )
    moved = name_windows.Moved.gt(1e-8)
    return name_windows, moved


def discount_risk_summary(name_risk, control2, name_windows, moved):
    name_vols = name_risk.pivot(index="Window", columns="Method", values="Volatility")
    name_windows["Vol change"] = name_vols[REPEATED_STOCKS] - name_vols[control2]
    name_risk_avg = (
        name_risk.loc[name_risk.Window.isin(moved[moved].index)]
        .groupby("Method")
        .mean()
        .drop(columns="Window")
    )
    return name_risk_avg


def save_discount_risk(name_windows, out2, name_risk):
    name_windows.to_csv(out2 / "repeat_window_attribution.csv")
    name_risk.to_csv(out2 / "repeat_risk.csv", index=False)


def show_risk_summary(name_risk_avg, moved, nw, name_windows):
    display(
        name_risk_avg.style.format("{:.3f}").format(
            "{:.2%}", subset=["Largest stock budget", "Largest pair", "Volatility"]
        )
    )
    print(
        f"Weights changed in {moved.sum()} of {len(moved)} windows. Returns improved in {(nw[moved] > 0).sum()} "
        f"and volatility fell in {(name_windows.loc[moved, 'Vol change'] < 0).sum()}."
    )


def show_changed_windows(name_windows, moved):
    display(
        name_windows.loc[
            moved, ["Start", "Moved", "Return change", "Vol change", "Impact $"]
        ].style.format(
            {
                "Moved": "{:.1%}",
                "Return change": "{:+.2%}",
                "Vol change": "{:+.2%}",
                "Impact $": "{:+,.0f}",
            }
        )
    )


def plot_discount_impact(name_path, portfolio2, nw):
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), layout="constrained")
    axes[0].plot(name_path.index, name_path.Equity - portfolio2.Equity, color="#29538a")
    axes[0].set(ylabel="Wealth difference ($)", title="Discount repeated stocks minus Baseline 2")
    axes[1].bar(nw.index, nw, color=np.where(nw >= 0, "#11796b", "#bc5939"))
    axes[1].set(xticks=nw.index, xlabel="Trading window", ylabel="Ending wealth impact ($)")
    for ax in axes:
        ax.axhline(0, color="0.3", lw=0.7)
        ax.grid(axis="y", alpha=0.2)
    plt.show()


def discount_comparison(portfolio2, rf2, capital2, name_path, name_metrics):
    compare_paths = partial(
        em.compare_paths,
        reference=portfolio2["Net Return"],
        rates=rf2,
        capital=capital2,
        labels=("Baseline", "Discount"),
    )
    r_name = name_path["Net Return"]
    r_equal = portfolio2["Net Return"]
    np.testing.assert_allclose(sharpe(r_name, rf2), name_metrics["Sharpe Ratio"])
    return compare_paths, r_name, r_equal


def reset_windows(r_name, r_equal, portfolio2, compare_paths, nw, moved):
    reset = partial(
        em.restored_windows,
        test=r_name,
        reference=r_equal,
        windows=portfolio2.Window,
        compare=compare_paths,
    )
    top_windows = nw.nlargest(5).index
    stability = pd.DataFrame(
        {f"Reset {k} best": reset(top_windows[:k]) for k in [0, 1, 2, 3, 5]}
        | {
            "Reset worst": reset(nw.nsmallest(1).index),
        }
    ).T
    one_at_time = pd.DataFrame({w: reset([w]) for w in moved[moved].index}).T
    return top_windows, stability, one_at_time


def show_sensitivity(top_windows, one_at_time, stability):
    print("Best windows in order", list(top_windows))
    print(
        "Smallest Sharpe improvement after resetting any one affected window",
        round(one_at_time["Δ Sharpe"].min(), 4),
    )
    display(
        stability.style.format(
            {
                "Baseline Sharpe": "{:.4f}",
                "Discount Sharpe": "{:.4f}",
                "Δ Sharpe": "{:+.4f}",
                "Δ wealth ($)": "{:+,.2f}",
            }
        )
    )


def show_null_test(name_metrics, null_sharpe):
    observed = name_metrics["Sharpe Ratio"]
    print(
        f"{(null_sharpe >= observed).sum():,} of {len(null_sharpe):,} shuffles matched or exceeded the observed Sharpe "
        f"({(null_sharpe >= observed).mean():.2%})."
    )
    return observed


def discount_moments(windows2, r_equal, r_name, rf2, portfolio2):
    complete = windows2.loc[~windows2.Shortened, "Window"]
    b, e = [moments(r, rf2, portfolio2.Window).loc[complete].to_numpy() for r in (r_equal, r_name)]
    return b, e


def bootstrap_discount(change, b, e):
    block_results = {
        size: (change, paired_blocks(b, e, size, 60350 + size)[:, 0]) for size in (1, 2, 4)
    }
    return block_results


def discount_intervals(block_results):
    ranges = pd.DataFrame(
        [
            {
                "Block (windows)": size,
                "Observed Δ": point,
                "2.5%": np.quantile(dist, 0.025),
                "97.5%": np.quantile(dist, 0.975),
                "Share ≤ 0": (dist <= 0).mean(),
            }
            for size, (point, dist) in block_results.items()
        ]
    ).set_index("Block (windows)")
    return ranges


def verify_intervals(portfolio2, windows2, ranges, compare_paths, r_name):
    complete_dates = portfolio2.Window.isin(windows2.loc[~windows2.Shortened, "Window"])
    np.testing.assert_allclose(
        ranges["Observed Δ"], compare_paths(r_name.loc[complete_dates])["Δ Sharpe"]
    )


def plot_discount_tests(null_sharpe, observed, block_results):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), layout="constrained")
    for ax, draws, title, reference, label in [
        (axes[0], null_sharpe, "Shuffled pair weights", observed, "Actual Sharpe"),
        (axes[1], block_results[2][1], "One-year blocks", 0, "No improvement"),
    ]:
        ax.hist(draws, bins=50, color="#6f94b5", alpha=0.9)
        ax.axvline(reference, color="#a13b25", lw=2, label=label)
        ax.set(title=title, ylabel="Simulations")
        ax.legend()
    axes[0].set_xlabel("Sharpe ratio")
    axes[1].set_xlabel("Discount Sharpe minus Baseline 2 Sharpe")
    plt.show()
