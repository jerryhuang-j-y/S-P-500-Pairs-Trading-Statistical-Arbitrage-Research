"""Activity study calculations and figures."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import Markdown, display
from matplotlib.ticker import MaxNLocator, PercentFormatter

from allocation_analysis import key_set


def activity_directory(root):
    OUT = root / "outputs/pair_activity_baseline_2"
    OUT.mkdir(parents=True, exist_ok=True)
    return OUT


def load_activity(folder):
    selected = pd.read_csv(folder / "selected_pairs.csv")
    trades = pd.read_csv(folder / "trades.csv", parse_dates=["Entry Date", "Exit Date"])
    daily = pd.read_csv(folder / "pair_daily.csv.gz", parse_dates=["Date"])
    windows = pd.read_csv(
        folder / "window_summary.csv", parse_dates=["Trading Start", "Trading End Exclusive"]
    )
    KEYS = ["Window", "A", "B"]
    return selected, trades, daily, windows, KEYS


def verify_activity(daily, trades, selected, windows):
    active_daily = daily.loc[daily.Position.ne(0)]
    active_keys = key_set(active_daily)
    trade_keys = key_set(trades)
    selected_keys = key_set(selected)
    assert active_keys == trade_keys, "Daily active positions and executed trade entries disagree"
    assert active_keys <= selected_keys
    assert key_set(daily) == selected_keys
    assert set(selected.Window) <= set(windows.Window)
    for frame, date_column in [(trades, "Entry Date"), (daily, "Date")]:
        audit = frame.merge(
            windows[["Window", "Trading Start", "Trading End Exclusive"]],
            on="Window",
            how="left",
            validate="many_to_one",
        )
        assert (
            audit[date_column].ge(audit["Trading Start"])
            & audit[date_column].lt(audit["Trading End Exclusive"])
        ).all()
    return active_daily, active_keys


def audit_pairs(selected, KEYS, trades, active_daily):
    pair_audit = selected[KEYS].copy()
    entry_stats = trades.groupby(KEYS).agg(
        Entries=("Entry Date", "size"), First_entry=("Entry Date", "min")
    )
    active_stats = active_daily.groupby(KEYS).size().rename("Active sessions")
    pair_audit = pair_audit.join(entry_stats, on=KEYS).join(active_stats, on=KEYS)
    pair_audit["Entries"] = pair_audit["Entries"].fillna(0).astype(int)
    pair_audit["Active sessions"] = pair_audit["Active sessions"].fillna(0).astype(int)
    pair_audit["Ever active"] = pair_audit["Active sessions"].gt(0)
    assert pair_audit["Ever active"].equals(pair_audit.Entries.gt(0))
    return pair_audit


def count_windows(windows, selected, pair_audit):
    window_counts = windows[
        ["Window", "Trading Start", "Trading End Exclusive", "Shortened"]
    ].set_index("Window")
    window_counts["Selected pairs"] = (
        selected.groupby("Window").size().reindex(window_counts.index, fill_value=0)
    )
    window_counts["Pairs that became active"] = (
        pair_audit.groupby("Window")["Ever active"]
        .sum()
        .reindex(window_counts.index, fill_value=0)
        .astype(int)
    )
    window_counts["Pairs that never traded"] = (
        window_counts["Selected pairs"] - window_counts["Pairs that became active"]
    )
    window_counts["Share that became active"] = window_counts[
        "Pairs that became active"
    ] / window_counts["Selected pairs"].replace(0, np.nan)
    return window_counts


def verify_counts(window_counts, windows, selected, active_keys):
    np.testing.assert_array_equal(
        window_counts["Selected pairs"],
        windows.set_index("Window").loc[window_counts.index, "Selected Pairs"],
    )
    assert window_counts["Pairs that never traded"].ge(0).all()
    assert window_counts["Selected pairs"].sum() == len(selected)
    assert window_counts["Pairs that became active"].sum() == len(active_keys)


def show_activity(window_counts):
    display(window_counts.style.format({"Share that became active": "{:.1%}"}, na_rep="—"))
    print(
        "Passed: selected counts match saved windows; active pairs match unique executed-trade pairs; all dates stay within their windows."
    )


def plot_activity(window_counts, OUT):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})
    x = np.arange(len(window_counts))
    active = window_counts["Pairs that became active"].to_numpy()
    idle = window_counts["Pairs that never traded"].to_numpy()
    total = window_counts["Selected pairs"].to_numpy()
    labels = [
        f"W{window}*" if row.Shortened else f"W{window}" for window, row in window_counts.iterrows()
    ]
    fig, axes = plt.subplots(
        2, 1, figsize=(14, 8), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    axes[0].bar(x, active, color="#2878a5", label="Became active at least once")
    axes[0].bar(x, idle, bottom=active, color="#dce5ec", label="Selected, never traded")
    for position, a, t in zip(x, active, total):
        if a:
            axes[0].text(
                position, a / 2, str(a), ha="center", va="center", color="white", fontsize=9
            )
        axes[0].text(position, t + 0.25, str(t), ha="center", va="bottom", fontsize=9)
    axes[0].set(
        title="Selected pairs and pairs that actually traded in each window",
        ylabel="Number of pairs",
        ylim=(0, max(total.max() * 1.18, 2)),
    )
    axes[0].yaxis.set_major_locator(MaxNLocator(integer=True))
    axes[0].grid(axis="y", alpha=0.2)
    axes[0].set_axisbelow(True)
    axes[0].legend()
    axes[1].plot(x, window_counts["Share that became active"], marker="o", color="#559b87")
    axes[1].set(
        ylabel="Share ever active",
        xlabel="Trading window (* shortened final window)",
        ylim=(-0.05, 1.1),
        xticks=x,
        xticklabels=labels,
    )
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "selected_vs_active_pairs_by_window.png", dpi=160, bbox_inches="tight")
    plt.show()


def show_totals(window_counts):
    total_selected = int(window_counts["Selected pairs"].sum())
    total_active = int(window_counts["Pairs that became active"].sum())
    total_idle = total_selected - total_active
    share = total_active / total_selected if total_selected else np.nan
    display(
        Markdown(
            f"Across **{len(window_counts)} windows**, **{total_active} of {total_selected} selected pair-windows "
            f"({share:.1%})** entered at least one trade; **{total_idle}** never traded. "
            "These are pair-window counts, rather than distinct ticker pairs across the entire history."
        )
    )


def save_activity(window_counts, OUT, pair_audit):
    window_counts.to_csv(OUT / "selected_vs_active_pairs_by_window.csv")
    pair_audit.to_csv(OUT / "selected_pair_activity_audit.csv", index=False)
