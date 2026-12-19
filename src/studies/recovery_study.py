"""Recovery study calculations and figures."""

from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display

from baseline import load_baseline
from stop_analysis import save_figure


def recovery_settings(root):
    params = load_baseline(root)["parameters"]
    BACKTEST_END = pd.Timestamp(load_baseline(root)["backtest"]["end_exclusive"])
    OUT = root / "outputs/stop_recovery_baseline_2"
    return params, BACKTEST_END, OUT


def load_stop_history(folder):
    trades = pd.read_csv(folder / "trades.csv")
    for col in ["Entry Date", "Exit Signal Date", "Exit Date"]:
        trades[col] = pd.to_datetime(trades[col])
    daily = pd.read_csv(folder / "pair_daily.csv.gz", parse_dates=["Date"])
    windows = pd.read_csv(folder / "window_summary.csv").set_index("Window")
    for col in ["Trading Start", "Trading End Exclusive"]:
        windows[col] = pd.to_datetime(windows[col])
    return trades, daily, windows


def check_stop_paths(daily, BACKTEST_END):
    KEYS = ["Window", "A", "B"]
    assert not daily.duplicated(KEYS + ["Date"]).any()
    assert np.isfinite(daily.z).all()
    assert daily.Date.max() < BACKTEST_END
    paths = {key: g.sort_values("Date").set_index("Date") for key, g in daily.groupby(KEYS)}
    return KEYS, paths


def executed_stops(trades, KEYS):
    stops = trades.loc[trades["Exit Reason"].eq("Stop loss")].copy().reset_index(drop=True)
    assert not stops.duplicated(KEYS).any()
    if stops.empty:
        raise ValueError("The selected configuration has no executed stop-loss trades.")
    return stops


def figure_writer(OUT):
    OUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "figure.figsize": (11, 4),
            "axes.grid": True,
            "grid.alpha": 0.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    savefig = partial(save_figure, directory=OUT)
    return savefig


def check_event_clocks(events):
    assert events["Recovered 0.5"].le(events["Recovered 1.5"]).all()
    assert events["Recovered 1.5"].le(events["Recovered 4"]).all()


def recovery_counts(events, execution_events, stops):
    rows = []
    for label, col in [
        ("Returned inside 4σ", "Recovered 4"),
        ("Returned to ±1.5σ", "Recovered 1.5"),
        ("Returned to ±0.5σ", "Recovered 0.5"),
        ("Never returned inside 4σ", "Never below 4"),
    ]:
        rows.append(
            {
                "Outcome": label,
                "Count": int(events[col].sum()),
                "Share of all stops": events[col].mean(),
                "Execution-clock count": int(execution_events[col].sum()),
            }
        )
    recovery_summary = pd.DataFrame(rows).set_index("Outcome")
    assert recovery_summary.iloc[0]["Count"] + recovery_summary.iloc[3]["Count"] == len(stops)
    return recovery_summary


def show_event_audit(events):
    display(
        events[
            [
                "Event",
                "Window",
                "Pair",
                "Stop signal",
                "Remaining sessions after signal",
                "Lag 4",
                "Lag 1.5",
                "Lag 0.5",
                "Peak abs z",
                "Final abs z",
                "Never below 4",
            ]
        ]
    )


def unexecuted_stops(daily, KEYS, stops):
    blacklisted_keys = set(
        map(tuple, daily.loc[daily.Blacklisted, KEYS].drop_duplicates().to_numpy())
    )
    stop_keys = set(map(tuple, stops[KEYS].to_numpy()))
    unexecuted = pd.DataFrame(sorted(blacklisted_keys - stop_keys), columns=KEYS)
    return unexecuted


def show_unexecuted(unexecuted, trades, KEYS):
    print(f"Blacklist activations without an executed stop exit: {len(unexecuted)}")
    if len(unexecuted):
        display(unexecuted.merge(trades, on=KEYS)[KEYS + ["Exit Date", "Exit Reason"]])


def plot_recovery(recovery_summary, stops, savefig):
    fig, ax = plt.subplots()
    ax.barh(
        recovery_summary.index,
        recovery_summary["Count"],
        color=["#2878a5", "#559b87", "#87bfa5", "#c55151"],
    )
    for i, row in enumerate(recovery_summary.itertuples()):
        ax.text(row.Count + 0.2, i, f"{row.Count} ({row._2:.1%})", va="center")
    ax.set(
        xlabel="Stopped pair-windows (overlapping recovery counts)",
        title=f"Within-window recovery after {len(stops)} executed stops",
    )
    ax.set_xlim(0, max(recovery_summary["Count"].max() * 1.3, 1))
    savefig(fig, "recovery_counts")


def recovery_lags(THRESHOLDS, events):
    lag_summary = pd.DataFrame(
        [
            {
                "Threshold": h,
                "Recovered": int(events[f"Recovered {h:g}"].sum()),
                "Median sessions among recovered": events[f"Lag {h:g}"].median(),
                "25th percentile": events[f"Lag {h:g}"].quantile(0.25),
                "75th percentile": events[f"Lag {h:g}"].quantile(0.75),
                "Directional crossings": int(events[f"Directional crossing {h:g}"].sum()),
            }
            for h in THRESHOLDS
        ]
    )
    return lag_summary


def fixed_horizons(events, THRESHOLDS):
    horizon_rows = []
    for horizon in [1, 5, 10, 20, 40, 60]:
        eligible = events["Remaining sessions after signal"].ge(horizon)
        for h in THRESHOLDS:
            horizon_rows.append(
                {
                    "Horizon": horizon,
                    "Threshold": h,
                    "Eligible stops": int(eligible.sum()),
                    "Recovered by horizon": int(
                        events.loc[eligible, f"Lag {h:g}"].le(horizon).sum()
                    ),
                    "Recovery rate": events.loc[eligible, f"Lag {h:g}"].le(horizon).mean(),
                }
            )
    horizons = pd.DataFrame(horizon_rows)
    return horizons


def plot_recovery_timing(THRESHOLDS, horizons, events, savefig):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for h in THRESHOLDS:
        s = horizons.loc[horizons.Threshold.eq(h)]
        axes[0].plot(s.Horizon, s["Recovery rate"] * 100, marker="o", label=f"{h:g}σ")
    for r in horizons.loc[horizons.Threshold.eq(4)].itertuples(index=False):
        axes[0].annotate(
            f"n={r[2]}",
            (r[0], 0),
            xytext=(0, 5),
            textcoords="offset points",
            ha="center",
            fontsize=8,
        )
    axes[0].set(
        xlabel="Sessions after stop signal",
        ylabel="Recovered (%)",
        ylim=(-5, 105),
        title="Recovery among events with sufficient follow-up",
    )
    axes[0].legend()
    axes[1].hist(
        events["Remaining sessions after signal"], bins=min(15, len(events)), edgecolor="white"
    )
    axes[1].set(
        xlabel="Sessions remaining",
        ylabel="Stopped pair-windows",
        title="How much recovery time was available?",
    )
    savefig(fig, "recovery_timing")


def followup_groups(events):
    events["Follow-up group"] = pd.cut(
        events["Remaining sessions after signal"],
        [0, 5, 20, 60, np.inf],
        labels=["1–5", "6–20", "21–60", "61+"],
    )
    followup_summary = events.groupby("Follow-up group", observed=True).agg(
        Stops=("Event", "size"),
        Recovery_4=("Recovered 4", "mean"),
        Recovery_1_5=("Recovered 1.5", "mean"),
        Recovery_0_5=("Recovered 0.5", "mean"),
    )
    return followup_summary


def divergence_summary(events):
    divergence = events.groupby("Never below 4").agg(
        Stops=("Event", "size"),
        Median_peak_abs_z=("Peak abs z", "median"),
        Maximum_peak_abs_z=("Peak abs z", "max"),
        Median_final_abs_z=("Final abs z", "median"),
        Further_divergence=("Further divergence >= 1 sigma", "sum"),
        Median_followup=("Remaining sessions after signal", "median"),
    )
    return divergence


def window_summary(events):
    window_stats = events.groupby("Window").agg(
        Stops=("Event", "size"),
        Recovered_4=("Recovered 4", "sum"),
        Recovered_1_5=("Recovered 1.5", "sum"),
        Recovered_0_5=("Recovered 0.5", "sum"),
        Never_below_4=("Never below 4", "sum"),
        Median_followup=("Remaining sessions after signal", "median"),
    )
    return window_stats


def align_paths(stops, paths, KEYS):
    path_records = []
    for event, t in stops.iterrows():
        p = paths[tuple(t[k] for k in KEYS)]
        post = p.loc[p.index >= t["Exit Signal Date"]]
        for lag, (date, row) in enumerate(post.iterrows()):
            path_records.append(
                {
                    "Event": event,
                    "Lag": lag,
                    "Date": date,
                    "z": row.z,
                    "Oriented z": np.sign(t["Exit Signal z"]) * row.z,
                }
            )
    aligned = pd.DataFrame(path_records)
    return aligned


def path_quantiles(aligned):
    q = aligned.groupby("Lag")["Oriented z"].quantile([0.1, 0.5, 0.9]).unstack()
    count = aligned.groupby("Lag").size()
    return q, count


def plot_paths(q, count, events, savefig):
    fig, axes = plt.subplots(3, 1, figsize=(12, 10))
    axes[0].fill_between(q.index, q[0.1], q[0.9], alpha=0.2, label="10–90% of available events")
    axes[0].plot(q.index, q[0.5], label="Median")
    axes[0].set(
        ylabel="Stop-side oriented z", title="Post-stop paths (changing sample at later lags)"
    )
    axes[0].legend()
    axes[1].plot(count.index, count.values)
    axes[1].set(xlabel="Sessions from stop signal", ylabel="Events observed")
    axes[2].scatter(
        events["Remaining sessions after signal"],
        events["Peak abs z"],
        c=np.where(events["Never below 4"], "#c55151", "#559b87"),
    )
    axes[2].set(
        xlabel="Sessions remaining after stop",
        ylabel="Peak |z| after signal",
        title="Further divergence: red = no return inside 4σ; green = returned",
    )
    savefig(fig, "divergence_and_aligned_paths")


def best_pair_profit(trades):
    pair_profits = (
        trades.assign(Pair=[" / ".join(sorted([a, b])) for a, b in zip(trades.A, trades.B)])
        .groupby("Pair")["Net P/L ($)"]
        .sum()
        .sort_values(ascending=False)
    )
    best_pair = pair_profits.index[0]
    return pair_profits, best_pair


def show_best_pair(best_pair, pair_profits, events):
    print(f"Largest realized pair contribution: {best_pair}, ${pair_profits.iloc[0]:,.2f}")
    best_pair_stops = events.loc[events.Pair.eq(best_pair)]
    display(best_pair_stops)
    return best_pair_stops


def choose_examples(events, best_pair_stops):
    example_ids = [int(events["Peak abs z"].idxmax())]
    recovered = events.dropna(subset=["Lag 0.5"])
    if len(recovered):
        example_ids.append(int(recovered["Lag 0.5"].idxmin()))
    example_ids.extend(best_pair_stops.Event.astype(int).tolist())
    example_ids = list(dict.fromkeys(example_ids))[:6]
    return example_ids


def plot_example_paths(example_ids, events, aligned, savefig):
    fig, axes = plt.subplots(
        len(example_ids), 1, figsize=(12, 3.5 * len(example_ids)), squeeze=False
    )
    for ax, event in zip(axes.flat, example_ids):
        e = events.loc[event]
        s = aligned.loc[aligned.Event.eq(event)]
        ax.plot(s.Date, s["Oriented z"])
        for h in [0, 0.5, 1.5, 4]:
            ax.axhline(h, color="gray" if h != 4 else "#c55151", ls="--", lw=0.8)
        ax.axvline(e["Stop execution"], color="black", ls=":", label="Stop execution")
        ax.set(
            title=f"Event {event}: {e.Pair}, window {e.Window}; {e['Remaining sessions after signal']} sessions left",
            ylabel="Oriented z",
        )
        ax.legend()
    savefig(fig, "example_paths")
