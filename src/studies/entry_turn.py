"""Signal-close convergence and next-close entry timing on Baseline 2 selections."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from experiment_metrics import report
from experiment_replay import bars, load_replay, replay

HORIZONS = (1, 2, 5, 10, 20, 30)
RULES = ("Baseline 2", "Wait for turn")


def features(spread, mean, std, entry, vix):
    z = (spread - mean) / std
    magnitude = z.abs()
    move = magnitude.shift() - magnitude
    side = np.sign(z)
    same = side.eq(side.shift())
    # Count sessions from the start of this same-side threshold excursion.
    reset = ~same | magnitude.lt(entry) | magnitude.shift().lt(entry)
    age = z.groupby(reset.cumsum()).cumcount()
    return pd.DataFrame(dict(z=z, magnitude=magnitude, move=move,
                             inward=same & move.gt(0), outward=same & move.lt(0),
                             formation=std, recent=spread.rolling(21).std(),
                             vix=vix.reindex(z.index), age=age))


def turn_rule(params):
    """Flag while flat, then consume the flag at the first same-side retreat."""
    previous = None

    def order(i, z):
        nonlocal previous
        if previous is not None:
            signed = np.sign(previous) * z
            if signed <= params["exit_z"] or signed >= params["stop_z"]:
                previous = None
            elif signed < abs(previous):
                previous = None
                return (-1 if z > 0 else 1, "Entry")
        if params["entry_z"] <= abs(z) < params["stop_z"]:
            previous = z
        return None

    return order


def outcomes(z, i, params):
    """Follow the frozen spread through the last close, including after exits."""
    future = np.sign(z[i]) * z[i + 1:]
    c = abs(z[i]) - future
    hits = np.flatnonzero((future <= params["exit_z"]) | (future >= params["stop_z"]))
    end = hits[0] + 1 if len(hits) else len(c)
    result = dict(stop=bool(len(hits) and future[end - 1] >= params["stop_z"]),
                  unresolved=not len(hits), mae=max(0., -c[:end].min()), end=i + end)
    result["touch_day"] = end if len(hits) else np.nan
    result["boundary"] = params["stop_z"] if result["stop"] else params["exit_z"]
    result.update({f"c{h}": value for h, value in enumerate(c[:30], 1)})
    return result


def signals(frame, params, fills):
    """Index zero is the last formation close. Fill index i uses signal row i."""
    z = frame.z.to_numpy()
    eligible = frame.magnitude.ge(params["entry_z"]) & frame.magnitude.lt(params["stop_z"])
    eligible.iloc[-2:] = False  # final fill is reserved for liquidation
    entries = [{i for i, reason in events if reason == "Entry"} for events in fills]
    # Before the first retreat the spread stays in the flag band or hits a boundary.
    turn = (eligible.shift(fill_value=False) & frame.inward &
            frame.magnitude.gt(params["exit_z"])).to_numpy(copy=True)
    turn[-2:] = False
    rows = []
    for i in np.flatnonzero(eligible | turn):
        result = outcomes(z, i, params)
        end = result.pop("end")
        baseline, waited = (i in indices for indices in entries)
        row = dict(frame.iloc[i], date=frame.index[i], in_band=eligible.iloc[i],
                   baseline=baseline, waited=waited,
                   **result)
        row["crossing"] = eligible.iloc[i] and (i == 0 or frame.age.iloc[i] == 0)
        if baseline or row["crossing"]:
            turns = np.flatnonzero(turn[i + 1:end])
            row["confirmed"] = bool(len(turns))
            if len(turns):
                j = i + 1 + turns[0]
                row.update(below_entry=abs(z[j]) < params["entry_z"],
                           confirmation_date=frame.index[j], delay=j - i,
                           sacrifice=abs(z[i]) - abs(z[j]),
                           fill_loss=np.sign(z[i]) * (z[i + 1] - z[j + 1]))
        rows.append(row)
    return rows


def run(root):
    _, params, fee, daily, pairs, windows, rf = load_replay(root)
    market = pd.read_csv(root / "outputs/market_data/VIX_History.csv")
    vix = pd.Series(market.CLOSE.values, index=pd.to_datetime(market.DATE, format="%m/%d/%Y"))
    rows, blocks, counts = [], [], []
    for window, block in daily.groupby("Window"):
        dates = block.index
        rates = rf.loc[dates].to_numpy()
        accounts = {rule: [] for rule in RULES}
        for _, pair in pairs.loc[pairs.Window == window].iterrows():
            names = (pair.A, pair.B)
            history = pd.DataFrame({
                t: bars(root, t, "Filter_historical")["Adj Close"] for t in names
            })
            start = windows.at[window, "Formation Start"]
            history = history.loc[(history.index >= start) & (history.index < dates[0])]
            assert len(history) == pair.Observations
            close = pd.DataFrame({t: bars(root, t, "historical").loc[dates, "Adj Close"]
                                  for t in names})
            logs = np.log(pd.concat([history, close]))
            spread = logs[pair.A] - pair.Beta * logs[pair.B]
            frame = features(spread, pair["Spread Mean"], pair["Spread Std"],
                             params["entry_z"], vix).iloc[len(history) - 1:]
            path = dict(close=close.to_numpy(), beta=pair.Beta, z=frame.z.to_numpy()[:-1])
            fills = []
            for rule, entry_rule in zip(RULES, (None, turn_rule(params))):
                nav, events = replay(path, rates, params, fee=fee, entry_rule=entry_rule)
                accounts[rule].append(nav)
                fills.append(events)
                counts.append((rule, len(events) // 2, sum(r == "Stop loss" for _, r in events)))
            for row in signals(frame, params, fills):
                rows.append(dict(row, window=window, a=pair.A, b=pair.B))
        block_returns = {}
        for rule, paths in accounts.items():
            nav = np.mean(paths, axis=0) if paths else np.cumprod(1 + rates)
            block_returns[rule] = nav / np.r_[1., nav[:-1]] - 1
        blocks.append(pd.DataFrame(block_returns, index=dates))
    returns = pd.concat(blocks)
    np.testing.assert_allclose(returns[RULES[0]], daily["Net Return"], atol=1e-12, rtol=0)
    summary = report(returns, rf).join(
        pd.DataFrame(counts, columns=["Rule", "Trades", "Stop exits"]).groupby("Rule").sum())
    data = pd.DataFrame(rows)
    assert data[["baseline", "waited"]].sum().tolist() == summary.Trades.tolist()
    assert data.loc[data.waited, "inward"].all()
    return data, summary


def waiting(data, field="baseline"):
    base = data.loc[data[field]]
    confirmed = base.confirmed.eq(True)
    avoided = base.stop & ~confirmed
    return pd.Series({
        "Opportunities": len(base), "Confirmed": confirmed.sum(),
        "Confirmed below entry threshold": base.below_entry.eq(True).sum(),
        "Confirmation rate": confirmed.mean(), "Mean delay (sessions)": base.delay.mean(),
        "Mean signal |z| sacrificed": base.sacrifice.mean(),
        "Mean signed fill gap sacrificed": base.fill_loss.mean(),
        "Stop touches": base.stop.sum(), "Avoided stops": avoided.sum(),
        "Avoided / stops": avoided.sum() / base.stop.sum() if base.stop.any() else np.nan,
        "Avoided / opportunities": avoided.mean(),
    })


def matched(data):
    """Standardize both groups to pooled absolute-z frequencies on common support."""
    complete = data.loc[data.in_band].dropna(subset=["c30"]).copy()
    complete["bin"] = np.floor(complete.magnitude * 20).astype(int)
    by_bin = complete.groupby("bin")
    common = by_bin.inward.transform("any") & by_bin.outward.transform("any")
    pooled = complete.loc[common].copy()
    target = pooled.bin.value_counts(normalize=True)
    groups = {}
    for name, mask in (("Inward", pooled.inward), ("Outward", pooled.outward),
                       ("All", slice(None))):
        group = pooled.loc[mask].copy()
        group["weight"] = group.bin.map(target) / group.groupby("bin").bin.transform("size")
        groups[name] = group
    return groups


def opportunities(data):
    """Anchor each baseline opportunity to its signal and, if available, its first turn."""
    base = data.loc[data.baseline]
    keys = ["window", "a", "b"]
    turns = base.loc[base.confirmation_date.notna(), keys + ["confirmation_date"]]
    confirmed = turns.rename(columns={"confirmation_date": "date"}).merge(
        data, on=keys + ["date"], how="left", validate="many_to_one"
    )
    assert confirmed.inward.eq(True).all()
    return {"Baseline 2": base, "Wait for turn": confirmed,
            "Never confirmed": base.loc[base.confirmation_date.isna()]}


def trajectory(group):
    """Absorb the first directional touch, retaining only in-window z observations."""
    forward = group.reindex(columns=[f"c{h}" for h in range(1, 31)])
    paths = forward.rsub(group.magnitude, axis=0).abs()
    paths.insert(0, "signal", group.magnitude)
    paths.columns = range(31)
    touched = group.touch_day.to_numpy()[:, None] <= np.arange(31)
    converged = touched & ~group.stop.to_numpy()[:, None]
    paths = paths.mask(touched & paths.notna(), group.boundary, axis=0)
    return pd.DataFrame({"Mean": paths.mean(), "Q1": paths.quantile(.25),
                         "Median": paths.median(), "Q3": paths.quantile(.75),
                         "N": paths.count(), "Converged": converged.sum(axis=0),
                         "Probability": converged.mean(axis=0)})


def plot(groups):
    fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharey="row", sharex=True,
                             height_ratios=[1.5, 1], layout="constrained")
    for column, (name, group), color in zip(axes.T, groups.items(), ["#355883", "#087d73", "#b95729"]):
        ax, prob = column
        curve = trajectory(group)
        ax.axhline(1.5, color="0.4", ls=":", lw=1.2)
        ax.fill_between(curve.index, curve.Q1, curve.Q3, color=color, alpha=.19, label="Q1–Q3")
        ax.plot(curve.Mean, color=color, lw=2, label="Mean")
        ax.plot(curve.Median, color=color, ls="--", label="Median")
        ax.set(title=f"{name} · {len(group):,} signals", ylim=(.35, 4.15),
               yticks=[.5, 1, 1.5, 2, 2.5, 3, 3.5, 4])
        prob.step(curve.index, curve.Probability, where="post", color=color, lw=2)
        prob.set(xlabel="Sessions after signal", xlim=(0, 30), ylim=(0, 1),
                 title=f"By day 30  ·  {curve.Converged.iloc[-1]}/{len(group)}"
                       f"  ({curve.Probability.iloc[-1]:.1%})")
        prob.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1))
        for panel in column:
            panel.grid(axis="y", alpha=.16)
            panel.spines[["top", "right"]].set_visible(False)
    axes[0, 0].set_ylabel("Absolute z-score |z|")
    axes[1, 0].set_ylabel("Cumulative convergence")
    axes[0, 0].legend(frameon=False, loc="upper left", ncol=3, fontsize=9)
    plt.show()


def risk(groups):
    rows = {}
    for name, g in groups.items():
        def avg(x):
            valid = x.notna()
            return np.average(x[valid], weights=g.weight[valid]) if valid.any() else np.nan

        row = {"N": len(g), "Mean |z|": avg(g.magnitude)}
        for h in (1, 3, 5):
            c = g[f"c{h}"]
            row[f"N{h}"] = c.count()
            row[f"P(diverge {h}d)"] = avg(c.lt(0).where(c.notna()))
        row.update({"Mean MAE": avg(g.mae), "P(stop first)": avg(g.stop),
                    "P(unresolved)": avg(g.unresolved)})
        rows[name] = row
    return pd.DataFrame(rows).T


def entry_risk(data):
    return risk({rule: data.loc[data[field]].assign(weight=1.)
                 for rule, field in zip(RULES, ("baseline", "waited"))})


def regressions(data):
    data = data.loc[data.in_band]
    rows = []
    for h in HORIZONS:
        sample = data.dropna(subset=[f"c{h}", "formation", "recent", "vix", "age"]).copy()
        sample["turn"] = sample.inward.astype(int)
        model = smf.ols(f"c{h} ~ turn + magnitude + I(magnitude ** 2) + formation + recent + vix + age",
                        data=sample).fit(cov_type="cluster", cov_kwds={"groups": sample.window},
                                         use_t=True)
        lo, hi = model.conf_int().loc["turn"]
        rows.append(dict(h=h, signals=len(sample), windows=sample.window.nunique(),
                         beta=model.params.turn, SE=model.bse.turn, lower=lo, upper=hi,
                         p=model.pvalues.turn, R2=model.rsquared))
    return pd.DataFrame(rows).set_index("h")
