"""Matched full-period experiments on the rolling Baseline 2 selections."""

from functools import lru_cache

import numpy as np
import pandas as pd

from baseline import load_baseline, run_baseline
from experiment_metrics import report
from joint_grid_search import backtest_pair, decide_order
from kalman_backtest import continuous_signals, estimate_noise
from next_open_backtest import adjusted_open
from risk_free import treasury_daily_returns


def replay(
    path,
    rates,
    params,
    *,
    fee,
    signal="z",
    hedge="fixed",
    entry_open=False,
    exit_open=False,
    sweep=1.0,
    borrow=0.0,
    gate=None,
    entry_rule=None,
):
    """Replay one unit of capital. Every signal and gate is aligned to its fill date."""
    close = path["close"]
    scores = path[signal]
    beta = path["adaptive"] if hedge == "adaptive" else np.full(len(close), path["beta"])
    if not np.isfinite(scores).all() or len(scores) != len(close):
        raise ValueError("Missing or misaligned signal")
    units = np.zeros(2)
    cash, direction, blocked = 1.0, 0, False
    nav = np.empty(len(close))
    events = []
    for i, (px, z) in enumerate(zip(close, scores)):
        if direction:
            cash -= borrow / 252 * (-np.minimum(units * close[i - 1], 0).sum())
        else:
            cash *= 1 + sweep * rates[i]
        order, blocked = decide_order(
            direction, z, blocked, params["entry_z"], params["exit_z"], params["stop_z"]
        )
        if entry_rule is not None and not direction and not blocked:
            order = entry_rule(i, z)
        if order and order[0] and gate is not None and not gate[i]:
            order = None
        last = i == len(close) - 1
        if last:
            order = (0, "End of window") if direction else None
        if order is not None:
            target, reason = order
            at_open = not last and (entry_open if target else exit_open)
            fill = path["opening"][i] if at_open else px
            balance = cash + units @ fill
            weights = target * np.array([1.0, -beta[i]]) / (1 + abs(beta[i]))
            new_units = balance * weights / ((1 + fee) * fill)
            change = (new_units - units) * fill
            cash -= change.sum() + fee * np.abs(change).sum()
            units, direction = new_units, target
            events.append((i, reason))
        nav[i] = cash + units @ px
    assert np.isfinite(nav).all() and nav.min() > 0 and direction == 0
    return nav, events


@lru_cache(maxsize=512)
def bars(root, ticker, source):
    frame = pd.read_csv(
        root / "data" / source / f"{ticker}.csv", parse_dates=["Date"], index_col="Date"
    )
    if not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError(f"Invalid calendar for {ticker}")
    return frame


def stock_volatility(prices):
    """Annualized sample volatility through each close."""
    return np.log(prices.where(prices > 0)).diff().rolling(21).std() * np.sqrt(252)


def weighted_stock_volatility(prices, beta):
    """Gross-dollar weighted 21-session volatility for legs A and B, in order."""
    vol = stock_volatility(prices)
    return (vol.iloc[:, 0] + abs(beta) * vol.iloc[:, 1]) / (1 + abs(beta))


def pair_path(history, close, pair, model=None):
    """The last formation close supplies the first signal of each trading window."""
    prices = pd.concat([history, close])
    log_prices = np.log(prices)
    spread = log_prices[pair.A] - pair.Beta * log_prices[pair.B]
    returns = log_prices.diff()
    stock_vol = weighted_stock_volatility(prices[[pair.A, pair.B]], pair.Beta)
    corr = returns[pair.A].rolling(21).corr(returns[pair.B])
    past = spread.shift().rolling(63)

    def lag(series):
        return series.shift().loc[close.index].to_numpy()

    result = dict(
        close=close.to_numpy(),
        beta=pair.Beta,
        z=lag((spread - pair["Spread Mean"]) / pair["Spread Std"]),
        quarter=lag((spread - past.mean()) / past.std()),
        correlation=lag(corr),
        volatility=lag(stock_vol),
    )
    if model is not None:
        state = continuous_signals(history, close, *model)
        innovation = state.Innovation / np.sqrt(state["Innovation variance"])
        innovation.iloc[0] = result["z"][0]
        result.update(kalman=lag(state.z), standardized=lag(innovation), adaptive=lag(state.Beta))
    return result


def load_replay(root):
    """Load the common schedule, saved control, thresholds and daily bill rates."""
    cfg = load_baseline(root)
    params, settings = cfg["parameters"], cfg["backtest"]
    fee = settings["cost_bps_per_leg"] / 10000
    assert settings["idle_interest"] and fee == 0.0003
    folder = run_baseline(root)
    daily = pd.read_csv(folder / "portfolio_daily.csv", index_col="Date", parse_dates=["Date"])
    pairs = pd.read_csv(folder / "selected_pairs.csv")
    windows = pd.read_csv(folder / "window_summary.csv", parse_dates=["Formation Start"]).set_index(
        "Window"
    )
    rf = treasury_daily_returns(daily.index)
    return root, params, fee, daily, pairs, windows, rf


def run_variants(inputs, variants):
    """Verify all control sessions while replaying the requested changes."""
    root, params, fee, daily, pairs, windows, rf = inputs
    cases = {"Baseline 2": {}, **variants}
    use_kalman = any(
        "hedge" in opts or opts.get("signal") in ("kalman", "standardized")
        for opts in cases.values()
    )
    use_open = any(opts.get("entry_open") or opts.get("exit_open") for opts in cases.values())
    parts, counts = [], []
    for window, frame in daily.groupby("Window"):
        idx = frame.index
        rates = rf.loc[idx].to_numpy()
        selected = pairs.loc[pairs.Window == window]
        histories = {}
        for key, pair in selected.iterrows():
            prices = pd.DataFrame(
                {t: bars(root, t, "Filter_historical")["Adj Close"] for t in (pair.A, pair.B)}
            )
            hist = prices.loc[
                (prices.index >= windows.at[window, "Formation Start"]) & (prices.index < idx[0])
            ]
            assert len(hist) == pair.Observations and hist.gt(0).all().all()
            histories[key] = hist
        model = None
        if use_kalman and histories:
            model = estimate_noise([np.log(h) for h in histories.values()])[:2]
        accounts = {label: [] for label in cases}
        for key, pair in selected.iterrows():
            hist = histories[key]
            raw = {t: bars(root, t, "historical").loc[idx] for t in (pair.A, pair.B)}
            close = pd.DataFrame({t: data["Adj Close"] for t, data in raw.items()})
            path = pair_path(hist, close, pair, model)
            if use_open:
                path["opening"] = pd.DataFrame(
                    {t: adjusted_open(data) for t, data in raw.items()}
                ).to_numpy()
            for label, options in cases.items():
                opts = options.copy()
                if "reentry" in opts:
                    book, trades = backtest_pair(
                        pair,
                        close,
                        hist.iloc[-1],
                        1.0,
                        fee * 10000,
                        entry_z=params["entry_z"],
                        exit_z=params["exit_z"],
                        stop_z=params["stop_z"],
                        reentry_method=opts["reentry"],
                        cash_returns=rates,
                    )
                    nav, count = book.Equity.to_numpy(), len(trades)
                else:
                    if "screen" in opts:
                        field, threshold = opts.pop("screen")
                        opts["gate"] = path[field] > threshold
                    nav, fills = replay(path, rates, params, fee=fee, **opts)
                    count = len(fills) // 2
                accounts[label].append(nav)
                counts.append((window, pair.A, pair.B, label, count))
        part = {}
        for label, values in accounts.items():
            cash = np.cumprod(1 + cases[label].get("sweep", 1.0) * rates)
            equity = np.mean(values, axis=0) if values else cash
            part[label] = equity / np.r_[1.0, equity[:-1]] - 1
        parts.append(pd.DataFrame(part, index=idx))
    curves = pd.concat(parts)
    np.testing.assert_allclose(curves["Baseline 2"], daily["Net Return"], atol=1e-12, rtol=0)
    audit = pd.DataFrame(counts, columns=["Window", "A", "B", "Rule", "Trades"])
    return curves, audit, daily.Window, rf


def summarize_variants(curves, audit, rf):
    table = report(curves, rf)
    table["Trades"] = audit.groupby("Rule").Trades.sum()
    return table


def compare(root, variants):
    curves, audit, windows, rf = run_variants(load_replay(root), variants)
    return summarize_variants(curves, audit, rf), curves, audit, windows
