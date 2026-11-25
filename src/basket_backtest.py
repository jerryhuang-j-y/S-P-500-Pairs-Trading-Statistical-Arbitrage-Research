"""Vector execution preserving notebook 3 next-close, fixed-share account rules."""
import json
import numpy as np
import pandas as pd
from joint_grid_search import decide_order, TRADE_COLUMNS, ENTRY_Z, EXIT_Z, STOP_Z, TRANSACTION_COST_BPS

BASKET_TRADE_COLUMNS = ["Basket", "Tickers", "Weights", *TRADE_COLUMNS[2:]]


def backtest_basket(model, trading, formation_last, initial_capital,
                  cost_bps=None, *, entry_z=None, exit_z=None, stop_z=None):
    """Trade a frozen log-price vector using notebook 3 execution and accounting."""
    if cost_bps is None:
        cost_bps = TRANSACTION_COST_BPS
    entry_z = ENTRY_Z if entry_z is None else entry_z
    exit_z = EXIT_Z if exit_z is None else exit_z
    stop_z = STOP_Z if stop_z is None else stop_z
    if not np.isfinite([entry_z, exit_z, stop_z]).all() or not 0 <= exit_z < entry_z < stop_z:
        raise ValueError("Require finite thresholds with 0 <= exit_z < entry_z < stop_z")
    tickers = list(model["Tickers"])
    weights = np.asarray(model["Weights"], dtype=float)
    mean, std = float(model["Spread Mean"]), float(model["Spread Std"])
    if (len(tickers) < 2 or len(set(tickers)) != len(tickers)
            or weights.shape != (len(tickers),) or not np.isfinite(weights).all()
            or not np.isclose(np.abs(weights).sum(), 1) or not (weights.min() < 0 < weights.max())):
        raise ValueError("Require unique tickers and a finite gross-normalized long/short vector")
    if (not np.isfinite([initial_capital, cost_bps, mean, std]).all()
            or initial_capital <= 0 or cost_bps < 0 or std <= 1e-12):
        raise ValueError("Invalid capital, cost, or spread scale")
    data = trading[tickers]
    last = formation_last[tickers].to_numpy(dtype=float)
    if data.empty or not (np.isfinite(data) & data.gt(0)).all().all() or not (np.isfinite(last) & (last > 0)).all():
        raise ValueError(f"{tickers}: incomplete or invalid prices")
    z = (np.log(data).to_numpy() @ weights - mean) / std
    z = pd.Series(z, index=data.index)
    previous_z = float((np.log(last) @ weights - mean) / std)
    previous_date = formation_last.name
    pending, blacklisted = decide_order(0, previous_z, False, entry_z, exit_z, stop_z)
    cash = equity = initial_capital
    units = np.zeros(len(tickers))
    direction, active_trade = 0, None
    rows, trades = [], []
    rate = cost_bps / 10_000

    for i, (date, prices) in enumerate(data.iterrows()):
        px = prices.to_numpy(dtype=float)
        prior_equity = equity
        before_trade = cash + units @ px
        if before_trade <= 0:
            raise ValueError(f"{tickers}: capital exhausted on {date}")
        cost, traded_value, reason = 0.0, 0.0, ""
        action = pending
        final_close = i == len(data) - 1
        if final_close:
            action = (0, "End of window") if direction else None
        if action is not None:
            target, reason = action
            if target == 0 and direction:
                traded_value = float(np.abs(units * px).sum())
                cost = rate * traded_value
                cash += float(units @ px) - cost
                units = np.zeros(len(tickers))
                active_trade.update({
                    "Exit Signal Date": pd.NaT if final_close else previous_date,
                    "Exit Date": date,
                    "Exit Signal z": np.nan if final_close else previous_z,
                    "Exit z": z.loc[date], "Exit Reason": reason,
                    "Net P/L ($)": cash - active_trade["Entry Equity ($)"],
                    "Costs ($)": active_trade["Entry Cost ($)"] + cost,
                })
                active_trade["Net Return"] = (active_trade["Net P/L ($)"]
                                               / active_trade["Entry Equity ($)"])
                trades.append(active_trade)
                active_trade, direction = None, 0
            elif target and direction == 0:
                units = before_trade / (1 + rate) * target * weights / px
                traded_value = float(np.abs(units * px).sum())
                cost = rate * traded_value
                cash -= float(units @ px) + cost
                direction = target
                active_trade = {
                    "Basket": model["Basket"], "Tickers": json.dumps(tickers),
                    "Weights": json.dumps(weights.tolist()), "Entry Signal Date": previous_date,
                    "Entry Date": date, "Direction": direction,
                    "Entry Signal z": previous_z, "Entry z": z.loc[date],
                    "Entry Equity ($)": before_trade, "Entry Cost ($)": cost,
                }
        equity = float(cash + units @ px)
        if equity <= 0:
            raise ValueError(f"{tickers}: capital exhausted after costs on {date}")
        pending = None
        if not final_close:
            pending, blacklisted = decide_order(direction, float(z.loc[date]), blacklisted,
                                               entry_z, exit_z, stop_z)
        rows.append({
            "Date": date, "z": z.loc[date], "Position": direction,
            "Blacklisted": blacklisted, "Equity": equity,
            "Net Return": equity / prior_equity - 1,
            "Before Trade Equity": before_trade,
            "Costs ($)": cost, "Traded Value ($)": traded_value,
            "Turnover": traded_value / before_trade, "Action": reason,
            **{f"Units {ticker}": units[j] for j, ticker in enumerate(tickers)},
        })
        previous_date, previous_z = date, float(z.loc[date])
    daily = pd.DataFrame(rows).set_index("Date")
    daily["Gross Equity"] = daily["Equity"] + daily["Costs ($)"].cumsum()
    return daily, pd.DataFrame(trades, columns=BASKET_TRADE_COLUMNS)

