"""Formation volatility sizing and paired, fixed-share risk diagnostics."""

import numpy as np
import pandas as pd

from allocation_experiments import KEYS, formation_frames
from baseline import run_baseline
from experiment_metrics import circular_indices, moments, scores
from hedge_replay import replay_book
from joint_grid_search import performance_metrics
from studies.hedge_study import hedge_settings, load_hedge_accounts, load_hedge_prices

BASE = "Baseline 2"
BALANCED = "Volatility balanced"
HORIZONS = (10, 20, 40)
TRADE = KEYS + ["Entry Date", "Exit Date", "Direction"]


def formation_sizing(root, selected, windows):
    rows = []
    for pair, frame in formation_frames(root, selected, windows.reset_index()):
        if frame.isna().any().any() or (frame <= 0).any().any():
            raise ValueError("Incomplete formation prices")
        a, b = frame.pct_change(fill_method=None).iloc[1:].std()
        if not (np.isfinite([a, b]).all() and min(a, b) > 0):
            raise ValueError("Invalid formation volatility")
        rows.append({k: pair[k] for k in KEYS} | {"sigma_A": a, "sigma_B": b})
    book = selected.merge(pd.DataFrame(rows), on=KEYS, validate="1:1")
    book["VR"] = book.sigma_A / book.sigma_B
    book["hedge"] = book.VR.clip(.5, 2)
    return book


def run(root):
    initial, fee = hedge_settings(root)
    selected, daily, trades, saved, windows = load_hedge_accounts(run_baseline(root, variant=2))
    book = formation_sizing(root, selected, windows)
    rates, prices = load_hedge_prices(saved, book)
    ledgers, metrics, blocks = {}, {}, {}
    for name, column in [(BASE, "Beta"), (BALANCED, "hedge")]:
        path, ledger = replay_book(book, daily, trades, prices, rates, initial, fee,
                                   sizing=lambda pair: pair[column])
        pd.testing.assert_index_equal(path.index, saved.index)
        np.testing.assert_array_equal(path["Active Pairs"], saved["Active Pairs"])
        ledger = ledger.sort_values(TRADE, ignore_index=True)
        expected = trades.sort_values(TRADE, ignore_index=True)
        pd.testing.assert_frame_equal(ledger[TRADE], expected[TRADE])
        if name == BASE:
            for col in ["Equity", "Costs ($)", "Turnover", "Interest ($)", "Net Return"]:
                np.testing.assert_allclose(path[col], saved[col], atol=1e-8)
            np.testing.assert_allclose(ledger["Net P/L ($)"], expected["Net P/L ($)"], atol=1e-7)
        np.testing.assert_allclose(-ledger["Units B"] * ledger["Entry Price B"],
                                   ledger["Units A"] * ledger["Entry Price A"] * ledger["Sizing hedge"])
        blocks[name] = moments(path["Net Return"], rates, path.Window)
        metrics[name] = performance_metrics(path, ledger, initial)
        ledgers[name] = ledger.merge(book[KEYS + ["sigma_A", "sigma_B"]], on=KEYS, validate="m:1")
    return book, windows, prices, ledgers, pd.DataFrame(metrics), blocks


def persistence(book, windows, prices):
    sample = book[KEYS + ["VR"]].copy()
    sample["Quintile"] = pd.qcut(sample.VR, 5, labels=False) + 1
    estimates = []
    for h in HORIZONS:
        ratios = []
        for pair in sample.itertuples():
            w = windows.loc[pair.Window]
            dates = (prices.index >= w["Trading Start"]) & (prices.index < w["Trading End Exclusive"])
            frame = prices.loc[dates, [pair.A, pair.B]].iloc[:h+1]
            ratio = np.nan
            if len(frame) == h+1 and (frame > 0).all().all():
                a, b = frame.pct_change(fill_method=None).iloc[1:].std()
                if min(a, b) > 0:
                    ratio = a / b
            ratios.append(ratio)
        sample[h] = ratios
        valid = sample.dropna(subset=[h])
        x, y = np.log(valid.VR), np.log(valid[h])
        slope, intercept = np.polyfit(x, y, 1)
        estimates.append({"Days": h, "N": len(valid), "Spearman": x.corr(y, method="spearman"),
                          "Intercept": intercept, "Slope": slope, "R²": x.corr(y)**2})
    grouped = sample.groupby("Quintile")[["VR", *HORIZONS]]
    return pd.DataFrame(estimates).set_index("Days"), grouped.mean(), grouped.count()


def imbalance(weights, sigma):
    risk = np.abs(weights) * sigma
    return abs(risk[0] - risk[1]) / risk.sum() if risk.sum() else np.nan


def trade_risk(px, units, formation):
    """Daily contributions relative to prior gross market value. MAE uses entry gross."""
    dollars = px * units
    gross = np.abs(dollars).sum(axis=1)
    entry = dollars[0] / gross[0]
    pnl = np.diff(dollars, axis=0)
    legs = pnl / gross[:-1, None]
    combined = legs.sum(axis=1)
    energy = (legs**2).sum(axis=0)
    realized = vol = np.nan
    if len(pnl) >= 2:
        realized = imbalance(entry, (np.diff(px, axis=0) / px[:-1]).std(axis=0, ddof=1))
        vol = combined.std(ddof=1) * np.sqrt(252)
    stats = {"Formation imbalance": imbalance(entry, formation), "Realized imbalance": realized,
             "Dominance": energy.max() / energy.sum() if energy.sum() else np.nan,
             "Annualized pair vol": vol,
             "MAE": max(0., -pnl.sum(axis=1).cumsum().min() / gross[0])}
    return stats, legs


def diagnostics(ledgers, prices):
    rows, days = [], []
    for model, ledger in ledgers.items():
        for i, t in ledger.iterrows():
            frame = prices.loc[t["Entry Date"]:t["Exit Date"], [t.A, t.B]]
            units = np.array([t["Units A"], t["Units B"]])
            assert len(frame) == t["Holding Sessions"] + 1
            stats, legs = trade_risk(frame.to_numpy(), units, np.array([t.sigma_A, t.sigma_B]))
            gross = (frame * units).abs().sum(axis=1).to_numpy()[:-1]
            np.testing.assert_allclose(legs.sum(axis=1) @ gross - t["Costs ($)"],
                                       t["Net P/L ($)"], atol=1e-7)
            rows.append({"Model": model, "Trade": i, "Window": t.Window, **stats})
            days.append(pd.DataFrame({"Model": model, "Trade": i, "Date": frame.index[1:],
                                      "A": legs[:, 0], "B": legs[:, 1]}))
    daily = pd.concat(days, ignore_index=True)
    daily["Return"] = daily.A + daily.B
    cutoff = daily.loc[daily.Model == BASE, "Return"].quantile(.05)
    daily["Large loss"] = daily.Return <= cutoff
    daily["One stock"] = daily["Large loss"] & (
        -daily[["A", "B"]].min(axis=1) >= .8 * (daily.A.abs() + daily.B.abs()))
    return pd.DataFrame(rows), daily, cutoff


def summary(trades, daily):
    result = {}
    for model, group in trades.groupby("Model", sort=False):
        d = daily[daily.Model == model]
        dom = group.Dominance.dropna()
        result[model] = {
            "Trades": len(group), "Trades with realized imbalance": group["Realized imbalance"].count(),
            "Mean formation imbalance": group["Formation imbalance"].mean(),
            "Mean realized imbalance": group["Realized imbalance"].mean(),
            "Trades with dominance": len(dom), "Mean dominance": dom.mean(),
            "Share above 80%": (dom > .8).mean(), "Share above 90%": (dom > .9).mean(),
            "Mean annualized pair vol": group["Annualized pair vol"].mean(),
            "Mean MAE": group.MAE.mean(), "95th percentile MAE": group.MAE.quantile(.95),
            "Pair-days": len(d), "Daily 5th percentile": d.Return.quantile(.05),
            "Daily 1st percentile": d.Return.quantile(.01),
            "Mean worst 5%": d.loc[d.Return <= d.Return.quantile(.05), "Return"].mean(),
            "Large losses": d["Large loss"].sum(), "One-stock large losses": d["One stock"].sum(),
            "One-stock losses / pair-days": d["One stock"].mean(),
        }
    return pd.DataFrame(result)


def by_imbalance(trades):
    baseline = trades[trades.Model == BASE].set_index("Trade")
    bands = pd.qcut(baseline["Formation imbalance"], 5, labels=False) + 1
    return trades.groupby([trades.Trade.map(bands).rename("Quintile"), "Model"])[
        ["Formation imbalance", "Realized imbalance", "Dominance", "Annualized pair vol", "MAE"]
    ].mean()


def window_comparison(blocks, windows):
    """Positive values favor volatility sizing. Report differences in percentage points."""
    base, balanced = (blocks[name] for name in (BASE, BALANCED))
    for frame in (base, balanced):
        pd.testing.assert_index_equal(frame.index, windows.index)
    np.testing.assert_array_equal(base.days, balanced.days)
    result = windows[["Trading Start", "Shortened"]].copy()
    result["Vol reduction"] = 100 * (scores(base)[:, 1] - scores(balanced)[:, 1])
    result["Net return gain"] = 100 * (np.expm1(balanced.log) - np.expm1(base.log))
    return result


def window_rates(changes):
    rows = []
    for sample, frame in [("All", changes), ("Complete", changes.loc[~changes.Shortened])]:
        for measure in ["Vol reduction", "Net return gain"]:
            delta = frame[measure]
            wins = (delta > 1e-10).sum()
            losses = (delta < -1e-10).sum()
            rows.append({"Sample": sample, "Measure": measure, "Windows": len(delta),
                         "Improved": wins, "Tied": len(delta) - wins - losses,
                         "Worse": losses, "Improved (%)": 100 * wins / len(delta)})
    return pd.DataFrame(rows).set_index(["Sample", "Measure"])


def portfolio_scores(totals):
    sharpe, vol = scores(totals).T
    growth = np.expm1(252 * totals[:, 1] / totals[:, 0])
    return np.column_stack([100 * vol, 100 * growth, sharpe])


def bootstrap(blocks, changes, draws=10000):
    """Paired circular bootstrap of entire complete trading windows."""
    full = changes.loc[~changes.Shortened]
    b, v = (blocks[name].loc[full.index].to_numpy() for name in (BASE, BALANCED))
    wins = full[["Vol reduction", "Net return gain"]].to_numpy() > 1e-10

    def estimates(ids):
        base, variant = (portfolio_scores(x[ids].sum(axis=1)) for x in (b, v))
        gains = (variant - base) * [-1, 1, 1]
        return np.column_stack([gains, 100 * wins[ids].mean(axis=1)])

    measures = ["Annualized vol reduction (pp)", "Annualized net return gain (pp)",
                "Sharpe gain", "Lower volatility windows (%)", "Higher return windows (%)"]
    observed = estimates(np.arange(len(full))[None, :])[0]
    rows = []
    for size in (2, 1, 4):
        simulated = estimates(circular_indices(len(full), size, 6100 + size, draws))
        low, high = np.quantile(simulated, [.025, .975], axis=0)
        for i, name in enumerate(measures):
            rows.append({"Block": size, "Measure": name, "Observed": observed[i],
                         "2.5%": low[i], "97.5%": high[i]})
    return pd.DataFrame(rows).set_index(["Block", "Measure"])
