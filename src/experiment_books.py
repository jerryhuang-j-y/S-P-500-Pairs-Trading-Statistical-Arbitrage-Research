"""Special universes and cash attribution using saved rolling results."""

import numpy as np
import pandas as pd
import pandas_market_calendars as mcal

from baseline import load_baseline
from experiment_replay import replay


def share_classes(root, reference, rf):
    """Return eligible issuers and a callable for leave-one-issuer-out checks."""
    params = load_baseline(root)["parameters"]
    sessions = (
        mcal.get_calendar("NYSE")
        .valid_days(reference.index.min() - pd.Timedelta(days=120), reference.index.max())
        .tz_localize(None)
    )
    mapping = pd.read_csv(root / "data/gics/ticker_gics.csv")
    classes = mapping.Company.str.extract(r"^(.*) \(Class [A-Z]\)$", expand=False)
    issuers = {name: sorted(g.Ticker) for name, g in mapping.groupby(classes) if len(g) == 2}
    class_names = sorted({t for tickers in issuers.values() for t in tickers})

    def load_class_prices(directory):
        return pd.concat(
            {
                t: pd.read_csv(
                    root / "data" / directory / f"{t}.csv", index_col="Date", parse_dates=["Date"]
                )["Adj Close"]
                for t in class_names
            },
            axis=1,
        ).reindex(sessions)

    members = load_class_prices("Filter_historical")
    raw = load_class_prices("historical")

    def class_portfolio(sweep, borrow=0, omit=None):
        parts, eligibility = [], []
        for window, frame in reference.groupby("Window"):
            idx = frame.index
            past = members.loc[members.index < idx[0]].tail(65)
            accounts = []
            for issuer, tickers in issuers.items():
                if issuer == omit or not past[tickers].gt(0).all().all():
                    continue
                future = raw.loc[idx, tickers]
                assert future.gt(0).all().all()
                px = pd.concat([past[tickers], future])
                spread = np.log(px.iloc[:, 0] / px.iloc[:, 1])
                roll = spread.shift().rolling(63)
                signals = ((spread - roll.mean()) / roll.std()).shift().loc[idx]
                assert np.isfinite(signals).all()
                path = dict(close=future.to_numpy(), z=signals.to_numpy(), beta=1.0)
                nav, _ = replay(
                    path, rf.loc[idx].to_numpy(), params, fee=0.0003, sweep=sweep, borrow=borrow
                )
                accounts.append(nav)
                eligibility.append((window, issuer))
            nav = (
                np.mean(accounts, axis=0)
                if accounts
                else (1 + sweep * rf.loc[idx]).cumprod().to_numpy()
            )
            parts.append(pd.Series(nav / np.r_[1.0, nav[:-1]] - 1, index=idx))
        return pd.concat(parts), pd.DataFrame(eligibility, columns=["Window", "Issuer"])

    return issuers, class_portfolio


def swept_winner(fraction, daily, audit, rf):
    parts, idle_parts = [], []
    for window, frame in daily.groupby("Window"):
        idx = frame.index
        rows = audit.loc[audit.Window.eq(window)]
        if rows.empty:
            parts.append(fraction * rf.loc[idx])
            idle_parts.append(pd.Series(1.0, index=idx))
            continue
        returns = rows.pivot(index="Date", columns=["A", "B"], values="Net Return")
        pos = rows.pivot(index="Date", columns=["A", "B"], values="Position")
        assert returns.index.equals(idx) and returns.notna().all().all()
        flat = pos.shift(fill_value=0).eq(0)
        nav = ((1 + returns) * (1 + flat.mul(fraction * rf.loc[idx], axis=0))).cumprod()
        prev = nav.shift(fill_value=1)
        parts.append(nav.sum(axis=1) / prev.sum(axis=1) - 1)
        idle_parts.append((prev * flat).sum(axis=1) / prev.sum(axis=1))
    return pd.concat(parts), pd.concat(idle_parts)


def basket_matrix(audit, fee, sweep, baseline, rf):
    dates = baseline.index
    # Wide operations keep the thousands of independent sleeves aligned by calendar date.
    books = {}
    for w, g in audit.groupby("Window"):
        cols = ["Net Return", "Equity", "Position", "Traded Value ($)"]
        a = g.pivot(index="Date", columns="Basket", values=cols)
        idx = dates[baseline.Window.eq(w)]
        assert a.index.equals(idx) and a.notna().all().all()
        r = a["Net Return"]
        held = a.Position.ne(0)
        old = held.shift(fill_value=False)
        entry, exit_ = held & ~old, old & ~held
        assert not held.iloc[-1].any() and entry.sum().equals(exit_.sum())
        prior = a.Equity.shift()
        prior.iloc[0] = a.Equity.iloc[0] / (1 + r.iloc[0])
        factor = (1 + r) / (1 + fee * entry) - fee * exit_ * a["Traded Value ($)"] / prior
        factor *= 1 + (~old).mul(sweep * rf.loc[idx], axis=0)
        assert np.isfinite(factor).all().all() and (factor > 0).all().all()
        books[w] = factor.cumprod()
    return books


def from_books(books, selection, baseline, rf, sweep=1.0):
    parts = []
    for w, block in baseline.groupby("Window"):
        frame = books[w]
        chosen = selection.get(w, {})
        cash = 1 - sum(chosen.values())
        assert cash >= -1e-9 and set(chosen) <= set(frame.columns)
        nav = cash * (1 + sweep * rf.loc[block.index]).cumprod()
        if chosen:
            nav += frame[list(chosen)] @ pd.Series(chosen)
        parts.append(nav / nav.shift(fill_value=1) - 1)
    return pd.concat(parts)


def triple_weights(rule, ranked, excluded_keys):
    result, stats = {}, []
    for w, g in ranked.groupby("Window"):
        chosen, used = [], set()
        for p in g.itertuples():
            names = set(p.Basket.split("|"))
            if rule == "disjoint" and names & used:
                continue
            used |= names
            chosen.append(p.Basket)
            if len(chosen) == (50 if rule == "top50" else 10):
                break
        result[w] = {b: 1 / len(chosen) for b in chosen if (w, b) not in excluded_keys}
        stats.append((w, len(chosen), len(used), len(chosen) - len(result[w])))
    return result, pd.DataFrame(stats, columns=["Window", "Selected", "Names", "Reserved"])


def equal_weights(frame):
    return {w: dict.fromkeys(g.Basket, 1 / len(g)) for w, g in frame.groupby("Window")}


def cluster_agrees(p, labels):
    a, b = [labels.get((p.Window, t)) for t in [p.A, p.B]]
    return a is not None and a == b and a[1] >= 0
