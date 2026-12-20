"""Historical experiments on the saved next-close Engle–Granger books (notebook 22)."""
from dataclasses import dataclass, replace
from functools import lru_cache
from itertools import product
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from joint_grid_search import decide_order
from risk_free import load_treasury_yields

ROOT = Path(__file__).resolve().parents[1]
GRID = ROOT / 'outputs/reentry_grid_search/734dc00f6754140c8cc8'
THREE = pd.Timestamp('2023-08-25')
FOUR = pd.Timestamp('2022-08-25')


@dataclass(frozen=True)
class Rules:
    hedge: str = 'EG'
    schedule: str = 'published'
    gate: str = 'all'
    exit: str = 'shadow'
    budget: str = 'equal'
    signal: str = 'shadow'


@dataclass(frozen=True)
class Funding:
    fee: float = .0003
    borrow: float = 0.
    sweep: float = 1.


SCHEDULES = {
    # formation months, trading months, correlation, entry, exit, stop
    'published': (18, 6, .8, 1.5, 0, 5),
    'wider universe': (18, 6, .7, 1.5, 0, 5),
    'short formation': (12, 6, .8, 1.5, 0, 5),
    'quarterly reset': (18, 3, .8, 1.5, 0, 5),
    'wide entry': (18, 6, .8, 2.5, 0, 5),
    'nearer exit': (18, 6, .8, 1.5, .5, 5),
    'tighter stop': (18, 6, .8, 1.5, 0, 4),
}


INHERITED = 'Notebook 17 winner'
GRID_PARAMETERS = ['formation_months', 'trading_months', 'correlation_threshold', 'eg_significance',
                   'entry_z', 'exit_z', 'stop_z', 'reentry_method']


@lru_cache(None)
def ranked_grid():
    """Use notebook 17's completed grid, score, and tie breakers."""
    grid = pd.read_csv(GRID/'grid_summary.csv')
    manifest = json.loads((GRID/'search_manifest.json').read_text())
    expected = pd.DataFrame(manifest['parameters'])
    def ordered(frame):
        return frame[GRID_PARAMETERS].sort_values(GRID_PARAMETERS).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered(grid), ordered(expected), check_dtype=False)
    assert grid.Status.eq('complete').all() and grid['Annualized Volatility'].gt(0).all()
    grid['Return / Volatility'] = grid['Annualized Return']/grid['Annualized Volatility']
    order = ['Return / Volatility', 'Annualized Volatility', 'Maximum Drawdown', *GRID_PARAMETERS]
    return grid.sort_values(order, ascending=[False]+[True]*(len(order)-1)).reset_index(drop=True)


def book_path(name):
    if name == "Baseline 2":
        from baseline import run_baseline
        return run_baseline(ROOT, variant=2)
    if name == INHERITED:
        winner = ranked_grid().iloc[0]
        path = GRID/Path(winner['Output Folder']).name
        params = json.loads((path/'parameters.json').read_text())
        assert params['run_id'] == GRID.name and params['cost_bps_per_leg'] == 3
        assert all(winner[key] == params[key] for key in GRID_PARAMETERS)
        return path
    form, trade, corr, entry, exit_z, stop = SCHEDULES[name]
    return GRID / (f'formation_months_{form}_trading_months_{trade}_correlation_threshold_{corr}'
                   f'_eg_significance_0.01_entry_z_{entry}_exit_z_{exit_z}_stop_z_{stop}_reentry_retreat_1')


@lru_cache(None)
def price(ticker, folder):
    p = pd.read_csv(ROOT / 'data' / folder / f'{ticker}.csv', usecols=['Date', 'Adj Close'],
                    parse_dates=['Date'], index_col='Date')['Adj Close']
    return pd.to_numeric(p, errors='coerce').sort_index()


@lru_cache(None)
def market():
    obj = json.loads((ROOT / 'data/factors/notebook20/spy_yahoo.json').read_text())['chart']['result'][0]
    idx = pd.to_datetime(obj['timestamp'], unit='s', utc=True).tz_convert('America/New_York').tz_localize(None).normalize()
    return pd.Series(obj['indicators']['adjclose'][0]['adjclose'], index=idx)


@lru_cache(None)
def formation_market_returns():
    with zipfile.ZipFile(ROOT/'data/factors/notebook10/ff3_daily.zip') as archive:
        lines = archive.read(archive.namelist()[0]).decode('utf-8-sig').splitlines()
    header = next(line for line in lines if line.replace(' ', '').startswith(',Mkt-RF,SMB,HML,RF'))
    data = [line for line in lines if line.split(',')[0].strip().isdigit()]
    ff = pd.read_csv(io.StringIO('\n'.join([header, *data])), index_col=0)
    ff.index = pd.to_datetime(ff.index.astype(str), format='%Y%m%d')
    return (ff['Mkt-RF']+ff['RF'])/100


@lru_cache(None)
def calendar():
    # Both schedules have the same half-year boundaries. Section 06 also
    # runs on a fresh checkout without the historical re-entry grid.
    path = book_path('published') / 'portfolio_daily.csv'
    if not path.exists():
        path = book_path('Baseline 2') / 'portfolio_daily.csv'
    d = pd.read_csv(path, parse_dates=['Date'], index_col='Date')
    rf = load_treasury_yields().reindex(d.index-pd.Timedelta(days=1), method='ffill', tolerance='7D')
    rf = pd.Series(np.expm1(np.log1p(rf.to_numpy()/100)/252), index=d.index, name='Treasury')
    assert rf.notna().all() and d.index.is_unique and d.index.is_monotonic_increasing
    return d, rf


@dataclass
class Pair:
    industry: str
    a: str
    b: str
    beta: float
    vol_ratio: float
    market_ratio: float
    risk: float
    half_life: float
    sigma: float
    px: np.ndarray
    # Feature arrays have one extra row at the front for the last formation close.
    z: np.ndarray
    inward: np.ndarray
    correlation: np.ndarray
    moving_z: np.ndarray
    events: np.ndarray
    reentry: np.ndarray
    sector: str = ""


@lru_cache(None)
def get_book(name):
    path = book_path(name)
    daily = pd.read_csv(path/'portfolio_daily.csv', parse_dates=['Date'], index_col='Date')
    windows = pd.read_csv(path/'windows.csv', parse_dates=['Formation Start'], index_col='Window')
    pairs = pd.read_csv(path/'selected_pairs.csv')
    audit = pd.read_csv(path/'pair_daily.csv.gz', parse_dates=['Date']).groupby(['Window', 'A', 'B'])
    dates, rf = calendar()[0].index, calendar()[1]
    assert daily.index.equals(dates)
    result = []
    for w, frame in daily.groupby('Window', sort=False):
        idx = frame.index
        book = []
        for _, row in pairs.loc[pairs.Window.eq(w)].iterrows():
            a, b, beta = row.A, row.B, row.Beta
            names = [a, b]
            fdates = formation_market_returns().loc[windows.at[w, 'Formation Start']:idx[0]-pd.Timedelta(days=1)].index
            hist = pd.concat([price(t, 'Filter_historical') for t in names], axis=1).reindex(fdates)
            live = pd.concat([price(t, 'historical') for t in names], axis=1).reindex(idx)
            assert np.isfinite(hist).all().all() and np.isfinite(live).all().all() and len(hist) == row.Observations
            both = pd.concat([hist, live])
            logp = np.log(both)
            spread = logp.iloc[:, 0]-beta*logp.iloc[:, 1]
            s = row['Spread Std']
            z = (spread-row['Spread Mean'])/s
            np.testing.assert_allclose([spread.iloc[:len(hist)].mean(), spread.iloc[:len(hist)].std()],
                                       [row['Spread Mean'], s], atol=1e-7)
            changes = both.pct_change()
            form = changes.iloc[1:len(hist)]
            m = formation_market_returns().loc[form.index]
            covs = [form.iloc[:, j].cov(m) for j in [0, 1]]
            # Shrink single-stock market betas halfway to one before hedging market exposure.
            mb = .5 + .5*np.array(covs)/m.var()
            market_ratio = np.clip(mb[0]/mb[1], .5, 2.) if min(mb) > 0 else 1.
            fz = z.iloc[:len(hist)].to_numpy()
            phi = np.polyfit(fz[:-1], fz[1:], 1)[0]
            hl = -np.log(2)/np.log(phi) if 0 < phi < 1 else np.inf
            rolling = (spread-spread.rolling(63).mean())/spread.rolling(63).std()
            recent_corr = changes.iloc[:, 0].rolling(21).corr(changes.iloc[:, 1])
            inward = np.sign(z) * z.diff() < 0
            start = len(hist)-1
            rows = audit.get_group((w, a, b)).set_index('Date')
            assert rows.index.equals(idx)
            np.testing.assert_allclose(rows.z, z.loc[idx], atol=1e-7)
            actions = np.where(rows.Action.notna(), rows.Position, np.nan)
            book.append(Pair(row['Industry Group'], a, b, beta, np.clip(form.std().iloc[0]/form.std().iloc[1], .5, 2.),
                             market_ratio, (form.iloc[:, 0]-form.iloc[:, 1]).std()/2, hl, s,
                             live.to_numpy(), z.iloc[start:].to_numpy(), inward.iloc[start:].to_numpy(),
                             recent_corr.iloc[start:].to_numpy(), rolling.iloc[start:].to_numpy(),
                             actions, rows.Action.eq('Re-entry').to_numpy(),
                             str(row['Industry Group Code'])[:2]))
        result.append((idx, rf.loc[idx].to_numpy(), book))
    return result


def admit(p, i, direction, gate, rate, remaining):
    # i is the fill offset in the price array and the SIGNAL offset in the feature arrays.
    if gate == 'turn inward':
        return p.inward[i]
    if gate == 'recent correlation':
        return p.correlation[i] >= .60
    if gate == 'rolling agreement':
        return direction*p.moving_z[i] <= -1
    if gate == 'opportunity hurdle':
        # Approximate potential convergence per dollar gross less 6 bp round trip
        # and 20 sessions of foregone Treasury accrual. Minimum edge cushion 1%.
        return abs(p.z[i])*p.sigma/(1+abs(p.beta)) > .01 + .0006 + 20*rate
    if gate == 'window runway':
        return remaining >= 20
    if gate == 'first entries':
        return not p.reentry[i]
    return True


def fresh_orders(p, mode, thresholds=(1.5, 0., 5.)):
    """Independent signal stream using the project's permanent within-window stop."""
    if mode == 'rolling center':
        signal = p.moving_z
    elif mode == 'hybrid center':
        signal = (p.z+p.moving_z)/2
    else:
        signal = p.z
    events = np.full(len(p.px), np.nan)
    blocked, direction = False, 0
    for i, score in enumerate(signal[:-1]):
        if mode == 'rolling entry' and not direction:
            # Once invested, the formation score controls convergence and stops.
            score = p.moving_z[i]
        order, blocked = decide_order(direction, score, blocked, *thresholds)
        if i == len(events)-1:
            order = (0, 'End of window') if direction else None
        if order:
            target, _ = order
            if mode == 'confirmed entry' and target and not p.inward[i]:
                continue
            events[i] = direction = target
    return events


@lru_cache(None)
def signal_thresholds(schedule):
    if schedule == 'Baseline 2':
        from baseline import load_baseline
        params = load_baseline(ROOT, variant=2)['parameters']
        return params['entry_z'], params['exit_z'], params['stop_z']
    return SCHEDULES[schedule][-3:]


def replay(p, rates, rules, funding, *, completed=None, entry_hedges=None):
    hedge = {'EG': p.beta, 'equal dollars': 1., 'vol balance': p.vol_ratio,
             'market balance': p.market_ratio, 'half shrink': (1+p.beta)/2}[rules.hedge]
    events = p.events
    if rules.signal != 'shadow':
        events = fresh_orders(p, rules.signal, signal_thresholds(rules.schedule))

    def eligible(i, event, rate):
        return admit(p, i, event, rules.gate, rate, len(rates)-i-1)

    if rules.exit == 'rolling exit':
        # Keep baseline orders and stops. A rolling target can only close earlier.
        target = signal_thresholds(rules.schedule)[1]
        events = events.copy()
        position = 0
        for i, event in enumerate(events):
            if np.isfinite(event):
                position = event
            elif position and position * p.moving_z[i] >= -target:
                events[i] = position = 0

    return replay_events(p.px, p.z, events, rates, hedge, rules.exit, funding,
                         eligible=eligible, completed=completed, entry_hedges=entry_hedges)


def replay_events(px, z, events, rates, hedge, exit_rule, funding, *,
                  eligible=None, completed=None, entry_hedges=None):
    """Apply exits to a paper trade schedule. z[i] is the close before fill i."""
    cash, ua, ub = 1., 0., 0.
    direction, entry, trades = 0, -1, 0
    nav = np.empty(len(rates))
    for i, ((a, b), rate, event) in enumerate(zip(px, rates, events)):
        if direction:
            last_a, last_b = px[i-1]
            cash -= funding.borrow/252 * (-min(ua*last_a, 0)-min(ub*last_b, 0))
            age = i-1-entry
            # Decide at previous close. No re-entry until a fresh shadow entry occurs.
            timed = exit_rule == '20-day exit' and age >= 19
            stalled = exit_rule == 'stalled exit' and age >= 9 and direction*(z[i]-z[entry+1]) <= 0
            target_hit = exit_rule == 'half convergence' and direction*z[i] >= .5*direction*z[entry]
            if event == 0 or timed or stalled or target_hit:
                cash += ua*a + ub*b - funding.fee*(abs(ua*a)+abs(ub*b))
                if completed is not None:
                    completed[i] += 1
                ua = ub = 0.
                direction = 0
        else:
            cash *= 1+funding.sweep*rate
            if np.isfinite(event) and event != 0 and (eligible is None or eligible(i, event, rate)):
                direction, entry = int(event), i
                if entry_hedges is not None:
                    hedge = entry_hedges[i]
                gross = cash/(1+funding.fee)
                ua = direction*gross/((1+abs(hedge))*a)
                ub = -direction*hedge*gross/((1+abs(hedge))*b)
                cash -= ua*a+ub*b+funding.fee*gross
                trades += 1
        nav[i] = cash + ua*a + ub*b
    assert direction == 0 and np.isfinite(nav).all() and nav.min() > 0
    return nav, trades


def weights(book, method):
    if method == 'pair cap':
        # The remainder accrues bills through pair_history.
        return np.full(len(book), min(.10, 1 / len(book))) if book else np.empty(0)
    if method in ('industry balance', 'sector balance'):
        groups = [p.industry if method == 'industry balance' else p.sector for p in book]
        return np.array([1/(len(set(groups))*groups.count(g)) for g in groups])
    if method == 'name overlap':
        legs = [t for p in book for t in (p.a, p.b)]
        raw = [1/max(legs.count(p.a), legs.count(p.b)) for p in book]
    elif method == 'fast half-life':
        raw = [1 if p.half_life <= 10 else 0 for p in book]
    elif method == 'inverse risk':
        raw = [1/p.risk for p in book]
    else:
        raw = np.ones(len(book))
    return np.array(raw)/sum(raw) if sum(raw) else np.zeros(len(book))


@lru_cache(None)
def pair_history(rules, funding):
    parts, trips = [], []
    for dates, rates, book in get_book(rules.schedule):
        completed = np.zeros(len(dates), dtype=int)
        ws = weights(book, rules.budget)
        nav = (1-ws.sum())*np.cumprod(1+funding.sweep*rates)
        for pair, w in zip(book, ws):
            if w > 0:
                path, _ = replay(pair, rates, rules, funding, completed=completed)
                nav += w*path
        trips.append(pd.Series(completed, index=dates))
        parts.append(pd.Series(nav/np.r_[1., nav[:-1]]-1, index=dates))
    return pd.concat(parts), pd.concat(trips)


def pair_returns(rules, funding):
    returns, trips = pair_history(rules, funding)
    return returns, int(trips.sum())


def individual_rules():
    cases = {'Published EG': Rules()}
    for field, options in [('hedge', ['equal dollars', 'vol balance', 'market balance', 'half shrink']),
                           ('gate', ['turn inward', 'recent correlation', 'rolling agreement', 'opportunity hurdle',
                                     'window runway', 'first entries']),
                           ('exit', ['20-day exit', 'stalled exit', 'half convergence']),
                           ('budget', ['industry balance', 'name overlap', 'fast half-life', 'inverse risk']),
                           ('signal', ['permanent stop', 'rolling center', 'hybrid center', 'confirmed entry']),
                           ('schedule', list(SCHEDULES)[1:])]:
        for option in options:
            cases[option] = replace(Rules(), **{field: option})
    return cases


def mix(books, weights_by_window):
    """Each row of weights is committed before the half-year starts. Shares then drift."""
    d, _ = calendar()
    result = []
    for (_, window), weights_ in zip(d.groupby('Window', sort=False), weights_by_window, strict=True):
        weights_ = np.asarray(weights_)
        assert np.isclose(weights_.sum(), 1) and (weights_ >= 0).all()
        legs = books.loc[window.index]
        nav = (1+legs).cumprod().to_numpy() @ weights_
        result.extend(nav/np.r_[1., nav[:-1]]-1)
    return pd.Series(result, index=d.index)


def constant_mix(books, weights_):
    return mix(books, [weights_]*calendar()[0].Window.nunique())


def spy_sleeve(funding):
    """Buy first close, sell last close each half-year. Charge both fills."""
    d, rf = calendar()
    r = market().pct_change().loc[d.index].copy()
    assert r.notna().all()
    for _, frame in d.groupby('Window'):
        first, last = frame.index[[0, -1]]
        r.at[first] = (1+funding.sweep*rf.at[first])/(1+funding.fee)-1
        r.at[last] = (1+r.at[last])*(1-funding.fee)-1
    return r


def strategy_rules():
    variants = {}
    for hedge, budget, gate in product(['EG', 'equal dollars', 'vol balance'],
                                       ['equal', 'industry balance'], ['all', 'recent correlation']):
        changes = [v for v, default in [(hedge, 'EG'), (budget, 'equal'), (gate, 'all')] if v != default]
        name = ' + '.join(changes) if changes else INHERITED
        variants[name] = Rules(schedule=INHERITED, hedge=hedge, budget=budget, gate=gate)
    return variants


POLICIES = ('always funded', 'trading profit gate', 'trading volatility scaling')
SPY_WEIGHTS = (0., .1, .2, .3, .5)


def exposure_schedule(signal_returns, policy, lookback=252):
    """Use only completed sessions of the supplied paper return stream at each reset."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown funding policy: {policy}")
    d, _ = calendar()
    allocations = {}
    for _, window in d.groupby('Window'):
        first = window.index[0]
        sample = signal_returns.loc[signal_returns.index < first].tail(lookback)
        w = 1.
        if len(sample) == lookback:
            if policy == 'trading profit gate':
                w = float(sample.mean() > 0)
            elif policy == 'trading volatility scaling':
                vol = sample.std()*np.sqrt(252)
                w = min(1., .03/vol) if vol > 0 else 1.
        allocations[first] = w
    return pd.Series(allocations, name='Fraction of pairs budget funded')


def adjust_exposure(book, policy, funding):
    """Reproduce the original standalone diagnostics on daily excess returns."""
    _, rf = calendar()
    amounts = exposure_schedule(book-rf, policy)
    return mix(pd.concat([book, rf*funding.sweep], axis=1), [[w, 1-w] for w in amounts])


def funded_portfolio(rule, policy, spy_weight, funding=Funding()):
    """Fund exactly one paper book and count only completed trades in funded windows."""
    book, paper_trips = pair_history(rule, funding)
    # Use the same trades, fees and borrow with a zero cash sweep for the decision.
    trading, _ = pair_history(rule, replace(funding, sweep=0.))
    amounts = exposure_schedule(trading, policy)
    cash = calendar()[1]*funding.sweep
    weights = [[(1-spy_weight)*w, (1-spy_weight)*(1-w), spy_weight] for w in amounts]
    returns = mix(pd.concat([book, cash, spy_sleeve(funding)], axis=1), weights)
    funded = amounts.reindex(book.index, method='ffill').gt(0) & (spy_weight < 1)
    return returns, paper_trips.where(funded, 0), amounts


def catalog():
    curves = {}
    for book, rule in strategy_rules().items():
        for policy, w in product(POLICIES, SPY_WEIGHTS):
            curves[book, policy, w] = funded_portfolio(rule, policy, w)[0]
    result = pd.DataFrame(curves)
    result.columns.names = ['Book', 'Funding', 'SPY weight']
    return result


def first_best(series):
    """Resolve numerical ties by the declared menu order."""
    return series.index[np.isclose(series, series.max(), atol=1e-10, rtol=0)][0]


def best_book_first(curves, rf):
    """Rank bare books first. Then rank funded allocations only for that period's top book."""
    scores = sharpe(curves.sub(rf.loc[curves.index], axis=0))
    bare = scores.xs(('always funded', 0.), level=('Funding', 'SPY weight'))
    book = first_best(bare)
    policy, w = first_best(scores.loc[book])
    return book, policy, w


def sharpe(excess):
    return np.sqrt(252)*excess.mean()/excess.std()


def summary(curves):
    _, rf = calendar()
    excess = curves.sub(rf, axis=0)
    def dd(series):
        wealth = (1+series).cumprod()
        return (1-wealth/wealth.cummax().clip(lower=1)).max()*100
    return pd.DataFrame({
        'Full': sharpe(excess), 'Pre-3y': sharpe(excess.loc[excess.index < THREE]),
        'Last 3y': sharpe(excess.loc[excess.index >= THREE]), 'Pre-4y': sharpe(excess.loc[excess.index < FOUR]),
        'Last 4y': sharpe(excess.loc[excess.index >= FOUR]), 'Ex 2020–22': sharpe(excess.loc[~excess.index.year.isin([2020,2021,2022])]),
        'CAGR %': np.expm1(np.log1p(curves).mean()*252)*100, 'Vol %': curves.std()*np.sqrt(252)*100,
        'Drawdown %': curves.apply(dd)})


def walk_forward(curves, years=3):
    """Expanding selection at flat half-year boundaries. All candidates funded identically."""
    d, rf = calendar()
    picks, pieces = [], []
    for w, window in d.groupby('Window'):
        first = window.index[0]
        if first < d.index[0]+pd.DateOffset(years=years):
            continue
        train = curves.loc[curves.index < first]
        label = first_best(sharpe(train.sub(rf.loc[train.index], axis=0)))
        picks.append((first, label))
        pieces.append(curves[label].loc[window.index])
    return pd.concat(pieces), pd.DataFrame(picks, columns=['Start', 'Selected'])


def paired_interval(a, b, block=63, draws=3000):
    """Paired circular block resampling of daily excess returns, conditional on two fixed rules."""
    assert a.index.equals(b.index)
    x, y = a.to_numpy(), b.to_numpy()
    rng = np.random.default_rng(1123)
    delta = []
    for starts in np.array_split(rng.integers(len(x), size=(draws, int(np.ceil(len(x)/block)))), 30):
        ix = ((starts[:, :, None]+np.arange(block)) % len(x)).reshape(len(starts), -1)[:, :len(x)]
        aa, bb = x[ix], y[ix]
        delta.extend(np.sqrt(252)*(aa.mean(axis=1)/aa.std(axis=1, ddof=1)-bb.mean(axis=1)/bb.std(axis=1, ddof=1)))
    return np.quantile(delta, [.025, .975])


def simultaneous_sharpe_bound(candidates, benchmark, block=63, draws=3000):
    """One-sided 95% lower bounds for Sharpe differences over a fixed candidate menu.

    Inputs are daily excess returns on identical dates. Resample identical circular
    blocks across columns and take the maximum centered Sharpe error in each draw.
    Block sums and sums of squares give the same sample Sharpes as expanding rows.
    """
    assert candidates.index.equals(benchmark.index)
    values = np.column_stack([candidates, benchmark])
    n = len(values)
    assert 0 < block <= n and np.isfinite(values).all()
    moments = np.column_stack([values, values**2])
    extended = np.vstack([moments, moments[:block]])
    prefix = np.vstack([np.zeros(moments.shape[1]), extended.cumsum(axis=0)])
    full, rest = divmod(n, block)
    blocks = prefix[block:block+n]-prefix[:n]
    tails = prefix[rest:rest+n]-prefix[:n]
    point = values.mean(axis=0)/values.std(axis=0, ddof=1)*np.sqrt(252)
    improvement = point[:-1]-point[-1]
    rng = np.random.default_rng(1123)
    maxima = []
    for starts in np.array_split(rng.integers(n, size=(draws, full+1)), 100):
        sums = blocks[starts[:, :full]].sum(axis=1) + tails[starts[:, -1]]
        total, sq_total = np.hsplit(sums, 2)
        variance = (sq_total-total**2/n)/(n-1)
        boot = np.sqrt(252)*total/n/np.sqrt(variance)
        errors = boot[:, :-1]-boot[:, -1:]-improvement
        maxima.extend(errors.max(axis=1))
    assert np.isfinite(maxima).all()
    return pd.Series(improvement-np.quantile(maxima,.95), index=candidates.columns)
