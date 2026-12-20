"""Read and validate the saved zero-cost portfolio and its trade records."""

import numpy as np
import pandas as pd


def load_trade_history(folder, backtest_end):
    portfolio = (
        pd.read_csv(folder / 'portfolio_daily.csv', parse_dates=['Date'])
        .set_index('Date')
        .sort_index()
    )
    trades = pd.read_csv(folder / 'trades.csv')
    for col in ['Entry Signal Date', 'Entry Date', 'Exit Signal Date', 'Exit Date']:
        trades[col] = pd.to_datetime(trades[col])
    assert portfolio.index.is_unique and portfolio.index.max() < backtest_end
    assert trades[['Entry Date', 'Exit Date']].notna().all().all()
    assert trades['Exit Date'].ge(trades['Entry Date']).all()
    trades['Entry Year'] = trades['Entry Date'].dt.year
    trades['Exit Year'] = trades['Exit Date'].dt.year
    trades['Pair'] = [' / '.join(sorted((a, b))) for a, b in zip(trades.A, trades.B)]
    return portfolio, trades


def load_sector_history(root, folder, backtest_end):
    portfolio = (
        pd.read_csv(folder / 'portfolio_daily.csv', parse_dates=['Date'])
        .set_index('Date')
        .sort_index()
    )
    windows = pd.read_csv(folder / 'window_summary.csv')
    selected = pd.read_csv(folder / 'selected_pairs.csv', dtype={'Industry Group Code': str})
    trades = pd.read_csv(folder / 'trades.csv', parse_dates=['Entry Date', 'Exit Date'])
    daily = pd.read_csv(folder / 'pair_daily.csv.gz', parse_dates=['Date'])
    mapping = pd.read_csv(root / 'data/gics/ticker_gics.csv', dtype=str)
    assert portfolio.index.is_unique and portfolio.index.max() < backtest_end
    assert not selected.duplicated(['Window', 'A', 'B']).any()
    keys = ['Window', 'A', 'B']
    # Saved pair selection uses GICS4; evaluate those pairs together by GICS2 sector.
    sector_labels = mapping[['Industry Group Code', 'Sector Code', 'Sector']].drop_duplicates()
    assert not sector_labels['Industry Group Code'].duplicated().any()
    assert selected['Industry Group Code'].str.fullmatch(r'\d{4}').all()
    selected = selected.merge(
        sector_labels, on='Industry Group Code', how='left', validate='many_to_one'
    )
    assert selected['Sector Code'].notna().all()
    assert selected['Sector Code'].str.fullmatch(r'\d{2}').all()
    sector_map = mapping[['Ticker', 'Sector Code', 'Sector']].drop_duplicates()
    assert not sector_map['Ticker'].duplicated().any()
    ticker_sectors = sector_map.set_index('Ticker')['Sector Code']
    for leg in ['A', 'B']:
        assert selected[leg].map(ticker_sectors).eq(selected['Sector Code']).all(), (
            'Pair sector mismatch'
        )
    labels = selected[keys + ['Sector Code', 'Sector']]
    daily = daily.merge(labels, on=keys, how='left', validate='many_to_one')
    trades = trades.merge(labels, on=keys, how='left', validate='many_to_one')
    assert daily['Sector Code'].notna().all() and trades['Sector Code'].notna().all()
    all_sectors = sector_map[['Sector Code', 'Sector']].drop_duplicates().sort_values('Sector Code')
    assert not all_sectors['Sector Code'].duplicated().any()
    return portfolio, windows, selected, trades, daily, keys, all_sectors


def attach_prices(root, portfolio, stock_legs):
    price_parts = []
    for ticker in sorted(stock_legs['Stock'].unique()):
        bars = pd.read_csv(
            root / 'data/historical' / f'{ticker}.csv', usecols=['Date', 'Adj Close']
        )
        bars['Date'] = pd.to_datetime(bars['Date'])
        bars = bars.loc[bars['Date'].isin(portfolio.index)].copy()
        assert not bars['Date'].duplicated().any()
        bars['Adj Close'] = pd.to_numeric(bars['Adj Close'], errors='coerce')
        bars['Stock'] = ticker
        price_parts.append(bars)
    stock_prices = (
        pd.concat(price_parts, ignore_index=True)
        if price_parts
        else pd.DataFrame(columns=['Date', 'Adj Close', 'Stock'])
    )
    stock_legs = stock_legs.merge(
        stock_prices, on=['Date', 'Stock'], how='left', validate='many_to_one'
    )
    assert (np.isfinite(stock_legs['Adj Close']) & stock_legs['Adj Close'].gt(0)).all()
    return stock_legs


def reconstruct_exposure(root, portfolio, pair_daily):
    # One row per active pair leg. Prices use the same adjusted scale as saved units.
    legs = []
    for leg in ['A', 'B']:
        part = pair_daily[['Date', 'Window', 'A', 'B', f'Units {leg}']].copy()
        part['Stock'] = part[leg]
        part = part.rename(columns={f'Units {leg}': 'Units'})
        part = part.loc[part['Units'].ne(0)]
        part['Pair'] = [' / '.join(sorted((a, b))) for a, b in zip(part.A, part.B)]
        legs.append(part[['Date', 'Window', 'Pair', 'Stock', 'Units']])
    stock_legs = pd.concat(legs, ignore_index=True)
    assert not stock_legs.duplicated(['Date', 'Window', 'Pair', 'Stock']).any()
    stock_legs = attach_prices(root, portfolio, stock_legs)
    stock_legs['Exposure ($)'] = stock_legs['Units'] * stock_legs['Adj Close']
    stock_legs['Long'] = stock_legs['Units'].gt(0).astype(int)
    stock_legs['Short'] = stock_legs['Units'].lt(0).astype(int)
    stock_exposure = (
        stock_legs.groupby(['Date', 'Stock'])
        .agg(
            Pairs=('Pair', 'nunique'),
            Long_pairs=('Long', 'sum'),
            Short_pairs=('Short', 'sum'),
            Net_exposure_dollars=('Exposure ($)', 'sum'),
            Gross_exposure_dollars=('Exposure ($)', lambda x: x.abs().sum()),
            Pair_names=('Pair', lambda x: ', '.join(sorted(x))),
        )
        .reset_index()
    )
    stock_exposure['Same direction overlap'] = stock_exposure['Long_pairs'].ge(2) | stock_exposure[
        'Short_pairs'
    ].ge(2)
    stock_exposure['Opposite directions'] = stock_exposure['Long_pairs'].gt(0) & stock_exposure[
        'Short_pairs'
    ].gt(0)
    stock_exposure['Portfolio equity ($)'] = stock_exposure['Date'].map(portfolio['Equity'])
    stock_exposure['Net exposure / equity (%)'] = (
        stock_exposure['Net_exposure_dollars'] / stock_exposure['Portfolio equity ($)'] * 100
    )
    stock_exposure['Gross exposure / equity (%)'] = (
        stock_exposure['Gross_exposure_dollars'] / stock_exposure['Portfolio equity ($)'] * 100
    )
    assert (
        stock_exposure['Pairs'] == stock_exposure['Long_pairs'] + stock_exposure['Short_pairs']
    ).all()
    assert (
        stock_exposure['Gross_exposure_dollars'] + 1e-7
        >= stock_exposure['Net_exposure_dollars'].abs()
    ).all()
    # Verify that leg reconstruction includes every saved nonzero holding.
    np.testing.assert_allclose(
        stock_exposure.groupby('Date')['Gross_exposure_dollars'].sum(),
        stock_legs.assign(absolute=stock_legs['Exposure ($)'].abs())
        .groupby('Date')['absolute']
        .sum(),
    )
    return stock_exposure


def sector_metrics(group, returns, nav, trades, selected, portfolio, active, pnl, initial, rf):
    code = group['Sector Code']
    sector_returns = returns[code]
    wealth = nav[code]
    sector_trades = trades.loc[trades['Sector Code'].eq(code)]
    sector_pairs = selected.loc[selected['Sector Code'].eq(code)]
    window_returns = (1 + sector_returns).groupby(portfolio.Window).prod() - 1
    present = sorted(sector_pairs.Window.unique())
    annual = wealth.iloc[-1] ** (252 / len(wealth)) - 1
    vol = sector_returns.std(ddof=1) * np.sqrt(252)
    profit = sector_trades.loc[sector_trades['Net P/L ($)'].gt(0), 'Net P/L ($)'].sum()
    loss = -sector_trades.loc[sector_trades['Net P/L ($)'].lt(0), 'Net P/L ($)'].sum()
    pairs = {tuple(sorted((a, b))) for a, b in zip(sector_pairs.A, sector_pairs.B)}
    return group | {
        'Selected pair-windows': len(sector_pairs),
        'Unique pairs': len(pairs),
        'Selected windows': len(present),
        'Traded windows': sector_trades.Window.nunique(),
        'Active days (%)': active[code].gt(0).mean() * 100,
        'Trades': len(sector_trades),
        'PnL ($)': pnl[code].sum(),
        'Contribution (pp)': pnl[code].sum() / initial * 100,
        'Sleeve total return': wealth.iloc[-1] - 1,
        'CAGR': annual,
        'Volatility': vol,
        'Sharpe': (annual - rf) / vol if vol > 1e-12 else np.nan,
        'Max drawdown': -(wealth / wealth.cummax().clip(lower=1) - 1).min(),
        'Win rate': sector_trades['Net P/L ($)'].gt(0).mean(),
        'Profit factor': profit / loss if loss > 0 else (np.inf if profit > 0 else np.nan),
        'Mean-reversion exit rate': sector_trades['Exit Reason'].eq('Mean reversion').mean(),
        'Stop exit rate': sector_trades['Exit Reason'].eq('Stop loss').mean(),
        'Window-end exit rate': sector_trades['Exit Reason'].eq('End of window').mean(),
        'Median holding sessions': sector_trades['Holding Sessions'].median(),
        'Mean trade return': sector_trades['Net Return'].mean(),
        'Profitable selected windows': window_returns.reindex(present).gt(0).mean()
        if present
        else np.nan,
    }
