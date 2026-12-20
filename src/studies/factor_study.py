"""Read cached factors and estimate the portfolio and stock regressions."""

import hashlib
import io
import json
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from IPython.display import display
from matplotlib.ticker import PercentFormatter


def load_factors(cache):
    sources = json.loads((cache / 'sources.json').read_text())
    for name, meta in sources.items():
        assert hashlib.sha256((cache / name).read_bytes()).hexdigest() == meta['sha256'], name
    j = json.loads((cache / 'sp500_yahoo.json').read_text())['chart']['result'][0]
    assert j['meta']['symbol'] == '^GSPC'
    sp = pd.Series(
        j['indicators']['quote'][0]['close'],
        index=pd.to_datetime(j['timestamp'], unit='s', utc=True)
        .tz_convert('America/New_York')
        .tz_localize(None)
        .normalize(),
        name='SP500 price',
    )
    assert sp.index.is_unique
    brent_frame = pd.read_csv(cache / 'brent_fred.csv', na_values=['.'])
    brent = pd.Series(
        pd.to_numeric(brent_frame['DCOILBRENTEU']).to_numpy(),
        index=pd.to_datetime(brent_frame.iloc[:, 0]),
        name='Brent price',
    )
    assert brent.index.is_unique and brent.dropna().gt(0).all()
    with zipfile.ZipFile(cache / 'ff3_daily.zip') as archive:
        text = archive.read(archive.namelist()[0]).decode('utf-8-sig')
    lines = text.splitlines()
    header = next(line for line in lines if line.replace(' ', '').startswith(',Mkt-RF,SMB,HML,RF'))
    rows = [
        line
        for line in lines
        if len(line.split(',')[0].strip()) == 8 and line.split(',')[0].strip().isdigit()
    ]
    ff = pd.read_csv(io.StringIO('\n'.join([header] + rows)), index_col=0)
    ff.index = pd.to_datetime(ff.index.astype(str), format='%Y%m%d')
    ff = ff.apply(pd.to_numeric)
    assert ff.index.is_unique
    ff = ff.mask(ff.le(-99)) / 100  # French missing-value sentinels, then percentage -> decimal.
    return sources, sp, brent, ff


def fit_model(y, factors, lags):
    X = sm.add_constant(factors, has_constant='add')
    if np.linalg.matrix_rank(X) != X.shape[1]:
        raise ValueError('Rank-deficient factor matrix')
    fit = sm.OLS(y, X, missing='raise').fit(cov_type='HAC', cov_kwds={'maxlags': lags})
    ci = fit.conf_int()
    table = pd.DataFrame(
        {
            'Coefficient': fit.params,
            'HAC std error': fit.bse,
            'HAC t': fit.tvalues,
            'p-value': fit.pvalues,
            '95% lower': ci[0],
            '95% upper': ci[1],
        }
    )
    return fit, table


def plot_factor_paths(path, name, out):
    fig, axes = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
    for col in ['Raw return', 'Excess return', 'Alpha retained', 'Strict residual']:
        assert path[col].gt(-1).all()
        axes[0].plot(path.index, (1 + path[col]).cumprod() - 1, label=col)
    axes[0].set_title(name + ': compounded paths on common observed dates')
    axes[0].set_ylabel('Cumulative return')
    axes[0].yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].legend()
    axes[1].plot(
        path.index,
        path['Alpha retained'].rolling(126, min_periods=126).mean() * 252,
        label='126-observation mean × 252',
    )
    axes[1].set_ylabel('Adjusted excess mean (annual)')
    axes[1].yaxis.set_major_formatter(PercentFormatter(1))
    axes[1].legend()
    for ax in axes:
        ax.axhline(0, color='gray', lw=0.7)
        ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(out / (name.replace(' ', '_') + '_returns.png'), dpi=150)
    plt.show()


def analyze(name, cols, sample, lags, out):
    y = sample['Portfolio-RF']
    fit, table = fit_model(y, sample[cols], lags)
    contribution = sample[cols].mul(fit.params[cols], axis=1)
    adjusted = y - contribution.sum(axis=1)
    path = pd.DataFrame(
        {
            'Raw return': sample['Net Return'],
            'RF': sample.RF,
            'Excess return': y,
            'Factor explained': contribution.sum(axis=1),
            'Alpha retained': adjusted,
            'Strict residual': fit.resid,
        }
    )
    np.testing.assert_allclose(
        y, fit.params['const'] + contribution.sum(axis=1) + fit.resid, atol=1e-12
    )
    np.testing.assert_allclose(adjusted, fit.params['const'] + fit.resid, atol=1e-12)
    assert abs(fit.resid.mean()) < 1e-12
    np.testing.assert_allclose(sm.add_constant(sample[cols]).T @ fit.resid, 0, atol=1e-10)
    ci = fit.conf_int().loc['const'] * 252
    summary = {
        'Model': name,
        'Sessions': len(y),
        'R squared': fit.rsquared,
        'Alpha annual (arithmetic)': fit.params['const'] * 252,
        'Alpha 95% lower': ci[0],
        'Alpha 95% upper': ci[1],
        'Alpha HAC p-value': fit.pvalues['const'],
        'Residual annual volatility': fit.resid.std(ddof=1) * np.sqrt(252),
        'Adjusted mean / vol (annual)': adjusted.mean() / adjusted.std(ddof=1) * np.sqrt(252),
    }
    display(table.round(6))
    print(
        f"R²: {fit.rsquared:.3%}; arithmetic annual alpha: {fit.params['const'] * 252:.3%}; HAC p: {fit.pvalues['const']:.4f}"
    )
    plot_factor_paths(path, name, out)
    path.to_csv(out / (name.replace(' ', '_') + '_daily.csv'))
    contribution.to_csv(out / (name.replace(' ', '_') + '_factor_contributions.csv'))
    return fit, table, path, summary


def rolling_estimates(sample, models, lookback):
    rolling_paths = {}
    for name, cols in models.items():
        X = sm.add_constant(sample[cols], has_constant='add').to_numpy()
        y = sample['Portfolio-RF'].to_numpy()
        rows = []
        for i in range(lookback, len(sample)):
            beta = np.linalg.lstsq(X[i - lookback : i], y[i - lookback : i], rcond=None)[0]
            adjusted = y[i] - X[i, 1:] @ beta[1:]
            rows.append((sample.index[i], adjusted, adjusted - beta[0], beta[0]))
        rolling_paths[name] = pd.DataFrame(
            rows, columns=['Date', 'Alpha retained', 'Forecast error', 'Prior daily alpha']
        ).set_index('Date')
    return rolling_paths


def plot_rolling_paths(sample, rolling_paths, out):
    fig, ax = plt.subplots(figsize=(12, 5))
    rolling_dates = next(iter(rolling_paths.values())).index
    ax.plot(
        rolling_dates,
        (1 + sample.loc[rolling_dates, 'Portfolio-RF']).cumprod() - 1,
        label='Raw excess return',
        color='black',
    )
    for name, path in rolling_paths.items():
        assert path['Alpha retained'].gt(-1).all()
        ax.plot(path.index, (1 + path['Alpha retained']).cumprod() - 1, label=name)
    ax.set(
        title='Prior-252-observation betas: adjusted excess returns retaining alpha',
        ylabel='Cumulative return',
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.grid(alpha=0.2)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / 'rolling_adjusted_returns.png', dpi=150)
    plt.show()


def stock_regressions(root, tickers, calendar, sample, models, lags):
    stock_metrics, stock_coefficients, stock_residuals = [], [], []
    for ticker in tickers:
        bars = pd.read_csv(
            root / 'data/historical' / f'{ticker}.csv',
            usecols=['Date', 'Adj Close'],
            parse_dates=['Date'],
        )
        assert not bars.Date.duplicated().any(), ticker
        price = pd.to_numeric(bars.set_index('Date')['Adj Close'], errors='raise').sort_index()
        assert price.dropna().gt(0).all(), ticker
        stock_return = price.reindex(calendar).pct_change(fill_method=None).reindex(sample.index)
        joined = sample.join(stock_return.rename('Stock return')).dropna()
        if len(joined) <= 252:
            raise ValueError(f'Insufficient stock coverage for {ticker}: {len(joined)}')
        for name, cols in models.items():
            y = joined['Stock return'] - joined.RF
            fit, table = fit_model(y, joined[cols], lags)
            adjusted = y - joined[cols].mul(fit.params[cols], axis=1).sum(axis=1)
            np.testing.assert_allclose(adjusted, fit.params['const'] + fit.resid, atol=1e-12)
            assert abs(fit.resid.mean()) < 1e-12
            stock_metrics.append(
                {
                    'Stock': ticker,
                    'Model': name,
                    'Sessions': len(joined),
                    'First date': joined.index.min(),
                    'Last date': joined.index.max(),
                    'Missing common dates': len(sample) - len(joined),
                    'R squared': fit.rsquared,
                    'Alpha annual (arithmetic)': fit.params['const'] * 252,
                    'Alpha HAC p-value': fit.pvalues['const'],
                }
            )
            stock_coefficients.append(
                table.rename_axis('Term').reset_index().assign(Stock=ticker, Model=name)
            )
            stock_residuals.append(
                pd.DataFrame(
                    {
                        'Stock': ticker,
                        'Model': name,
                        'Excess return': y,
                        'Alpha retained': adjusted,
                        'Strict residual': fit.resid,
                    }
                )
                .rename_axis('Date')
                .reset_index()
            )
    return stock_metrics, stock_coefficients, stock_residuals
