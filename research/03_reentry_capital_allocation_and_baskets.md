## added the three year hold-out period to the backtesting dataset

## investigated the stop loss backlisting mechanism

![stop_loss_return_stats](assets/strategy_tests/post_stop_recovery_rates.png)

![stop_loss_return_stats](assets/strategy_tests/post_stop_spread_paths.png)

|Method|Original stops|Re-entry trades|Extra P&L ($)|Win rate|Mean trade return|Median trade return|Mean account return including no entry|Median entry delay|Mean-reversion exits|Stop exits|Window-end exits|
|---|---|---|---|---|---|---|---|---|---|---|---|
|Cross inward through 4σ|68|56|\$4,280.61|46.4%|0.63%|-0.16%|0.52%|2.500000|12|28|16|
|Retreat 1σ from extreme|68|54|\$6,429.77|53.7%|0.76%|0.20%|0.61%|11.500000|11|19|24|
|Fitted slope turns inward|68|67|\$5,689.86|44.8%|0.43%|-0.26%|0.42%|5.000000|10|35|2|

![stop_loss_return_stats](assets/strategy_tests/reentry_cross_inward_4_sigma.png)

![stop_loss_return_stats](assets/strategy_tests/reentry_retreat_1_sigma.png)

![stop_loss_return_stats](assets/strategy_tests/reentry_fitted_slope_turn.png)

||Original blacklist|Retreat 1σ re-entry|Difference|
|---|---|---|---|
|Cumulative Return|18.30%|25.38%|+7.08 pp|
|Annualized Return|1.67%|2.26%|+0.59 pp|
|Annualized Volatility|2.51%|2.82%|+0.32 pp|
|Annualized Risk-Free Return|2.42%|2.42%|+0.00 pp|
|Sharpe Ratio|-0.2970|-0.0561|0.2409|
|Maximum Drawdown|5.05%|6.50%|+1.45 pp|
|Number of Trades|260|314|54|
|Win Rate|61.54%|60.19%|-1.35 pp|
|Average P/L per Trade ($)|\$70.39|\$80.84|\$10.45|
|Average Return per Trade|0.40%|0.46%|+0.06 pp|
|Turnover (x)|76.0637|89.6126|13.5489|
|Transaction Costs ($)|\$0.00|\$0.00|\$0.00|
|Final equity ($)|\$118,301.54|\$125,382.76|\$7,081.22|
|Net profit ($)|\$18,301.54|\$25,382.76|\$7,081.22|

![stop_loss_return_stats](assets/strategy_tests/reentry_vs_blacklist_performance.png)

## Different capital allocation methods

![picture](assets/strategy_tests/capital_allocation_by_window.png)

| Experiment | Rule at each window start | Unallocated money |
|---|---|---|
| Capital cap | Each selected pair receives min(1 / selected count, **10%**) of portfolio equity | Stays in cash |
| Volatility weighting | Pair weight is proportional to **1 / formation hedge-return volatility**, normalized to sum to 100% | Cash only when no pairs are selected |
| Half-life filter | Retain pairs with a valid estimated half-life **≤20 trading sessions**, then divide capital equally among retained pairs | Entire portfolio in cash when no pairs pass |

|Metric|Original equal allocation|10% capital cap|Inverse volatility|Half-life <= 20 sessions|
|---|---|---|---|---|
|Cumulative Return|18.30%|8.52%|17.78%|18.25%|
|Annualized Return|1.67%|0.81%|1.63%|1.67%|
|Annualized Volatility|2.51%|1.49%|2.14%|2.46%|
|Annualized Risk-Free Return|2.42%|2.42%|2.42%|2.42%|
|Sharpe Ratio|-0.2970|-1.0770|-0.3689|-0.3044|
|Maximum Drawdown|5.05%|3.69%|2.79%|5.05%|
|Number of Trades|260|260|260|259|
|Win Rate|61.54%|61.54%|61.54%|61.39%|
|Average P/L per Trade ($)|\$70.39|\$32.75|\$68.40|\$70.45|
|Average Return per Trade|0.40%|0.40%|0.40%|0.39%|
|Turnover (x)|76.0637|46.1954|76.3141|76.1272|
|Transaction Costs ($)|\$0.00|\$0.00|\$0.00|\$0.00|
|Final equity ($)|\$118,301.54|\$108,515.66|\$117,783.33|\$118,246.79|
|Net profit ($)|\$18,301.54|\$8,515.66|\$17,783.33|\$18,246.79|

![picture](assets/strategy_tests/capital_allocation_performance.png)

## Machine learning direction

- Baseline: notebook 3 performance.
- New pipeline: GICS2 → standardized formation-window log returns → PCA retaining ≥80% variance → DBSCAN on variance-weighted stock loadings → Johansen.
- DBSCAN: min_samples = 2d; automatic eps from the sorted k-distance curve using a knee algorithm.
- Candidates: every unique pair within each cluster; exclude noise; allow overlapping pairs.
- Johansen: log prices, trace test, 1% significance, rank exactly one, det_order=0, BIC-selected lag order with at most 10 lagged differences.
- Execution: preserve the Johansen vector through a basket-capable interface; normalize gross weights to one and require opposite-sign coefficients for two-stock trades.
- Backtest: notebook 3’s full period, formation/trading windows, trading rules, zero costs, and capital allocation. Fit selection steps using formation data only.

### Basketsize= 2

| Selection specification |                                                   |
| ----------------------- | ------------------------------------------------- |
| grouping                | GICS2                                             |
| retained_variance       | 0.8                                               |
| min_samples_multiplier  | 2                                                 |
| loading                 | components.T * sqrt(explained_variance)           |
| eps_method              | maximum normalized chord distance; interior kn... |
| distance                | euclidean; min_samples-th neighbor including self |
| johansen_significance   | 0.01                                              |
| det_order               | 0                                                 |
| lag_selection           | BIC                                               |
| max_lagged_differences  | 10                                                |
| basket_size             | 2                                                 |

||Notebook 3: GICS4 / Pearson / EG|Notebook 13: GICS2 / PCA / DBSCAN / Johansen|
|---|---|---|
|Cumulative Return|0.183015|0.123673|
|Gross Cumulative Return|0.183015|0.123673|
|Annualized Return|0.016748|0.011590|
|Annualized Volatility|0.025060|0.022783|
|Annualized Risk-Free Return|0.024191|0.024191|
|Annualized Excess Return|-0.007444|-0.012602|
|Sharpe Ratio|-0.297041|-0.553108|
|Maximum Drawdown|0.050514|0.053519|
|Number of Trades|260.000000|4802.000000|
|Win Rate|0.615385|0.562266|
|Average P/L per Trade ($)|70.390554|2.575445|
|Average Return per Trade|0.003978|0.006384|
|Turnover (x)|76.063741|70.285480|
|Transaction Costs ($)|0.000000|0.000000|
|Costs / Initial Capital|0.000000|0.000000|

![picture](assets/strategy_tests/two_stock_basket_performance.png)

![picture](assets/strategy_tests/clustering_coverage.png)

![picture](assets/strategy_tests/dbscan_k_distance_curves.png)

## basketsize = 3

![picture](assets/strategy_tests/three_stock_basket_selection.png)

![picture](assets/strategy_tests/three_stock_basket_performance.png)

||Notebook3: original baseline|Notebook13: two stocks|Appendix: three stocks, available-data sensitivity|
|---|---|---|---|
|Cumulative Return|0.183015|0.123673|0.049391|
|Gross Cumulative Return|0.183015|0.123673|0.049391|
|Annualized Return|0.016748|0.011590|0.004776|
|Annualized Volatility|0.025060|0.022783|0.014117|
|Annualized Risk-Free Return|0.024191|0.024191|0.024191|
|Annualized Excess Return|-0.007444|-0.012602|-0.019416|
|Sharpe Ratio|-0.297041|-0.553108|-1.375316|
|Maximum Drawdown|0.050514|0.053519|0.036364|
|Number of Trades|260.000000|4802.000000|134566.000000|
|Win Rate|0.615385|0.562266|0.568398|
|Average P/L per Trade ($)|70.390554|2.575445|0.036704|
|Average Return per Trade|0.003978|0.006384|0.003572|
|Turnover (x)|76.063741|70.285480|75.668766|
|Transaction Costs ($)|0.000000|0.000000|0.000000|
|Costs / Initial Capital|0.000000|0.000000|0.000000|

| Strategy | Basket/window selections | Completed trades |
|---|---:|---:|
| EG baseline | 156 | 260 |
| Two-stock Johansen | 3,144 | 4,802 |
| Three-stock Johansen | 82,264 | 134,566 |

## Top 10 / Top 50 three-stock baskets, Johansen rank 1 or 2

1. Build candidates from formation data only.

2. Estimate mean-reversion speed. For `spread[t] = Σ wᵢ log(Pᵢ[t])`, fit `spread[t] = intercept + phi × spread[t−1] + error` on the formation window. When `0 < phi < 1`, half-life is `−log(2) / log(phi)` in trading sessions.

||Notebook3: EG baseline|Notebook13: two stocks|Notebook14: all three-stock rank1 (sensitivity)|Top10: rank1+rank2 (sensitivity)|Top50: rank1+rank2 (sensitivity)|
|---|---|---|---|---|---|
|Cumulative Return|0.183015|0.123673|0.049391|0.063298|-0.013097|
|Annualized Return|0.016748|0.011590|0.004776|0.006084|-0.001302|
|Annualized Volatility|0.025060|0.022783|0.014117|0.022768|0.022972|
|Annualized Risk-Free Return|0.024191|0.024191|0.024191|0.024191|0.024191|
|Sharpe Ratio|-0.297041|-0.553108|-1.375316|-0.795319|-1.109749|
|Maximum Drawdown|0.050514|0.053519|0.036364|0.094489|0.058720|
|Number of Trades|260.000000|4802.000000|134566.000000|453.000000|2159.000000|
|Turnover (x)|76.063741|70.285480|75.668766|92.503114|88.334117|

![picture](assets/strategy_tests/ranked_basket_performance.png)
