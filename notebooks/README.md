# Notebook reading order

Run notebooks from the project root or the notebooks directory. The active studies use one continuous rolling evaluation from July 2016 through August 24, 2026. Earlier research in other sections can use different historical conventions.

## 01 Data preparation

- [01_1 · Download prices](01_1_download_prices.ipynb)
- [01_2 · Membership and price coverage](01_2_membership_and_price_coverage.ipynb)
- [01_3 · Stock split checks](01_3_stock_split_checks.ipynb)
- [01_4 · GICS classifications](01_4_gics_classifications.ipynb)
- [01_5 · Price time series](01_5_price_time_series.ipynb)

## 02 Rolling baseline

- [02_1 · Engle–Granger walkthrough](02_1_engle_granger_walkthrough.ipynb)
- [02_2 · Full-period grid search](02_2_full_period_grid_search.ipynb)
- [02_3 · Baseline 2](02_3_baseline_2.ipynb)

## 03 Market conditions and attribution

- [03_1 · Identifying regime breakpoints](03_1_break_day_determine.ipynb)
- [03_2 · Market regime performance](03_2_market_regime_performance.ipynb)
- [03_3 · Monthly market conditions](03_3_monthly_market_conditions.ipynb)
- [03_4 · Pair selection funnel](03_4_pair_selection_funnel.ipynb)
- [03_5 · Representative trade case studies](03_5_case_study_representative_trades.ipynb)
- [03_6 · Divergence attribution](03_6_divergence_attribution.ipynb)

## 04 Portfolio diagnostics

- [04_1 · Portfolio and trade history](04_1_portfolio_and_trade_history.ipynb)
- [04_2 · Sector performance](04_2_sector_performance.ipynb)
- [04_3 · Trade spread diagnostics](04_3_trade_spread_diagnostics.ipynb)
- [04_4 · Factor exposures](04_4_factor_exposures.ipynb)

## 05 Basket selection

- [05_1 · PCA, DBSCAN and Johansen pairs](05_1_pca_dbscan_johansen_pairs.ipynb)
- [05_2 · Three-stock baskets](05_2_three_stock_baskets.ipynb)
- [05_3 · Ranked Johansen baskets](05_3_ranked_johansen_baskets.ipynb)

## 06 Strategy experiments

Start with [Baseline 2](02_3_baseline_2.ipynb). Each study can run independently of the other Section 06 notebooks. Read **Experiment** for the rule and comparison, then **Investigation** for evidence about the result.

The notebook cells call [study functions](../src/studies/) and shared modules in `src/`. Each calculation and chart has its own cell. For example, in 06_01 you can reuse the bootstrap draws to calculate intervals or rerun the histogram without repeating the resampling.

The control pays 3 bp per leg per fill and credits idle cash with lagged Treasury interest. Adjusted Sharpe divides the difference between annualized compounded portfolio and Treasury returns by annualized portfolio volatility. Historical grid studies explicitly identify their original assumptions.


### Core adjustments

- [06_01 · Does equal-dollar sizing improve Baseline 2?](06_01_equal_dollar_hedge.ipynb)
- [06_02 · Does inverse volatility improve pair allocation?](06_02_inverse_volatility.ipynb)
- [06_03 · Does an equal budget per industry improve performance?](06_03_industry_balance.ipynb)
- [06_04 · Does discounting pairs with repeated stocks improve performance?](06_04_repeated_stock_discount.ipynb)
- [06_05 · Does allowing one re-entry after a stop improve performance?](06_05_post_stop_reentry.ipynb)
- [06_06 · Does a 20% stock volatility filter improve performance?](06_06_stock_volatility_filter.ipynb)
- [06_07 · Does recent correlation improve entry decisions?](06_07_short_term_correlation.ipynb)

### Additional portfolio and signal rules

- [06_08 · Does a 10% cap on each pair improve performance?](06_08_pair_cap.ipynb)
- [06_09 · Does a 20-session half-life filter improve performance?](06_09_half_life_filter.ipynb)
- [06_10 · Does execution at the next open improve returns?](06_10_next_open_execution.ipynb)
- [06_11 · Does an adaptive Kalman hedge improve performance?](06_11_kalman_hedges.ipynb)
- [06_12 · Does a trailing quarter improve spread signals?](06_12_rolling_spread.ipynb)
- [06_13 · How much does idle interest contribute?](06_13_idle_cash_interest.ipynb)
- [06_14 · Do different share classes of one issuer revert reliably?](06_14_share_classes.ipynb)

### Historical re-entry grid

- [06_15 · How sensitive is the historical re-entry ranking to parameter choices?](06_15_reentry_grid.ipynb)
- [06_16 · How sensitive is the historical re-entry winner to idle interest?](06_16_reentry_cash_interest.ipynb)

### Stop and activity diagnostics

- [06_17 · How often do stopped spreads recover before the window ends?](06_17_stop_recovery.ipynb)
- [06_18 · How many selected pairs actually trade?](06_18_pair_activity.ipynb)

### Selection and sensitivity studies

- [06_19 · Does cluster confirmation improve Engle–Granger selection?](06_19_cluster_confirmation.ipynb)
- [06_20 · Does avoiding repeated stocks improve ranked three-stock baskets?](06_20_basket_overlap.ipynb)
- [06_21 · Does the volatility screen still help with re-entry?](06_21_reentry_volatility_filter.ipynb)

### Where the earlier studies went

| Former notebook | Current studies |
| --- | --- |
| 6.1 and 6.2 | 06_10 execution and 06_11 Kalman hedges |
| 6.3 | 06_02 inverse volatility, 06_03 industry balance, 06_04 repeated stocks, 06_08 cap, 06_09 half-life and 06_18 activity |
| 6.4 | 06_05 re-entry and 06_17 recovery |
| 6.5 and 6.6 | 06_15 grid execution and matched ranking |
| 6.7 | 06_12 rolling spread, 06_13 interest, 06_14 share classes and 06_16 historical funding |
| 6.8 | 06_06 signal timing and 06_21 re-entry sensitivity |
| 6.9 | Matched comparisons in the corresponding rule notebooks, plus 06_19 clustering and 06_20 basket overlap |
| 6.10 | 06_01 equal-dollar hedge |

06_07 adds a 21-session correlation screen. The core comparisons use Baseline 2. The [original notebooks](archive/section06/) preserve historical outputs, including combined experiments and previous financing assumptions. They are snapshots outside the active sequence.

The [replay engine](../src/experiment_replay.py) handles gate timing, cash, costs and fills. [Experiment metrics](../src/experiment_metrics.py) supply the performance tables, sensitivity comparisons and paired block resampling. [Allocation analysis](../src/allocation_analysis.py) reconciles portfolio weights and attributes performance. The historical grid and basket studies read local saved results from Sections 05 and 06. 06_15 opens the completed grid by default.

## 07 Portfolio allocation

- [07_1 · Pairs, SPY and factor portfolios](07_1_pairs_spy_and_factor_portfolios.ipynb)
- [07_2 · Dynamic pairs and SPY allocation](07_2_dynamic_pairs_spy_allocation.ipynb)

## 08 Combined strategy search

- [08_1 · Combined strategy search](08_1_combined_strategy_search.ipynb)
