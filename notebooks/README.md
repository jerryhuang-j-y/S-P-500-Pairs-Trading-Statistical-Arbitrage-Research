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

## 03 Portfolio diagnostics

- [03_1 · Portfolio and trade history](03_1_portfolio_and_trade_history.ipynb)
- [03_2 · Sector performance](03_2_sector_performance.ipynb)
- [03_3 · Trade spread diagnostics](03_3_trade_spread_diagnostics.ipynb)
- [03_4 · Factor exposures](03_4_factor_exposures.ipynb)
- [03_5 · Idle Cash Interest Attribution](03_5_idle_cash_interest_attribution.ipynb)
- [03_6 · How many selected pairs actually trade?](03_6_pair_activity.ipynb)

## 04 Market conditions and attribution

- [04_1 · Identifying regime breakpoints](04_1_break_day_determine.ipynb)
- [04_2 · Market regime performance](04_2_market_regime_performance.ipynb)
- [04_3 · Monthly market conditions](04_3_monthly_market_conditions.ipynb)
- [04_4 · Pair selection funnel](04_4_pair_selection_funnel.ipynb)
- [04_5 · Representative trade case studies](04_5_case_study_representative_trades.ipynb)
- [04_6 · Divergence attribution](04_6_divergence_attribution.ipynb)

## 05 Basket selection

- [05_1 · PCA, DBSCAN and Johansen pairs](05_1_pca_dbscan_johansen_pairs.ipynb)
- [05_2 · Three-stock baskets](05_2_three_stock_baskets.ipynb)
- [05_3 · Ranked Johansen baskets](05_3_ranked_johansen_baskets.ipynb)

## 06 Strategy experiments

Start with [Baseline 2](02_3_baseline_2.ipynb). Section 06 compares trading rules and portfolio choices. Section 07 examines the evidence behind individual adjustments. Each investigation links to its experiment. The three re-entry studies all refer to 06_05.

The control pays 3 bp per leg per fill and credits idle cash with lagged Treasury interest. Adjusted Sharpe divides the difference between annualized compounded portfolio and Treasury returns by annualized portfolio volatility. Historical grid studies explicitly identify their original assumptions.

- [06_01 · Does equal-dollar sizing improve Baseline 2?](06_01_equal_dollar_hedge.ipynb)
- [06_02 · Does inverse volatility improve pair allocation?](06_02_inverse_volatility.ipynb)
- [06_03 · Does an equal budget per industry improve performance?](06_03_industry_balance.ipynb)
- [06_04 · Does discounting pairs with repeated stocks improve performance?](06_04_repeated_stock_discount.ipynb)
- [06_05 · Does allowing one re-entry after a stop improve performance?](06_05_post_stop_reentry.ipynb)
- [06_06 · Does a 20% stock volatility filter improve performance?](06_06_stock_volatility_filter.ipynb)
- [06_07 · Does recent correlation improve entry decisions?](06_07_short_term_correlation.ipynb)
- [06_08 · Does a 10% cap on each pair improve performance?](06_08_pair_cap.ipynb)
- [06_09 · Does a 20-session half-life filter improve performance?](06_09_half_life_filter.ipynb)
- [06_10 · Does execution at the next open improve returns?](06_10_next_open_execution.ipynb)
- [06_11 · Does an adaptive Kalman hedge improve performance?](06_11_kalman_hedges.ipynb)
- [06_12 · Does a trailing quarter improve spread signals?](06_12_rolling_spread.ipynb)
- [06_13 · Does cluster confirmation improve Engle–Granger selection?](06_13_cluster_confirmation.ipynb)
- [06_14 · Does avoiding repeated stocks improve ranked three-stock baskets?](06_14_basket_overlap.ipynb)
- [06_15 · Does the volatility screen still help with re-entry?](06_15_reentry_volatility_filter.ipynb)
- [06_16 · Does balancing formation volatility reduce single-stock risk?](06_16_volatility_balanced_hedge.ipynb)
- [06_17 · Has the spread started to turn?](06_17_entry_signal_filter.ipynb)
- [06_18 · Does checking for stalled trades from the tenth close improve Baseline 2?](06_18_stalled_exit.ipynb)
- [06_19 · Pairs, SPY and factor portfolios](06_19_pairs_spy_and_factor_portfolios.ipynb)

## 07 Strategy investigations

The six Baseline 2 comparisons open with a snapshot of the corresponding experiment. Each investigation can reconstruct its own inputs from the project data. The historical re-entry grid uses its original funding assumptions.

- [07_01 · Equal-dollar sizing](07_01_equal_dollar_sizing.ipynb) → [06_01](06_01_equal_dollar_hedge.ipynb)
- [07_02 · Equal industry budgets](07_02_equal_industry_budgets.ipynb) → [06_03](06_03_industry_balance.ipynb)
- [07_03 · Repeated-stock discount](07_03_repeated_stock_discount.ipynb) → [06_04](06_04_repeated_stock_discount.ipynb)
- [07_04 · Post-stop re-entry · Parameter sensitivity](07_04_post_stop_reentry_parameters.ipynb) → [06_05](06_05_post_stop_reentry.ipynb)
- [07_05 · Post-stop re-entry · Idle cash interest](07_05_post_stop_reentry_idle_interest.ipynb) → [06_05](06_05_post_stop_reentry.ipynb)
- [07_06 · Post-stop re-entry · Spread recovery](07_06_post_stop_reentry_recovery.ipynb) → [06_05](06_05_post_stop_reentry.ipynb)
- [07_07 · Volatility-balanced hedging](07_07_volatility_balanced_hedge.ipynb) → [06_16](06_16_volatility_balanced_hedge.ipynb)
- [07_08 · Entry signal filtering](07_08_entry_signal_filter.ipynb) → [06_17](06_17_entry_signal_filter.ipynb)
- [07_09 · Stalled-trade exit](07_09_stalled_exit.ipynb) → [06_18](06_18_stalled_exit.ipynb)

### Where the earlier studies went

| Former notebook | Current studies |
| --- | --- |
| 6.1 and 6.2 | 06_10 execution and 06_11 Kalman hedges |
| 6.3 | 06_02 inverse volatility, 06_03 industry balance, 06_04 repeated stocks, 06_08 cap, 06_09 half-life and 03_6 activity |
| 6.4 | 06_05 re-entry and 07_06 recovery |
| 6.5 and 6.6 | 07_04 grid execution and matched ranking |
| 6.7 | 06_12 rolling spread, 03_5 interest, 07_05 historical funding |
| 6.8 | 06_06 signal timing and 06_15 re-entry sensitivity |
| 6.9 | Matched comparisons in the corresponding rule notebooks, plus 06_13 clustering and 06_14 basket overlap |
| 6.10 | 06_01 and 07_01 equal-dollar sizing |

06_07 adds a 21-session correlation screen. The core comparisons use Baseline 2. The [original notebooks](archive/section06/) preserve historical outputs, including combined experiments and previous financing assumptions. They are snapshots outside the active sequence.

The [replay engine](../src/experiment_replay.py) handles gate timing, cash, costs and fills. [Experiment metrics](../src/experiment_metrics.py) supply the performance tables, sensitivity comparisons and paired block resampling. [Allocation analysis](../src/allocation_analysis.py) reconciles portfolio weights and attributes performance. The historical grid and basket studies read local saved results from Sections 05 and 07. 07_04 opens the completed grid by default.

## 08 Combined strategy search

- [08_1 · Combined strategy search](08_1_combined_strategy_search.ipynb)
