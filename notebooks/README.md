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
- [05_4 · Cluster confirmation for Engle–Granger pairs](05_4_cluster_confirmation.ipynb)
- [05_5 · Overlap in ranked three-stock baskets](05_5_basket_overlap.ipynb)

## 06 Strategy experiments

Each family starts from [Baseline 2](02_3_baseline_2.ipynb), tests one change at a time and ends with a common comparison. The [replay engine](../src/pairs_strategy_experiments.py) charges 3 bp per traded dollar and credits idle cash with lagged Treasury interest. [Section 06 tables](../src/section6.py) use annualized mean daily excess return divided by annualized excess volatility, as in 08_1. The late sample starts on August 25, 2023. Baseline 2 earns 0.188 by this measure and 0.180 by the compounded-return convention in 02_3.

- [06_01 · Market regime](06_01_market_regime.ipynb)
- [06_02 · Hedge ratios](06_02_hedge_ratios.ipynb)
- [06_03 · Entry signal filtering](06_03_entry_signal_filtering.ipynb), including the 20% stock volatility test inspired by [04_3](04_3_monthly_market_conditions.ipynb)
- [06_04 · Exit signals](06_04_exit_signals.ipynb)
- [06_05 · Pair budgets](06_05_pair_budgets.ipynb)
- [06_06 · Pairs with SPY](06_06_pairs_with_spy.ipynb)
- [06_07 · Post-stop re-entry](06_07_post_stop_reentry.ipynb)
- [06_08 · Execution timing](06_08_execution_timing.ipynb)

## 07 Strategy investigations

The six Baseline 2 comparisons open with a snapshot of the corresponding experiment. Each investigation can reconstruct its own inputs from the project data. The historical re-entry grid uses its original funding assumptions.

- [07_01 · Equal-dollar sizing](07_01_equal_dollar_sizing.ipynb) → [06_02](06_02_hedge_ratios.ipynb)
- [07_02 · Equal industry budgets](07_02_equal_industry_budgets.ipynb) → [06_05](06_05_pair_budgets.ipynb)
- [07_03 · Repeated-stock discount](07_03_repeated_stock_discount.ipynb) → [06_05](06_05_pair_budgets.ipynb)
- [07_04 · Post-stop re-entry · Parameter sensitivity](07_04_post_stop_reentry_parameters.ipynb) → [06_07](06_07_post_stop_reentry.ipynb)
- [07_05 · Post-stop re-entry · Idle cash interest](07_05_post_stop_reentry_idle_interest.ipynb) → [06_07](06_07_post_stop_reentry.ipynb)
- [07_06 · Post-stop re-entry · Spread recovery](07_06_post_stop_reentry_recovery.ipynb) → [06_07](06_07_post_stop_reentry.ipynb)
- [07_07 · Volatility-balanced hedging](07_07_volatility_balanced_hedge.ipynb) → [06_02](06_02_hedge_ratios.ipynb)
- [07_08 · Entry signal filtering](07_08_entry_signal_filter.ipynb) → [06_03](06_03_entry_signal_filtering.ipynb)
- [07_09 · Stalled-trade exit](07_09_stalled_exit.ipynb) → [06_04](06_04_exit_signals.ipynb)

## 08 Combined strategy search

- [08_1 · Combined strategy search](08_1_combined_strategy_search.ipynb)
