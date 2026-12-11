# Notebook reading order

Follow the sections in filename order. The last column gives the former notebook number used in dated research notes, saved figures and result labels. Generated runs live under `outputs/` and are local to a checkout.

## 01 · Prepare and check the data

Start with historical index membership and adjusted prices. Coverage checks, split reviews and the industry map define the inputs to pair selection.

| Notebook | Research step | Former number |
| --- | --- | --- |
| [01_1](01_1_download_prices.ipynb) | Download historical constituents and prices | 01 |
| [01_2](01_2_membership_and_price_coverage.ipynb) | Check membership periods and price coverage | 02_1 |
| [01_3](01_3_stock_split_checks.ipynb) | Check adjusted prices around stock splits | 02_2 |
| [01_4](01_4_gics_classifications.ipynb) | Build the GICS classification table | 02_3 |
| [01_5](01_5_price_time_series.ipynb) | Inspect individual price histories | 02_4 |

## 02 · Build and select the Engle–Granger baseline

Follow a bank pair from its formation window to its stop-loss fill. Then compare the original training configurations and replay the selected parameters over the full history. The full-period grid is optional.

| Notebook | Research step | Former number |
| --- | --- | --- |
| [02_1](02_1_engle_granger_walkthrough.ipynb) | Build a rolling Engle–Granger trade | Archive 03 |
| [02_2](02_2_training_grid_search.ipynb) | Select parameters on the training period | Archive 04 |
| [02_3](02_3_frozen_baseline_backtest.ipynb) | Run the frozen zero-cost baseline | 03 |
| [02_4](02_4_optional_full_period_grid.ipynb) | Optional full-period parameter search | 04 |

## 03 · Investigate baseline performance

Start with the portfolio equity and trade ledger. Use the sector, spread and factor studies to locate gains, losses and common exposures. All four read the saved baseline from 02_3.

| Notebook | Research step | Former number |
| --- | --- | --- |
| [03_1](03_1_portfolio_and_trade_history.ipynb) | Attribute returns to trades, pairs and stocks | 06 |
| [03_2](03_2_sector_performance.ipynb) | Compare performance across sectors | 05 |
| [03_3](03_3_trade_spread_diagnostics.ipynb) | Inspect the spread around each trade | 07 |
| [03_4](03_4_factor_exposures.ipynb) | Measure market and factor exposures | 10 |

## 04 · Try unsupervised selection

PCA and DBSCAN group stocks by their return patterns. Johansen tests identify tradable spreads within those clusters. The two-stock experiment had a lower zero-cost Sharpe than the Engle–Granger baseline. Missing prices blocked the strict three-stock run, so the basket comparisons also show available-data sensitivities. Read these notebooks in order because the basket studies reuse the saved clusters.

| Notebook | Research step | Former number |
| --- | --- | --- |
| [04_1](04_1_pca_dbscan_johansen_pairs.ipynb) | Select two-stock pairs with PCA, DBSCAN and Johansen | 13 |
| [04_2](04_2_three_stock_baskets.ipynb) | Extend the clusters to three-stock baskets | 14 |
| [04_3](04_3_ranked_johansen_baskets.ipynb) | Rank baskets by estimated half-life | 15 |

## 05 · Test ways to improve the baseline

Return to the Engle–Granger pairs and vary execution, hedge ratios, capital allocation and stop handling. The re-entry grid introduces trading fees. Its results feed the after-cost studies and the matched comparison of the proposed changes.

| Notebook | Research step | Former number |
| --- | --- | --- |
| [05_1](05_1_next_open_execution.ipynb) | Move execution to the next open | 08 |
| [05_2](05_2_kalman_hedges.ipynb) | Update the hedge with a Kalman filter | 09 |
| [05_3](05_3_pair_capital_allocation.ipynb) | Change pair sizing and eligibility | 12 |
| [05_4](05_4_stop_recovery_and_reentry.ipynb) | Trace stopped trades and test re-entry signals | 11 |
| [05_5](05_5_post_stop_reentry_grid.ipynb) | Search post-stop re-entry rules | 16 |
| [05_6](05_6_reentry_grid_results.ipynb) | Compare the re-entry grid on matched settings | 17 |
| [05_7](05_7_pairs_after_costs.ipynb) | Test cash interest and alternative signals after costs | 18 |
| [05_8](05_8_why_pairs_weakened.ipynb) | Investigate the decline in convergence profits | 19 |
| [05_9](05_9_experiment_attribution.ipynb) | Isolate the contribution of each strategy change | 21 |

## 06 · Allocate between pairs, SPY and other assets

Combine the after-cost pairs sleeve from 05_7 with SPY, cash and factor portfolios. Then compare monthly changes in exposure with fixed weights on the same trading sessions.

| Notebook | Research step | Former number |
| --- | --- | --- |
| [06_1](06_1_pairs_spy_and_factor_portfolios.ipynb) | Compare pairs, SPY and factor allocations | 20 |
| [06_2](06_2_dynamic_pairs_spy_allocation.ipynb) | Compare monthly allocation rules with fixed weights | 24 |

## 07 · Search the combined strategies

Start from the first-ranked re-entry rule in 05_6. Compare 12 pairs books, three funding policies and five SPY weights. The final notebook attributes the result to the trading book, cash funding and market exposure, and measures uncertainty from searching 180 historical portfolios.

| Notebook | Research step | Former number |
| --- | --- | --- |
| [07_1](07_1_combined_strategy_search.ipynb) | Combine pairs rules, funding and SPY in one search | 22 |

## 08 · Investigate hedge sizing trade by trade

Follow 275 matched EG round trips through five sizing rules. Each notebook checks a proposed mechanism against individual fills, measures how often it recurred, and reconciles the trade evidence with the funded portfolio. The final notebook also evaluates the five Sharpe gains together.

| Notebook | Question |
| --- | --- |
| [08_1 · Equal dollars](08_1_equal_dollars.ipynb) | When did removing EG's net-long or net-short position help? |
| [08_2 · Halfway shrink](08_2_halfway_shrink.ipynb) | Did a more accurate hedge estimate explain the gains? |
| [08_3 · Volatility balance](08_3_volatility_balance.ipynb) | Did the legs actually contribute more similar dollar swings during a trade? |
| [08_4 · Market-beta balance](08_4_market_beta_balance.ipynb) | Did hedging formation market betas reduce realized market exposure? |
| [08_5 · Kalman hedge](08_5_kalman_hedge.ipynb) | Did updating the entry hedge add value beyond a simple change in exposure? |

### Economic follow-up to 05_8

[08_5 · Regime economics](08_5_regime_economics.ipynb) measures how much the largest trades drove the post-2022 decline and traces specific long and short legs against company filings and market events. The [research note](../reports/pairs_regime_economic_sources.md) provides the macro timeline and supporting literature.

## Historical notebooks

The archive preserves the original training experiments and their saved outputs. The worked example and training grid in section 02 are the shorter reading path.

- Original implementation and accounting checks · [zero-cost](archive/03_pair_selection_first_result_zero_cost.ipynb) and [5 bp](archive/03_pair_selection_first_result.ipynb)
- Original training grid · [zero-cost](archive/04_joint_parameter_grid_search_zero_cost.ipynb) and [5 bp](archive/04_joint_parameter_grid_search.ipynb)
- [Order netting in the earlier two-book portfolio](archive/23_portfolio_order_netting.ipynb) · Former notebook 23 retains its executed results. Re-running it requires revision `c681bbcd` and its associated output files.
