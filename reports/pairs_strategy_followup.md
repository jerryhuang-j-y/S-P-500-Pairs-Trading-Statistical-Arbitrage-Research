# Notebook 08_1 · One pairs book and SPY

**The best full-period candidate in the revised historical search earned 1.317 daily Treasury-excess Sharpe, 5.41% CAGR and 2.04% maximum drawdown on 153 completed pairs trades.** It held 10% SPY and assigned the remaining 90% to one pairs book whenever that book’s own preceding year of net trading returns was positive. Treasury yields were excluded from funding decisions.

The search compared constant funding, trailing trading profit and trailing trading volatility across 12 single-book configurations and five SPY weights. All 180 candidates kept notebook 07_04’s winning spread parameters. The baseline and the 27 standalone method comparisons retained their original results.

## Every method in the full-period portfolio

1. **Universe and reset dates.** At each January and July reset, use 18 months of membership-filtered, adjusted closing prices for historical S&P 500 constituents. Require a complete, positive, nonconstant formation history. Compare stocks in the same GICS industry group and trade the selected book for the next six months.
2. **Pair selection.** Require formation daily log-return correlation above 0.80. Fit both directions of the Engle–Granger regression on log prices, apply the 1% cointegration test, and keep the passing direction with the lowest p-value for each pair.
3. **Entry signal.** Freeze the hedge coefficient β and the formation mean and standard deviation of the spread, log(A) − β log(B). At a close with 3 ≤ |z| < 4, short the spread if z is positive or buy it if z is negative. The winning entry filter is the original formation screen.
4. **Industry budgets and hedge sizing.** Divide the funded pairs budget equally across represented industry groups, then equally among selected pairs in each group. At entry set gross-normalized leg weights to *d·(1, −β)/(1 + |β|)*, with *d* equal to +1 for a long spread and −1 for a short spread. Hold shares fixed until exit.
5. **Exits and one re-entry.** Signal a convergence exit at *d·z* ≥ −0.5 and an ordinary stop at *d·z* ≤ −4. After a stop, track the furthest excursion on the stopped side. Allow one same-direction re-entry after a 1σ retreat while the spread is still beyond the 0.5σ exit level. Place its protective stop 0.5σ beyond the recorded extreme. Signal orders fill at the next close. Liquidate open positions at the last close of the window.
6. **Pairs funding.** Continuously track the same fully funded pairs book on paper, including trading fees and any modeled borrow, with zero interest on its cash. At each reset, fund the real pairs book for six months if the preceding 252 completed sessions have positive mean daily net trading return. Otherwise reserve its entire budget in bills. Start fully funded until 252 observations are available and keep the paper book running during pauses.
7. **SPY allocation.** Set aside 10% for SPY at every reset. The other 90% goes to the pairs book or to bills under rule 6. SPY buys at the first close of each window and sells at the last close. Allocations drift with returns between resets.
8. **Cash and costs.** In the real portfolio, cash reserved for bills and pair accounts flat at the previous close earn the lagged three-month bill accrual. Active pair accounts earn zero interest. Base costs are 3 bp per dollar traded on each pairs leg and on SPY, with zero stock-borrow charge. Performance is measured against daily bill accrual.

## Where the starting rules came from

Notebook 07_04 evaluated 1,056 completed post-stop re-entry configurations in run `734dc00f6754140c8cc8` and ranked them on July 1, 2016–August 24, 2026 by **annualized net return divided by annualized volatility**, with a zero hurdle, 3 bp per dollar traded on each leg, and zero interest on idle capital. The first row earned 1.7137% annualized net return at 1.8442% volatility, a score of **0.929246**. The 2.5σ runner-up scored 0.927014. Notebook 08_1 retains the original 1.5σ diagnostic baseline (0.229 funded Sharpe) and all 27 standalone alternatives, including its separate 2.5σ test. [Grid configuration](../configs/reentry_grid_search.yaml) · [Notebook 07_04 ranking](../notebooks/07_04_post_stop_reentry_parameters.ipynb) · [Saved grid](../outputs/reentry_grid_search/734dc00f6754140c8cc8/grid_summary.csv)

The first row supplied **18 months of formation, six months of trading, within-industry log-return correlation above 0.8, a 1% Engle–Granger test, 3σ entry, 0.5σ exit, 4σ stop and one 1σ retreat re-entry**. Its original book had 172 round trips, including 54 re-entries, and 3.99% maximum drawdown. On daily Treasury-excess Sharpe, the original zero-interest return stream scored **−0.364**. Giving flat accounts the full bill accrual raised it to **0.631**, with 3.60% CAGR, before changing any trades or budgets. The funded replay reconciles all exit dates and the zero-interest replay reproduces every saved daily net return.

## Contributions on matched dates

The strongest standalone pairs book used volatility-balanced legs and industry budgets (0.956 full Sharpe). The best complete portfolio used the inherited EG hedge with industry budgets (0.878 standalone). On this same EG book, the trading-profit rule raised standalone Sharpe to 1.104. Adding 10% SPY brought it to 1.317. Keeping the same EG book and SPY weight always funded earned 1.175.

The trading-profit rule funded 17 of 21 windows. It paused in January 2024, resumed in July 2024, and paused again in July 2025 through the sample end. The rule skipped 19 of 172 paper round trips. In the last three years, 90% bills and 10% SPY earned 1.083 Sharpe versus 0.896 for the winner. The full-period gains therefore include a positive pairs contribution early and a small negative contribution late.

Across all 180 candidates, the strongest always-funded portfolio held the volatility-balanced, industry-balanced book and 10% SPY (1.181 full Sharpe). The strongest volatility-scaled portfolio held the same book and SPY weight (1.179). Volatility scaling targeted 3% annualized trading volatility, capped at full exposure. Both adaptive methods used only the preceding 252 daily returns of a zero-interest paper book. The full-period winner used only the trading-profit rule.

On the inherited pairs schedule, changing just the legs to equal dollars earned 0.827 full Sharpe. Applying just the recent-correlation filter reduced the inherited score from 0.631 to 0.572. The full set of component tests is available in the notebook. [All 12 pairs books](../outputs/pairs_strategy_experiments/single_books.csv)

Each table uses the same trading dates for all rows. Sharpe is annualized daily excess Sharpe, while CAGR and maximum drawdown restart at each period boundary. Funded round trips count on their closing dates. Across the full sample, pairs added 1.64 percentage points per year in mean return over bills plus the same SPY sleeve, with +2.42 points early and −0.23 points late. [Paired comparisons](../outputs/pairs_strategy_experiments/paired_comparisons.csv)

### Full period

| Portfolio | Excess Sharpe | CAGR | Max drawdown | Pairs round trips |
|---|---:|---:|---:|---:|
| Inherited pairs book | 0.631 | 3.60% | 3.14% | 172 |
| Best pairs alone · volatility hedge and industry budgets | 0.956 | 4.15% | 2.06% | 172 |
| Volatility hedge, industry budgets, trading-profit rule and 10% SPY | 1.254 | 5.30% | 2.05% | 153 |
| EG hedge and industry budgets | 0.878 | 4.10% | 2.81% | 172 |
| EG book with trading-profit rule | 1.104 | 4.28% | 2.34% | 153 |
| EG book with 10% SPY, always funded | 1.175 | 5.24% | 2.16% | 172 |
| **EG book with trading-profit rule and 10% SPY** | 1.317 | 5.41% | 2.04% | 153 |
| 90% bills and 10% SPY | 0.744 | 3.71% | 3.43% | 0 |

### Before August 25, 2023

| Portfolio | Excess Sharpe | CAGR | Max drawdown | Pairs round trips |
|---|---:|---:|---:|---:|
| Inherited pairs book | 1.128 | 3.65% | 3.03% | 135 |
| Best pairs alone · volatility hedge and industry budgets | 1.397 | 4.16% | 2.06% | 135 |
| Volatility hedge, industry budgets, trading-profit rule and 10% SPY | 1.393 | 5.04% | 2.05% | 135 |
| EG hedge and industry budgets | 1.390 | 4.27% | 2.34% | 135 |
| EG book with trading-profit rule | 1.390 | 4.27% | 2.34% | 135 |
| EG book with 10% SPY, always funded | 1.458 | 5.15% | 2.04% | 135 |
| **EG book with trading-profit rule and 10% SPY** | 1.458 | 5.15% | 2.04% | 135 |
| 90% bills and 10% SPY | 0.627 | 2.65% | 3.43% | 0 |

### August 25, 2023 onward

| Portfolio | Excess Sharpe | CAGR | Max drawdown | Pairs round trips |
|---|---:|---:|---:|---:|
| Inherited pairs book | -0.579 | 3.48% | 3.14% | 37 |
| Best pairs alone · volatility hedge and industry budgets | -0.272 | 4.13% | 1.80% | 37 |
| Volatility hedge, industry budgets, trading-profit rule and 10% SPY | 0.834 | 5.93% | 1.43% | 18 |
| EG hedge and industry budgets | -0.491 | 3.70% | 2.81% | 37 |
| EG book with trading-profit rule | -0.528 | 4.32% | 0.40% | 18 |
| EG book with 10% SPY, always funded | 0.410 | 5.48% | 2.16% | 37 |
| **EG book with trading-profit rule and 10% SPY** | 0.896 | 6.04% | 1.43% | 18 |
| 90% bills and 10% SPY | 1.083 | 6.29% | 1.43% | 0 |

## Pre-regime selections

The same EG-sized, industry-balanced book with 10% SPY led under both early definitions. It scored **1.458 before August 25, 2023** and **1.665 before August 25, 2022**. All three funding methods gave it full exposure throughout both early samples. The tie breaker selects constant funding. That version earned 0.410 after the three-year cutoff and 0.368 after the four-year cutoff.

## Financing and selection uncertainty

At 5 bp per dollar traded and 1% annual borrow, the winner earned 1.251 full and 0.858 late Sharpe. Also paying half the bill yield on cash reduced these to 0.822 and −0.364. Cash remuneration affects those returns even though the funding decision uses trading P&L alone.

The chronological selector earned 1.184 Sharpe from July 2019 onward, against 0.738 for the published 70/30 blend on the same dates. Against that blend, the historical winner’s full-period Sharpe gain was 0.526. The conditional paired block interval was +0.092 to +0.883, while the one-sided 95% lower bound adjusted for the 180-candidate search was −0.386. Prior grid selection, historical universe coverage and assumed simultaneous closing fills also limit forward inference. [Executed Notebook 08_1](../notebooks/08_1_combined_strategy_search.ipynb) · [All matched results](../outputs/pairs_strategy_experiments/performance_layers.csv)
