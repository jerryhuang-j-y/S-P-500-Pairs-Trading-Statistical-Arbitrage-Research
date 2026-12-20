# Experiments on Improving Alpha

## Post-stop re-entry grid search

The trading cost is *3 bps per leg*. This is a realistic estimate as SP 500 stocks have the highest liquidity and lowest trading cost. Sensitivity test on trading cost is conducted on the final portfolio.

Grid search time scope: full dataset.

Grid Search Parameters:

```
formation_months: [6, 12, 18]
trading_months: [3, 6, 12]
correlation_threshold: [0.8, 0.7]
eg_significance: [0.01]
entry_z: [1.5, 2.0, 2.5, 3.0]
exit_z: [0.0, 0.5]
stop_z: [3.0, 4.0, 5.0]
reentry_method: [retreat_1, retreat_0.5, quadratic]
```

The reentry methods is selected based on the results of the previous investigation. On the specific parameter configuration, cross inward through 4σ generate an extra 4.28% of P&L; retreat 1σ from extreme generates 6.43%; fitted slope turns inward generate 5.69%. We select the latter two. Cross inward through 4σ should be a subset of retreat from extreme. We add another hyperparameter option of retreat_0.5. In this grid search, the full interaction of other parameters with the reentry method is examined.

Since all strategy's return is less than the treasury yield, we use the matrix Return / Volatility to select the top performing configurations.

![](assets/alpha/reentry_grid_results.png)

Top pairs are clustered on the same formation_months, trading_months, correlation_threshold, eg_significance, and exit_z. The entry z scores are mostly 3.0, with some 2.5. The stop loss z score is 4.0 or 5.0. The best method is predominantly 1std retreat, while quadratic also has similar performance.

The coefficient setting is consistent with the baseline model. The result of 1std retreat similar to quadratic is consistent with the similar return when examined individually. The 1std retreat is preferred due to the simplicity and more stable performance.

![](assets/alpha/reentry_return_volatility_boxplots.png)

When considering the overall performance of the three re-entry strategies, they perform similarly.

![](assets/alpha/reentry_performance_by_method.png)

## Pairs with idle cash generating interests

An uninvested pair allocation may be able to earn interest. In the current strategy, the mean opening equity in flat sleeves is **44.1%**.

|                         | CAGR % | Treasury % | Vol % | Project Sharpe | Daily excess Sharpe | Max drawdown % |
| ----------------------- | ------ | ---------- | ----- | -------------- | ------------------- | -------------- |
| Grid winner, no sweep   | 2.059  | 2.419      | 3.091 | -0.117         | -0.098              | 7.357          |
| Grid winner, half yield | 2.577  | 2.419      | 3.090 | 0.051          | 0.065               | 5.074          |
| Grid winner, full yield | 3.098  | 2.419      | 3.090 | 0.220          | 0.229               | 4.500          |

With full treasury yield on flat account, the Sharpe is positive 0.22.

![](assets/alpha/cash_sweep_excess_wealth.png)

The times series graph suggests the strategy works well from 2020 to the end of 2022. It then underperform the treasury consistently.

|                         | Before last three years split | Last three years | All dates |
| ----------------------- | ----------------------------- | ---------------- | --------- |
| Grid winner, no sweep   | 0.491                         | -1.537           | -0.098    |
| Grid winner, half yield | 0.604                         | -1.247           | 0.065     |
| Grid winner, full yield | 0.716                         | -0.956           | 0.229     |

## Investigate on the change of market regime

![](assets/alpha/annual_returns_with_cash_interest.png)

![](assets/alpha/trading_and_treasury_returns.png)

### 1. The spread stopped reliably moving back after entering

|Period|Annualized gross trading return|Sharpe after fees, cash interest, and Treasury benchmark|
|---|---|---|
|2020–2022|+7.45%|+1.71|
|Rest of the pre-split period|+0.27%|−0.47|
|Aug 25, 2023 onward|−0.01%|−0.96|

For individual pairs:

| Entry period      | Qualifying fills | Average gross pair return over the next 20 sessions |
| ----------------- | ---------------- | --------------------------------------------------- |
| 2020–2022         | 95               | +0.90%                                              |
| Other early dates | 113              | −0.01%                                              |
| Late period       | 46               | −0.19%                                              |

During 2020–2022, the strategy entered larger dislocations and, on average, the two prices subsequently converged. The estimated gain available if the spread fully returned to its formation mean averaged about 4.21% of gross pair capital at those fills, versus 2.72% late. More importantly, even the smaller late opportunities tended to move against the position over the next 20 sessions.

### 2. Successful reversions paid less, and more positions ran out of time

Across the full early period, 103 of 224 trades reached a mean-reversion exit, about 46%. Late, only 16 of 51 did, about 31%. Average holding time rose from 38 to 45 sessions, while the overall trade win rate fell from 61% to 49%.

|                      | Early         | Late        |
| -------------------- | ------------- | ----------- |
| Mean Reversion Rate  | 46% (103/224) | 31% (16/51) |
| Average Holding Time | 38 sessions   | 45 sessions |
| Overall win rate     | 61%           | 49%         |

I also attributed each day’s actual portfolio P&L to the trade that generated it:

| Eventual exit reason                 | Early contribution per year | Late contribution per year |
| ------------------------------------ | --------------------------- | -------------------------- |
| Mean-reversion exit                  | +5.34 percentage points     | +2.81 percentage points    |
| Forced exit at end of trading window | +0.16                       | −0.73                      |
| Ordinary stop-loss                   | −2.31                       | −1.98                      |
| Stop after re-entry                  | −0.15                       | −0.31                      |

### 3. The selection screen supplied fewer opportunities

The average eligible universe grew from about 399 to 457 stocks. Yet the number of within-industry pairs clearing 0.8 correlation threshold fell from 255 to 178, and the average number ultimately selected fell from 8.7 to 5.1. Banks and real estate investment trusts together grew from 23% to 60% of active capital-days.

Some earlier sources of profit disappeared entirely. Transportation pairs contributed 2.16 portfolio percentage points per year during 2020–2022 and had no late trading contribution. But changing industries explains only part of the deterioration.

**GICS2**

| Era                                          | 2020–22 | 2023- | before 2020 |
| -------------------------------------------- | ------- | ----- | ----------- |
| Industry Group                               |         |       |             |
| Transportation                               | 2.16    | 0.00  | -0.36       |
| Financial Services                           | 1.55    | 0.28  | 0.09        |
| Utilities                                    | 1.00    | 0.17  | -0.34       |
| Equity Real Estate Investment Trusts (REITs) | 0.54    | -0.24 | 0.03        |
| Energy                                       | 0.52    | -0.09 | 0.00        |
| Consumer Services                            | 0.37    | 0.00  | 0.31        |
| Banks                                        | 0.29    | -0.14 | 0.04        |
| Semiconductors & Semiconductor Equipment     | 0.27    | 0.00  | 0.00        |
| Insurance                                    | 0.27    | 0.00  | 0.00        |
| Capital Goods                                | 0.15    | 0.00  | -0.09       |
| Food, Beverage & Tobacco                     | 0.14    | 0.00  | 0.00        |
| Consumer Durables & Apparel                  | 0.14    | 0.00  | -0.11       |
| Media & Entertainment                        | 0.00    | -0.05 | 0.07        |
| Commercial  & Professional Services          | -0.03   | -0.13 | 0.00        |
| Materials                                    | -0.15   | 0.00  | 0.40        |

### 4. Higher Treasury yields explain about a third of the decline

The full-sweep portfolio lost 5.15 points of annual excess return between periods. Gross trading explains 3.29 points. The higher net Treasury hurdle explains 1.90 points,

## Experiment: allowed the strategy to trade only if its preceding n sessions of simulated excess returns were positive

At each six-month window start, allocate to the strategy only if its shadow portfolio had positive mean excess return over the preceding 6/ 12/ 18/ 24 months. Otherwise hold Treasury bills for that window.

| Gate lookback | Trading time | Total CAGR | Sharpe | Late excess Sharpe |
| ------------- | -----------: | ---------: | -----: | -----------------: |
| Always trade  |       100.0% |      3.53% |  0.220 |             −0.956 |
| 6 months      |        59.1% |      3.94% |  0.432 |             −0.978 |
| 12 months     |        59.0% |      4.20% |  0.533 |             −0.212 |
| 18 months     |        59.0% |      4.20% |  0.533 |             −0.212 |
| 24 months     |        71.9% |      4.55% |  0.580 |             −0.262 |

Those rows give the 95% bootstrap intervals for the original 12-month gate. The notebook resampled 63-trading-day blocks 3,000 times and recalculated the results each time.

|       | Gate Sharpe | Gate Sharpe - always trade |
| ----- | ----------- | -------------------------- |
| 2.5%  | -0.105      | -0.163                     |
| 97.5% | 1.168       | 0.645                      |

### Other funding rules

1. Prior-volatility scaling - Use the paper strategy’s trailing 252-session annualized volatility. If it exceeds 3%, fund only 3%/estimated volatility of the pairs budget. For example, at 4% estimated volatility, fund 75% of the budget.\
   Economic hypothesis: If elevated volatility persists, reducing exposure can limit drawdowns. The rule responds to how much returns fluctuate, so a quiet book can stay fully funded even while it trails bills.

| Funding rule                      | Full Sharpe | Early Sharpe | Late Sharpe |  CAGR | Max drawdown |
| --------------------------------- | ----------: | -----------: | ----------: | ----: | -----------: |
| Original baseline · always funded |       0.229 |        0.716 |      −0.956 | 3.10% |        4.50% |
| Prior-return gate (6 month)       |       0.432 |        0.531 |      −0.212 | 3.44% |        4.50% |
| Prior-volatility scaling          |       0.256 |        0.799 |      −0.984 | 3.13% |        3.83% |

## Alternative Hedge Ratio Specification

Baseline model estimate the hedge ratio through ordinary least squares (OLS) with an intercept, fitted to the two stocks’ log prices during the formation window. For the regression of stock A on stock B:

$$
\log P_{A,t}=\alpha+\beta_{\rm EG}\log P_{B,t}+\varepsilon_t,
$$

$$
\hat\beta_{\rm EG}=
\frac{\operatorname{Cov}(\log P_A,\log P_B)}
{\operatorname{Var}(\log P_B)}.
$$

The fitted spread is:

$$
s=log P_{A}-βlog P_{B}.
$$

For small price moves:

$$
ds = \frac{dP_{A}}{P_{A}} - \frac{dP_{B}}{P_{B}}
$$

So to size the leg, go long the spread $D$ dollars in A, short $\beta D$ dollars of B. At entry, the share quantities are,

$$
q_{A} = \frac{D}{P_{A}}, q_{B} = - \frac{\beta D}{P_{B}}
$$

The P&L for a small move is then

$$
d\text{P\&L}
=q_A\,dP_A+q_B\,dP_B
=D\left(\frac{dP_A}{P_A}-\beta\frac{dP_B}{P_B}\right)
=D\,ds,
$$

The hedge is therefore aimed at moves along the fitted relationship between these two stocks. It can have net long/ short dollars. Additionally, over a large move, simple returns and log returns diverge. Moreover, the dollar ratio drifts with time. So the trade P&L can differ from the spread change over an entire holding period.

As a result, in the following experiments, EG spread is kept as the signal of trading direction. Alternative hedge ratio configuration are examined:

1. Equal dollars, h = 1\
   Makes the trade dollar-neutral at entry. The hypothesis is that the relative move between the stocks is the opportunity, and that committing more dollars to one leg adds exposure the strategy does not need.

2. shrink the EG hedge halfway toward one, $h=\frac{1+\hat\beta_{\rm EG}}{2}$\
   Treats the formation-period EG slope as useful but uncertain. If the estimated ratio is 2, use 1.5. The hypothesis is that keeping some of the fitted relationship while reducing the dollar imbalance makes sizing less sensitive to an unstable estimate.

3. balance the two legs by their formation volatilities, $h=clip(σ_{A}/σ_{B},0.5,2)$\
   Gives fewer dollars to the more volatile stock. Before clipping, $|D_{A}|σ_{A}=|D_{B}|σ_{B}$. If A usually moves twice as much as B, A gets half the dollars. The hypothesis is that reducing the chance that one volatile leg dominates the trade’s P&L makes the relative-value bet more stable.  Clipping is for robustness to avoid estimation noise and prevent degenerate positions.

4. Formation market-beta balance\
   First estimate $bᵢ=Cov(rᵢ,r_{M})/Var(r_{M})$, then shrink each stock’s beta to $b̃ᵢ=(1+bᵢ)/2$. Use $h=clip(b̃_{A}/b̃_{B},0.5,2)$.\
   Gives fewer dollars to the stock that is more sensitive to broad market moves. The hypothesis is that a pairs trade should earn from relative convergence, and reducing its estimated market exposure helps isolate that payoff.

5. Kalman filter hedge\
   Compare the expected theoretical price through the estimated $\beta$ with the actual price. Use the innovation to adjust $\beta$ according to Kalman Gain and delta.\
   Re-estimated relationship per day and slightly adjust the hedge ratio, which may have shifted since formation.

| Sizing method       | Full Sharpe | Early Sharpe | Late Sharpe | Total CAGR | Max drawdown |
| ------------------- | ----------: | -----------: | ----------: | ---------: | -----------: |
| EG Baseline         |       0.229 |        0.716 |      −0.956 |      3.10% |        4.50% |
| Equal dollars       |       0.562 |      *0.986* |      −0.580 |      4.00% |        4.03% |
| Halfway shrink      |       0.445 |        0.907 |      −0.757 |      3.66% |        4.16% |
| Volatility balance  |     *0.613* |        0.976 |    *−0.324* |    *4.14%* |      *3.59%* |
| Market-beta balance |       0.580 |        0.982 |      −0.487 |      4.05% |        3.74% |
| Kalman hedge        |       0.274 |        0.762 |      −0.920 |      3.23% |        4.47% |

Volatility balance led overall, with the highest full-period Sharpe and the smallest drawdown. Equal dollars narrowly led before the August 25, 2023 split. All four alternatives improved full-period Sharpe over original EG sizing, and all five had negative Treasury-excess Sharpe late. Kalman improved modestly on the fixed EG hedge, and every other sizing alternative scored higher on this sample.

## Entry signal filtering

If a filter rejects an entry, that pair’s allocation stays in Treasury bills until the original strategy generates a fresh entry.

1. Has the spread started to turn? - On the signal day, the spread moves toward its formation-period mean.\
   A wide spread alone indicates the stocks have diverged. An inward move gives some evidence that the divergence has started to reverse. The trade-off is entering in smaller gap and can miss trades whose best entry comes before that confirmation.

2. Do the stocks still move together? - The stocks’ daily returns have a correlation of at least 0.60 over the last 21 sessions.\
   The pair was selected using older formation data. If the stocks have stopped moving together recently, the historical cointegration relationship may be less reliable. This filter checks roughly whether they still respond to common forces.

3. The 63-session spread z-score also signals the same trade direction, with a deviation of at least one standard deviation from its own recent mean.\
   A spread can look unusually wide relative to its formation mean while looking ordinary relative to the last three months. Requiring both to agree tries to avoid betting on a return to a stale mean. The trade-off is that a gradual divergence can pull the rolling mean along with it and cause the filter to reject a real opportunity.

4. Is there enough payoff? - The estimated payoff from full convergence, must exceed 6 bps for fees + 20 sessions of Treasury yield + a 1% cushion.\
   A statistically unusual spread can still be too small in dollar terms to justify tying up capital. The rule asks whether the gap offers enough potential payoff per dollar of gross exposure.

5. Is there enough time left? - At least 20 trading sessions remain after the entry fill before the scheduled window closes.\
   A trade entered late can be forced out while the spread is still wide. The rule gives convergence time to play out. It also skips quick trades that could have finished before the deadline.

| Entry rule            | Round trips | Full Sharpe | Change vs. EG | Early Sharpe | Late Sharpe |  CAGR | Max drawdown |
| --------------------- | ----------: | ----------: | ------------: | -----------: | ----------: | ----: | -----------: |
| Published EG baseline |         275 |       0.229 |             — |        0.716 |      −0.956 | 3.10% |        4.50% |
| Turn inward           |          47 |       0.540 |        +0.311 |        0.672 |      +0.048 | 2.96% |        1.45% |
| Recent correlation    |         256 |       0.296 |        +0.067 |        0.815 |      −0.951 | 3.30% |        4.38% |
| Rolling agreement     |         245 |       0.172 |        −0.057 |        0.666 |      −0.922 | 2.89% |        3.62% |
| Opportunity hurdle    |         231 |       0.254 |        +0.025 |        0.776 |      −1.031 | 3.17% |        4.53% |
| Window runway         |         257 |       0.209 |        −0.020 |        0.706 |      −1.017 | 3.03% |        4.50% |

Turn inward improved risk-adjusted performance the most. It took only 47 of 275 trades, and annualized volatility fell from 3.09% to 0.99%.

Recent correlation gave the strongest return result among the filters. It kept 256 trades and raised CAGR from 3.10% to 3.30%, with most of its Sharpe improvement coming early.

## Extra exit signal

1. Limit holding to 20 trading days - Close the trade once it reaches the holding limit, even if the spread is still far from its mean.\
   Economic hypothesis: If convergence is going to happen, much of it may happen early. A position that stays open longer ties up capital and remains exposed to further divergence. This rule caps that exposure, but it also cuts off slow recoveries.

2. Stalled exit- After ten closes, exit if the spread has made zero or negative progress toward convergence relative to its entry close.\
   Economic hypothesis: Lack of progress is evidence that the pairs cointergration may weakened. This rule gives a slow but improving position more time while freeing capital from one that moved the wrong way. It can still cut a trade whose recovery starts later.

3. Rolling 63-session z-score - Use the baseline EG spread and recalculate its mean and standard deviation over the latest 63 sessions.\
   Economic hypothesis: The pair’s usual gap and volatility can change continuously. A recent reference may better reflect what is normal today. The trade-off is that a persistent divergence can pull the rolling mean toward it. The signal may then show convergence partly because the target moved, even while the spread remains far from its formation mean.

| Exit rule             | Full Sharpe | Change vs. EG | Early Sharpe | Late Sharpe |  CAGR | Max drawdown |
| --------------------- | ----------: | ------------: | -----------: | ----------: | ----: | -----------: |
| Published EG baseline |       0.229 |             — |        0.716 |      −0.956 | 3.10% |        4.50% |
| 20-session limit      |       0.250 |        +0.021 |        0.549 |      −0.653 | 2.94% |        3.24% |
| Stalled exit          |       0.373 |        +0.144 |        0.649 |      −0.521 | 3.17% |        3.29% |
| Rolling 63-session z  |      −0.006 |        −0.106 |        0.349 |      −0.912 | 2.34% |        5.80% |

The stalled exit had the strongest overall and late Sharpe of the three. It also slightly raised CAGR, while the blanket 20-session limit lowered it. That pattern is consistent with using the spread’s progress to decide which trades deserve more time. Both improved late Sharpe, and both still trailed Treasury bills on that measure in the late period.

## Pair budgets experiment

Experiment on changing how much capital each selected pair gets at the start of a six-month window. The baseline gives every pair the same starting budget.

1. Equal industry budgets - Give each represented sector (GICS2) the same total budget, then split that budget equally among its pairs. If one industry has four pairs and another has one, the four get 12.5% each and the singleton gets 50%.\
   Economic hypothesis: Equal pair weights can concentrate the portfolio in whichever industry happens to produce the most candidates. Industry balancing reduces that dependence. The trade-off is that a singleton pair can get a large budget.
2. Discount repeated stocks - For each pair, count how often each stock appears in the portfolio. Give the pair a raw weight of 1/max(n_{A},n_{B}), then normalize all weights. If A appears in three pairs and B appears once, A–B gets one-third the raw weight of a pair with two unique names.\
   Economic hypothesis: Several pairs sharing one stock can all be affected by the same earnings surprise or other company-specific shock. The portfolio return might be contributed by only a few stock growth. Downweighting overlap reduces the chance that several apparently separate trades amount to one large bet.
3. Inverse equal-dollar spread volatility - Weight each pair in inverse proportion to the formation-period volatility of $(r_{A}-r_{B})/2$. A pair with twice the measured volatility gets half the raw weight.\
   Economic hypothesis: Equal budgets can let the most volatile pairs dominate portfolio volatility. This rule gives stable pairs more capital. It uses equal-dollar spread volatility as a risk estimate while keeping the original EG hedge for the actual trades, so it can miss the risk those holdings ultimately take.
4. Formation half-life ≤10 sessions - Fund only pairs whose formation fit suggests that a spread deviation typically shrinks by half within 10 trading sessions. Split the budget equally among the qualifying pairs.\
   Faster convergence could free capital sooner and reduce the risk that a trade reaches the window end before the gap closes. The trade-off is that the estimated speed can change after formation, and filtering out slow pairs concentrates capital in the survivors.

| Pair budget               | Round trips | Full Sharpe | Change vs. baseline | Early Sharpe | Late Sharpe |  CAGR | Max drawdown |
| ------------------------- | ----------: | ----------: | ------------------: | -----------: | ----------: | ----: | -----------: |
| Equal pairs baseline      |         275 |       0.229 |                   — |        0.716 |      −0.956 | 3.10% |        4.50% |
| Equal industry budgets    |         275 |     *0.453* |              +0.224 |        0.969 |      −0.974 | 3.92% |        3.96% |
| Discount repeated names   |         275 |       0.331 |              +0.102 |        0.967 |      −1.097 | 3.45% |        5.23% |
| Inverse spread volatility |         275 |       0.192 |              −0.037 |        0.772 |      −0.986 | 2.91% |        3.33% |
| Half-life ≤10 sessions    |         227 |       0.306 |              +0.077 |        0.690 |      −0.763 | 3.45% |        5.16% |

Industry balancing led overall. It raised CAGR from 3.10% to 3.92% on the same 275 trades, with the Sharpe improvement coming from the early period. Inverse volatility gave the smallest drawdown, but its return fell enough that full-period excess Sharpe declined.

## Combine pairs with SPY

![](assets/alpha/pairs_spy_rolling_correlation.png)

The pairs portfolio has a low and sometimes negative beta. This motivate me to try combining pairs with SPY, expecting it to generate higher Sharpe than individually.

### Fixed weights versus monthly selection

| Allocation                                          | Full-period Sharpe |
| --------------------------------------------------- | -----------------: |
| Original funded pairs only                          |              0.229 |
| SPY buy-and-hold                                    |              0.760 |
| Fixed 50% pairs / 50% SPY                           |              0.788 |
| Published 70% pairs / 30% SPY                       |              0.791 |
| Best fixed split in hindsight · 63% pairs / 37% SPY |              0.794 |

The 50/50 and 70/30 blends modestly improved on SPY’s Sharpe. The 50/50 improvement had a paired bootstrap interval that included zero, and the best fixed weight was selected using the full history. Notebook 20 findings

![](assets/alpha/pairs_spy_allocation_sensitivity.png)

## Combining high-performing strategies to a coherent one

Baseline is the grid search winner: 3σ entry, 0.5σ exit, 4σ stop, and 1σ retreat re-entry, with 18-month formation and six-month trading windows. It ranked first of 1,056 configurations at 0.929 net annualized return divided by volatility.

The best of 180 historical candidates earned 1.317 Treasury-excess Sharpe, 5.41% CAGR, and 2.04% maximum drawdown from July 2016 through August 2026. Its funding decision uses only the pairs book’s own trading returns.

### Every rule in the winning portfolio

| Component                    | Rule                                                                                                                                                                                                                                                                                                 |
| ---------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Universe and schedule     | Each January and July, use *18 months* of adjusted closing prices for historical S&P 500 stocks with complete formation histories. Select pairs within the same GICS industry group and trade them for six months.                                                                                   |
| 2. Pair selection            | Require daily log-return correlation above 0.80 and a passing 1% Engle–Granger cointegration test. Test both regression directions and keep the passing direction with the lowest p-value.                                                                                                           |
| 3. Entry                     | Freeze the spread and its formation mean and standard deviation. When 3 ≤ z , short a positive spread or buy a negative spread. Fill at the next close.                                                                                                                                              |
| 4. Position sizing           | Give each represented *industry group equal capital*, then divide its budget equally among its selected pairs. *Size the two legs using the formation EG hedge ratio*, normalize them to the pair’s gross budget, and hold shares fixed until exit.                                                  |
| 5. Exit and re-entry         | Exit when the spread converges to within 0.5σ of its mean or crosses that level. Stop at 4σ of adverse divergence. After a stop, allow one same-direction re-entry after a *1σ retreat* from the extreme, with a protective stop 0.5σ beyond that extreme. Close remaining positions at window end.  |
| 6. Pairs funding             | Track the same book continuously on paper, after trading costs and with zero cash interest. At each half-year reset, *fund it if its mean daily trading return over the preceding 252 sessions is positive*. Otherwise place its budget in bills for that window. Start fully funded during warm-up. |
| 7. SPY allocation            | *Allocate 10% to SPY at each reset*. The other 90% goes to the single pairs book or to bills under rule 6. SPY buys at the first close and sells at the last close of each window. Weights drift between resets.                                                                                     |
| 8. Cash and cost assumptions | The real portfolio *earns bill interest on idle and reserved cash*. Active pair accounts earn zero interest. The base backtest charges 3 bp per dollar traded on both pairs legs and SPY, with zero assumed borrow cost.                                                                             |

| Same dates, daily Treasury-excess Sharpe         | Full period | Before Aug 25, 2023 | Final three years |
| ------------------------------------------------ | ----------: | ------------------: | ----------------: |
| Winner’s pairs book alone, always funded         |       0.878 |               1.390 |            −0.491 |
| Same book + 10% SPY, always funded               |       1.175 |               1.458 |             0.410 |
| Same book + 10% SPY, trading-profit funding rule |       1.317 |               1.458 |             0.896 |
| 90% bills + 10% SPY                              |       0.744 |               0.627 |             1.083 |

![](assets/alpha/combined_strategy_performance.png)

| Factor model                    | Annualized alpha | Factor-adjusted Sharpe | Daily variance explained |
| ------------------------------- | ---------------: | ---------------------: | -----------------------: |
| S&P 500 + Brent oil             |            1.90% |                   1.28 |                    54.8% |
| Fama–French market, size, value |            1.74% |                   1.18 |                    54.7% |
| Fama–French + Brent oil         |            1.76% |                   1.19 |                    54.8% |

The remaining return came from the earlier period. When fitted separately, the four-factor model estimated +2.67% annual alpha before August 25, 2023 and −0.49% afterward. The late 95% interval was −1.07% to +0.09%. Market beta was 0.09 over the full sample, consistent with the 10% SPY allocation.
