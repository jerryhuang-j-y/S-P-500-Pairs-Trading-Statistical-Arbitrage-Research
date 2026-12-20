## Baseline to test on

| Component                    | Rule                                                                                                                                                                                                                                                                                                                                                                                                                        |
| ---------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| 1. Universe and schedule     | Each January and July, use *18 months* of adjusted closing prices for historical S&P 500 stocks with complete formation histories. Select pairs within the same GICS industry group and trade them for six months.                                                                                                                                                                                                          |
| 2. Pair selection            | Require daily log-return correlation above 0.80 and a passing 1% Engle–Granger cointegration test. Test both regression directions and keep the passing direction with the lowest p-value.                                                                                                                                                                                                                                  |
| 3. Entry                     | Freeze the spread and its formation mean and standard deviation. When 3 ≤ z < 4 , short a positive spread or buy a negative spread. Fill at the next close. After a normal mean-reversion exit, the pair remain eligible for another independent 3σ opportunity.                                                                                                                                                            |
| 4. Position sizing           | Give *divide the overall budget equally among selected pairs.* *Size the two legs using the formation EG hedge ratio*, normalize them to the pair’s gross budget, and hold shares fixed until exit.                                                                                                                                                                                                                          |
| 5. Exit and re-entry         | Exit when the spread converges to within 0.5σ of its mean or crosses that level. Stop at 4σ of adverse divergence. After a stop, the pair is blacklisted and will not be traded in this trading period. Close remaining positions at window end.                                                                                                                                                                            |
| 6. Pairs funding             | Always fund.                                                                                                                                                                                                                                                                                                                                                                                                                |
| 7. SPY allocation            | No SPY allocation.                                                                                                                                                                                                                                                                                                                                                                                                          |
| 8. Cash and cost assumptions | The real portfolio *earns bill interest on idle and reserved cash*. Active pair accounts earn zero interest. The base backtest charges 3 bp per dollar traded on both pairs legs and SPY, with zero assumed borrow cost.<br><br>- Flat pair accounts earn bill interest.<br>- Blacklisted accounts continue earning interest.<br>- Active pair accounts earn zero interest.<br>- Interest compounds into available capital. |

### Baseline performance

| Metric                      | Baseline1-3std | Baseline2-1.5std |
| --------------------------- | -------------- | ---------------- |
| Starting equity             | \$100,000.00    | \$100,000.00      |
| Ending equity               | \$139,026.76    | \$133,158.34      |
| Cumulative return           | 39.03%         | 33.16%           |
| Annualized return           | 3.310%         | 2.870%           |
| Annualized volatility       | 1.337%         | 2.504%           |
| Treasury benchmark          | 2.419%         | 2.419%           |
| Annualized excess return    | 0.891%         | 0.451%           |
| Sharpe ratio                | 0.666          | 0.180            |
| Maximum drawdown            | 2.292%         | 3.418%           |
| Completed trades            | 118            | 260              |
| Win rate                    | 42.37%         | 61.15%           |
| Average holding sessions    | 21.81          | 28.70            |
| Average capital utilization | 13.73%         | 40.19%           |
| Transaction costs           | \$1,085.30      | \$2,605.88        |
| Interest earned             | \$25,528.90     | \$17,226.25       |
| Net trading P&L             | \$13,497.87     | \$15,932.09       |

For this investigation, I focus on baseline two since it contains more trade and gives more information.

**Baseline2 performance for each year**

![](assets/regimes/baseline_2_annual_returns.png)

![](assets/regimes/baseline_2_annual_sharpe.png)

## Categorize periods of performance

The hypothesis from observation is the model performs differently in three periods:

- 2016–2019: moderate to poor.
- 2020–2022: strong.
- 2023–2026: poor.

### Bai–Perron multiple structural break analysis

Suppose we assume two breakpoints, for every possible combination of  $\tau_1,\tau_2$, we minimize

$$
\begin{aligned} RSS(\tau_1,\tau_2)=& \sum_{t=1}^{\tau_1}(r_t-\bar r_1)^2\\ &+\sum_{t=\tau_1+1}^{\tau_2}(r_t-\bar r_2)^2\\ &+\sum_{t=\tau_2+1}^{T}(r_t-\bar r_3)^2 \end{aligned}
$$

To select the number of parameters, we use Bayesian Information Criterion (BIC):

$$
BIC=-2\ln(\hat L)+k\ln(T)
$$

Where:

- $\hat L$ is the maximized likelihood.
- $k$ is the number of model parameters.
- $T$ is the number of observations.

Under the Gaussian error assumption (no idea why this is true), maximizing likelihood is equivalent to minimizing RSS.

$$
\text{BIC}=T\ln\left(\frac{RSS}{T}\right)+k\ln(T)
$$

For a two-break-point model, it has 7 parameters:

- Two breakpoint locations: $\tau_1,\tau_2$.
- Three regime means: $\mu_1,\mu_2,\mu_3$.
- One common error variance: $\sigma^2$.
For m breakpoints,

$$
k=m+(m+1)+1=2m+2
$$

Total number of observation is the number of datapoints input into the model.

The observations are strategy return. I test on three indices to establish robustness.

- Daily strategy returns.
- Non-overlapping weekly strategy returns. It reduces short-term noise while maintaining a reasonable number of observations.
- Non-overlapping monthly strategy returns

Dataset contains 2,550 trading sessions and 529 complete trading weeks. Weekly returns are constructed as follow:

- Monday–Friday calendar weeks.
- Compound daily returns within each week.
- Retain holiday-shortened weeks.
- Exclude the incomplete first and last weeks.
- Retain weeks without active trades.

Baseline 2 is the main specification. Baseline 1 is fitted for robustness later.

We investigate excess returns. Gross return is fitted for robustness later.

Minimum regime length:\
Bai–Perron estimation requires a minimum segment length to prevent excessively short regimes. The established strucchange implementation uses 15% as its default trimming fraction. I use this 15% default first. It is 80 weeks and apporximately 1.5 years.

10% and 20% are tested later as sensitivity analysis.

#### Bai-Perron Model result

I would use February 28, 2020, and January 6, 2023, as regime boundaries and proceed with the economic investigation. Yet BIC does not support a three-regime model over a constant-mean model.

Two important results:

- Conditional on allowing two or more breaks, the algorithm repeatedly identifies approximately the same date (February 28, 2020, and January 6, 2023).
- The minimum BIC is at breaks = 0.

| Breaks | Segments | Parameters | Minimum RSS | BIC         | ΔBIC   | Breakpoints (week ending)                                    |
| ------ | -------- | ---------- | ----------- | ----------- | ------ | ------------------------------------------------------------ |
| 0      | 1        | 2          | 0.006128244 | *-4498.748* | 0.000  | —                                                            |
| 1      | 2        | 4          | 0.006004112 | -4497.031   | 1.717  | *2023-01-06*                                                 |
| 2      | 3        | 6          | 0.005901288 | -4493.627   | 5.121  | *2020-02-28*, *2023-01-06*                                   |
| 3      | 4        | 8          | 0.005881846 | -4482.831   | 15.917 | 2018-07-27, *2020-02-28*, *2023-01-06*                       |
| 4      | 5        | 10         | 0.005876867 | -4470.737   | 28.011 | 2018-07-27, *2020-02-28*, *2023-01-06*, 2024-11-29           |
| 5      | 6        | 12         | 0.005907324 | -4455.461   | 43.287 | 2018-06-01, 2019-12-13, 2021-06-25, *2023-01-06*, 2024-11-29 |

The conventional interpretation of BIC differences is approximately:

| ΔBIC     | Evidence against the candidate model |
| -------- | ------------------------------------ |
| 0–2      | Weak                                 |
| 2–6      | Moderate                             |
| 6–10     | Strong                               |
| Above 10 | Very strong                          |

Therefore, for zero break versus one break or two break, it is not overwhelming evidence for zero break.

Also, the annual Sharpe ratios looks promising because of changes in expected excess return and return volatility. Our current model only detect the excess return.

## Market regime performance

|                                   | Regime 1   | Regime 2   | Regime 3   |
| --------------------------------- | ---------- | ---------- | ---------- |
| Start                             | 2016-07-01 | 2020-03-02 | 2023-01-09 |
| End                               | 2020-02-28 | 2023-01-06 | 2026-08-24 |
| Trading sessions                  | 921        | 720        | 909        |

|                                   | Regime 1 | Regime 2 | Regime 3 |                                              |
| --------------------------------- | -------- | -------- | -------- | -------------------------------------------- |
| Metric                            |          |          |          |                                              |
| Gross annualized return           | 1.54%    | 6.79%    | 1.83%    |                                              |
| Net annualized return             | 1.28%    | 6.55%    | 1.63%    |                                              |
| Gross Sharpe                      | 0.031    | 1.868    | -1.174   |                                              |
| Net Sharpe                        | -0.109   | 1.793    | -1.255   |                                              |
| Net annualized volatility         | 1.85%    | 3.21%    | 2.43%    |                                              |
| **Selected pairs per month**      | 7.91     | 10.04    | 5.42     | fewer arbitrage opportunities                |
| Trades per month                  | 2.50     | 2.63     | 1.38     |                                              |
| **Win rate**                      | 58.18%   | 72.22%   | 50.00%   |                                              |
| Average winning return            | 1.27%    | 3.10%    | 1.65%    | These seems to be consistent with volatility |
| Average losing return             | -1.98%   | -3.38%   | -2.33%   |                                              |
| **Mean-reversion exit rate**      | 54.55%   | 60.00%   | 46.67%   | Reduced mean-reversion reliability           |
| **Stop-loss exit rate**           | 29.09%   | 20.00%   | 30.00%   |                                              |
| Trading-window expiration rate    | 16.36%   | 20.00%   | 23.33%   |                                              |
| Average holding period (sessions) | 28.58    | 27.19    | 31.17    |                                              |
| Average capital utilization       | 43.45%   | 34.87%   | 41.10%   |                                              |
| Annualized turnover (×)           | 8.59     | 7.47     | 6.46     |                                              |
| Annualized transaction cost (bp)  | 25.76    | 22.43    | 19.38    |                                              |

### 1. volatility

| Metric                        | Regime 1 | Regime 2 | Regime 3 |
| ----------------------------- | -------- | -------- | -------- |
| Annualized volatility         | 1.85%    | 3.21%    | 2.43%    |
| Average winning return        | 1.27%    | 3.10%    | 1.65%    |
| Average losing magnitude      | 1.98%    | 3.38%    | 2.33%    |
| Winning return / volatility   | 0.686    | 0.966    | 0.679    |
| Losing magnitude / volatility | 1.070    | 1.053    | 0.959    |
| Reward-to-risk ratio          | 0.641    | 0.917    | 0.708    |

Interestingly, the average losing magnitude is remarkably proportional to volatility across the three regimes. However, the average winning return is disproportionately large in Regime 2.

### 2. Win rate and mean-reversion reliability

![](assets/regimes/trade_exit_reasons_by_regime.png)

These are collectively consistent with slower or less reliable mean reversion in regime 3.

## Statistics properties of the spread

### Mean-reversion speed

Model the spread using an AR(1) process:

$$
S_t-\mu=\phi(S_{t-1}-\mu)+\epsilon_t
$$

For $0<\phi<1$, the half-life of mean reversion is:

$$
t_{1/2}=\frac{\ln(0.5)}{\ln(\phi)}
$$

Plot the following graphs:

- Formation-period estimated half-life distribution of the three regimes. Three subplots on the same picture.
- Difference between formation-period estimated and trading-period realized half-life of the three regimes. Three subplots on the same picture.

### Cointergration persistence

Calculate this matrix for the three regimes

$$
\text{Persistence rate} = \frac{\text{Selected pairs still passing an ADF test OOS}} {\text{Total selected pairs}}
$$

### Hedge ratio stability

Calculate this matrix for the three regimes

$$
D_\beta= \frac{|\hat{\beta}_{\text{trade}}-\hat{\beta}_{\text{formation}}|} {|\hat{\beta}_{\text{formation}}|}
$$

### Spread volatility and economic magnitude

Calculate the average expected return from entry to exit after trading cost (the potential return implied by convergence at entry), then calculate the ratio of potential gross profit to transaction cost

### Conditional mean reversion

- t=0 — entry signal.
- t=1 — execution.
- Continue observing after convergence, stops and trading-window expiration.
- Censor only when subsequent price data are unavailable.
- Report the number of contributing observations at each horizon.

### Divergence versus convergence

Plot the frequency chart maxmium adverse excursion and maximum favorable excursion in the entire trading period for the three regimes.

| Metric                               | Regime 1 | Regime 2 | Regime 3 |
| ------------------------------------ | -------: | -------: | -------: |
| Median formation half-life           |     7.67 |     8.17 |     8.00 |
| Median trading half-life             |    18.04 |    16.06 |    15.10 |
| OOS ADF persistence                  |    1.75% |    0.00% |    2.56% |
| Median hedge-ratio drift             |   27.14% |   34.07% |   24.52% |
| **Mean gross convergence potential** |    1.16% |    2.87% |    1.64% |
| Mean net convergence potential       |    1.10% |    2.81% |    1.58% |
| Gross potential / transaction cost   |   19.35× |   47.83× |   27.27× |
| Mean adverse excursion               |    2.56σ |    1.88σ |    2.04σ |
| Mean favorable excursion             |    2.48σ |    2.51σ |    2.10σ |

- **Opportunity magnitude:** R2's convergence potential is 2.87%, compared with 1.16% in R1 and 1.64% in R3. This closely corresponds to average winning returns.
- **Opportunity quality:** R2 has a significantly higher observed win rate (72% vs. 58% and 50%), fewer stop losses, and lower standardized adverse excursions. Larger opportunities alone cannot explain its superior performance.
- **Opportunity availability:** R3 has approximately half as many selected pairs and trades as R2. The decline in trading frequency appears to originate primarily from pair selection.

**Market-wide shocks and firm-specific shocks create fundamentally different types of spread divergence.**

During market turbulence, economically related companies may respond to common information at different speeds, creating larger but temporary mispricing.

In contrast, firm-specific shocks may reflect genuine changes in relative fundamental value, creating persistent divergence that pairs trading incorrectly interprets as a trading opportunity.

### The selection funnel

| Selection stage           | Regime 1 |  Regime 2 | Regime 3 |
| ------------------------- | -------: | --------: | -------: |
| Candidate pairs           |    9,514 |     9,514 |    9,514 |
| Eligible pairs            |    3,487 |     4,258 |    5,204 |
| Pearson passes (> 0.80)   |   160.27 |    362.79 |   201.86 |
| **Pearson pass rate**     |    4.60% | **8.52%** |    3.88% |
| Engle–Granger passes (1%) |     7.91 |     10.04 |     5.42 |
| Engle–Granger pass rate   |    4.93% |     2.77% |    2.69% |

R2 far more stocks passed the correlation screening.

**Hypothesis: Common market factor's volatility increase lead to the increase of the correlation of pairs.**

Consider a simplified single-factor model:

$$
r_i=\beta_i F+\epsilon_i
$$

Suppose residuals are not related, and orthogonal to factor, then:

$$
\rho_{ij}= \frac{\beta_i\beta_j\sigma_F^2} {\sqrt{(\beta_i^2\sigma_F^2+\sigma_{\epsilon_i}^2) (\beta_j^2\sigma_F^2+\sigma_{\epsilon_j}^2)}}
$$

In other words, even if the economic relationship between the two companies stays the same, when the common market factor $\sigma_F$ increases, the correlation $\rho_{ij}$ can increse.

For example, during COVID, the market is under the common influence of the COVID, monetary policies etc..

Three Regime pairs correlation distribution:

![](assets/regimes/pair_correlation_distributions.png)

![](assets/regimes/pair_selection_by_period.png)

Observe that the shape of Pearson / defined is similar to Market Volatility.

The correlation distribution after removing common market / industry factor is calculated.

Percentage of pairs passing Pearson > 0.80:

| Adjustment                | Regime 1 | Regime 2 | Regime 3 |
| ------------------------- | -------: | -------: | -------: |
| Raw correlation           |    4.65% |    8.29% |    3.75% |
| Market removed            |    2.25% |    1.91% |    1.68% |
| Market + industry removed |   0.066% |   0.162% |   0.148% |

The distributions become substantially more similar after removing the market factor. Regime 2's unusually high Pearson pass rate disappears.

Removing the industry factor further reduces pass rates dramatically, although it doesn't consistently improve distribution similarity.

This supports the hypothesis that common market movements drove much of the increase in passing pairs.

This suggests that the high volatility could simultaneously increase the trading opportunities and the potential return for successful convergence.

## Case study

| Shock type          | Temporary relative valuation effect                                                                 | Persistent relative valuation effect                                                                         |
| ------------------- | --------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------ |
| Common shock        | Similar economic exposure - Different adjustment speeds during market panic - Convergence<br>Case 1 | Different economic exposure to oil prices or geopolitical risk<br>Case 3                                     |
| Firm-specific shock | Temporary operational disruption - convergence                                                      | Lasting fundamental change - Acquisition premium, regulatory change or permanent earnings revision<br>Case 2 |

### Case 1:VMC/MLM
May 12–13, 2022 · +0.30% · 1 session\
May 11, 2022, the US released hotter-than-expected inflation data. Nasdaq fell more than 3%, and concerns about aggressive monetary tightening intensified.\
Vulcan Materials and Martin Marietta are closely related construction aggregates companies. Both are exposed to infrastructure spending, construction demand, interest rates and transportation costs.\
This is a temporary divergence during a macroeconomic shock.

### Case 2: DUK/AEP
October 1–December 31, 2020 · −1.36% · 63 sessions\
On September 29, shortly before the trade, news emerged that NextEra Energy had approached Duke Energy regarding a potential acquisition. Duke's shares rose on September 30 following the report. It shorted Duke Energy and bought American Electric Power.\
The statistical model effectively interpreted Duke's price increase as an excessive deviation from its historical relationship with AEP. But Duke had acquired NextEra Energy that AEP hadn't.\
Strong support for firm-specific fundamental repricing.

### Case 3: UAL/ALK
February 24–March 8, 2022 · −7.61% · 8 sessions\
Position was established on the day Russia launched its full-scale invasion of Ukraine. Markets had already been reacting to escalating tensions on February 23. By March 7, airline stocks were plunging amid surging oil prices and fears about disruptions to European travel. The US Global Jets ETF declined approximately 11.1% that day.

|             |     UAL |     ALK |
| ----------- | ------: | ------: |
| Entry price |  \$44.06 |  \$56.20 |
| Exit price  |  \$32.24 |  \$46.67 |
| Return      | −26.83% | −16.96% |

The spread exploded from −1.69σ to −5.66σ.

The invasion was a common macroeconomic shock. However, United and Alaska had different economic exposures. United had considerably greater international and European exposure. Alaska was more domestically oriented. Alaska also maintained a fuel-hedging program that provided some protection against rising crude oil prices. The same shock could therefore justify different changes in their expected future cash flows.

A common shock can create a genuine change in relative fundamental value.

### Case 4: DAL/ALK
July 1–October 20, 2022 · +6.40% · 77 sessions\
Around June 30, Delta was experiencing substantial operational problems. It issued a systemwide travel waiver for the July Fourth weekend amid cancellation concerns, while its pilots were publicly protesting working conditions. The broader airline industry was also facing high fuel prices, staff shortages and an uneven recovery in passenger demand.

| Stock | Holding-period return |
| ----- | --------------------: |
| DAL   |                +8.92% |
| ALK   |                −3.13% |

The spread recovered from −2.18σ to +0.25σ. Temporary flight cancellations produce a discount that disappears as operations normalize.

### Case 5:USB/HBAN - hedge-ratio exposure
July 18–November 10, 2016 · −3.64% · 82 sessions\
US Bancorp released quarterly earnings on July 15, immediately before entry. Huntington was also in the process of acquiring FirstMerit. The Federal Reserve approved the transaction on July 29, and the acquisition was completed in August. The trade eventually stopped out during the post-election banking rally.

| Position  | Underlying return |
| --------- | ----------------: |
| Short USB |           +14.42% |
| Long HBAN |           +25.73% |

The estimated hedge ratio beta=0.37184. Long stock outperformed short stock by more than 11 percentage points. Nevertheless, lost 3.64%.

## market volatility increases the economic magnitude of convergence opportunities.

![](assets/regimes/trade_results_by_entry_volatility.png)

21-day rolling historical volatility

$$
\text{Convergence potential}=\frac{1.5\sigma_{\text{spread}}}{\text{Gross capital exposure}}
$$

![](assets/regimes/entry_volatility_by_regime.png)

| Strategy                   | Sharpe | Annualized return | Trades |
| -------------------------- | -----: | ----------------: | -----: |
| Baseline 2                 |  0.180 |             2.87% |    260 |
| Entry-day volatility >20%  |  0.379 |             3.29% |    201 |
| Signal-day volatility >20% |  0.423 |             3.37% |    198 |

| Metric | Original | Screened |
|---|---:|---:|
| Sharpe ratio | 0.899 | 1.016 |
| Annualized return | 4.10% | 4.10% |
| Annualized volatility | 1.87% | 1.66% |
| Maximum drawdown | 2.81% | 2.22% |
| Trades | 172 | 122 |
