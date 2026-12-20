## Overall Methodology

1. economic or statistical problem intended to solve - start with a hypothesis
2. observable changes it should produce if the hypothesis is correct - *intermediate metrics* changes as predicted
3. *PnL Attribution* - does the additional PnL actually come from those changes?
   - Which trades generate the additional PnL?
   - When does the additional PnL occur?
4. *Concentration analysis* - does the improvement spread evenly or only improve a few trades, pairs, stocks, industries, or trading window?\
   Remove top 1/5/10 highest positive additional return\
   Remove top 1/5/10 highest vol reduction window:\
   variance contribution for each window $w$, calculate

   $$
   C_w=\sum_{t\in w} \left[ (r_{B,t}-\bar r_B)^2 - (r_{A,t}-\bar r_A)^2 \right]
   $$

   where $B$ represents baseline, $A$ represents adjusted, and the means are calculated over the entire sample.\
   Percentage of positive improve windows

5. *block bootstrap*\
   When removing the top-performing days or windows, rank them by incremental PnL (adjusted minus baseline), rather than the adjusted model's absolute PnL. Then remove the corresponding dates from both models.

Warning signs:

- concentration of performance (pairs, time, sector, market event)
- Parameter sensitivity
- dependence on a particular historical period
- sensitivity to transaction costs assumptions

# Understanding different adjustments

## 1. industry group equal capital

Equal industry budgets - Give each represented sector (GICS2) the same total budget, then split that budget equally among its pairs. If one industry has four pairs and another has one, the four get 12.5% each and the singleton gets 50%.

**Economic hypothesis:**\
The portfolio allocates more capital to industries that produces more pairs, making risks concentrated and exposed to similar factors. Equal pair weights can concentrate the portfolio in whichever industry happens to produce the most candidates. Industry balancing reduces that dependence. The trade-off is that a singleton pair can get a large budget.

| Metric | Baseline 2 | Equal industry |
|---|---:|---:|
| Annualized return | 2.87% | 3.75% |
| Annualized volatility | 2.50% | 2.83% |
| Sharpe ratio | 0.1803 | 0.4708 |
| Maximum drawdown | 3.42% | 3.42% |

Potentially overfitting:

### 1. dependence on exceptional periods

| Scenario | Extra ending wealth | Sharpe |
|---|---:|---:|
| Equal industry allocation | +\$11,995 | 0.471 |
| Revert best window | +\$7,728 | 0.367 |
| Revert best 3 windows | +\$2,224 | 0.235 |
| Revert best 5 windows | −\$1,308 | 0.136 |
| Baseline 2 | \$0 | 0.180 |

### 2. improve returns through improving risks
Of the 16 windows where the allocation actually changed:

- 11 improved returns.
- 5 reduced returns.
- 12 increased volatility.
- Only 4 reduced volatility.

| Source of variance | Baseline 2 | Equal industry |
|---|---:|---:|
| Individual pair risk | 5.297 | 7.470 |
| Covariance from shared stocks | 0.451 | 0.315 |
| Same industry, different stocks | 0.096 | 0.092 |
| Different industries | −0.012 | 0.141 |

The average largest pair allocation increased from 17.2% to 31.8% across those windows.

## 2. Discount repeated stock

MLM–VMC and HBAN–KEY together contributed \$4,135, almost the entire net improvement of \$4,166 after accounting for other positive and negative contributions.

| Pair      | Discount repeated stocks | Equal industry |
| --------- | -----------------------: | -------------: |
| MLM–VMC   |                  +\$2,184 |        +\$3,207 |
| HBAN–KEY  |                  +\$1,951 |        +\$3,527 |
| LUV–UAL   |                    +\$808 |          −\$750 |
| BKNG–EXPE |                    +\$690 |        +\$1,282 |
| AXP–COF   |                    +\$607 |              — |

Remove the best-performing windows:

|Scenario|Additional profit|Sharpe|
|---|---|---|
| Original adjustment | +\$4,166 | 0.296 |
| Revert best window | +\$1,748 | 0.227 |
| Revert best 2 windows | −\$306 | 0.170 |
| Revert best 3 windows | −\$1,029 | 0.147 |
| Revert best 5 windows | −\$2,178 | 0.111 |
| Baseline 2 | \$0 | 0.180 |

The entire performance advantage disappears only by reverting two windows.

Some encouraging evidence:

I preserved the exact distribution of portfolio weights but randomly reassigned those weights among the selected pairs within each window. I repeated this 10,000 times.

| Result | Sharpe |
|---|---:|
| Median random allocation | 0.174 |
| Actual repeated-stock discount | 0.296 |
| 97.5th percentile random allocation | 0.325 |

Of the 10,000 random portfolios, 568 performed at least as well as our adjustment. Our adjustment beats 94.32% of random allocations.

## 3. Equal dollar hedge ratio

| Pair | Contribution to ending wealth |
|---|---:|
| FRT–REG | +\$2,812 |
| PVH–RL | +\$2,113 |
| KEY–USB | +\$1,365 |
| LUV–UAL | +\$1,020 |
| ESS–UDR | +\$1,002 |

The five largest pairs account for 48.0% of positive pair contributions.

Yet this method reduce extreme hedge ratios. Consider the actual REG–FRT trade entered on February 5, 2026. Its estimated Engle–Granger hedge ratio was β=0.00582. Suppose we committed \$10,000 of gross exposure to this trade.

| Position | Baseline 2 | Equal dollars |
|---|---:|---:|
| Short REG | \$9,942 | \$5,000 |
| Long FRT | \$58 | \$5,000 |
| Net dollar exposure | −\$9,884 | \$0 |

Our original strategy was effectively taking an almost completely directional short position. During this trade, the two stocks increased by an average of approximately 8.4%.

| Result              | Baseline 2 | Equal dollars |
| ------------------- | ---------: | ------------: |
| Trade return        |     −8.48% |        −0.18% |
| Actual trading loss |    −\$2,823 |          −\$61 |

Other pairs with extreme hedge ratios:

|  | Value |
|---|---:|
| Total trades | 260 |
| Trades with extreme hedge ratios | 7 |
| Percentage of trades | 2.69% |
| Contribution to additional wealth | \$4,862 |
| Share of net improvement | 75.1% |

Seven trades explain approximately three quarters of the total improvement.

Best window removal test:

| Scenario | Additional profit | Sharpe |
|---|---:|---:|
| Equal dollars | +\$6,475 | 0.408 |
| Revert best window | +\$2,230 | 0.264 |
| Revert best 2 windows | −\$1,190 | 0.153 |
| Revert best 3 windows | −\$3,250 | 0.084 |
| Revert best 5 windows | −\$6,098 | −0.010 |
| Baseline 2 | \$0 | 0.180 |

Robustness:\
Volatility decreased in 17 out of 21 trading windows. I performed 10,000 paired block bootstrap simulations for each block length.

| Block length | Middle 95% of Sharpe changes | Middle 95% of volatility changes |
|---|---:|---:|
| 6 months | −0.204 to +0.668 | −0.347 to −0.090 pp |
| 12 months | −0.246 to +0.716 | −0.343 to −0.083 pp |
| 24 months | −0.178 to +0.688 | −0.320 to −0.097 pp |

Every Sharpe interval includes zero.  Every volatility interval remains below zero. I also conducted an annual strategy-label swapping test. Of 1,024 possible assignments, 18.26% produced a Sharpe improvement at least as large as the observed improvement.

The evidence for higher Sharpe remains inconclusive. The evidence for lower volatility is considerably stronger.

## 4. Alternative hedge ratio: balance the two legs by their formation volatilities, $h=clip(σ_{A}/σ_{B},0.5,2)$

Gives fewer dollars to the more volatile stock. Before clipping, $|D_{A}|σ_{A}=|D_{B}|σ_{B}$. If A usually moves twice as much as B, A gets half the dollars.

**Economic hypothesis:**

1. Differences in individual stock volatility cause one leg to dominate subsequent trade variability. Consequently, the trade behaves predominantly like a directional position on a single stock.
2. Formation-period volatility estimates contain enough information about future relative volatility that volatility-balanced sizing reduces realized leg dominance and exposure to individual-stock shocks.

**Intermediate metrics to test on**\
*Persistence of relative volatility*\
Calculate:

$$
VR_{\text{formation}} =\frac{\sigma_{A,F}}{\sigma_{B,F}}
$$

$$
VR_{\text{future}} =\frac{\sigma_{A,T}}{\sigma_{B,T}}
$$

Use fixed forward windows of 10, 20 and potentially 40 trading days, where data are available.

Investigate:

- Spearman correlation between formation and future volatility ratios.

Relative volatility persists across all three forward horizons.

| Forward horizon | Spearman correlation |
| --------------- | -------------------: |
| 10 days         |                0.407 |
| 20 days         |                0.490 |
| 40 days         |                0.597 |

- Regression of future log volatility ratio on formation log volatility ratio.
- Future volatility ratios across formation-ratio quintiles.

*Realized leg-risk imbalance*

Define:

$$
I_\sigma= \frac{|w_A\sigma_A-w_B\sigma_B|} {w_A\sigma_A+w_B\sigma_B}
$$

Calculate:

- Using formation volatility.
- Using subsequent realized volatility and the original entry weights.

*Realized P&L dominance*\
For each leg, calculate the sum of squared daily leg returns, after applying position weights.

$$
L_A=\sum_{t=1}^{T}(w_{A,t}r_{A,t})^2
$$

$$
L_B=\sum_{t=1}^{T}(w_{B,t}r_{B,t})^2
$$

Define the dominance ratio:

$$
Dominance=\frac{\max(L_A,L_B)}{L_A+L_B}
$$

It ranges from 0.5 to 1.

|Dominance|Interpretation|
|---|---|
|0.50|Perfectly balanced standalone leg variability|
|0.70|One leg accounts for 70%|
|0.95|Almost entirely dominated by one leg|

Investigate:

- mean dominance ratio
- proportion of trades with dominance above 80% or 90%.

This measures standalone leg variability. It does not incorporate the covariance between legs, so it should be complemented by the following test.

*Combined position stability*\
Calculate these metrics for both the baseline model and the volatility-balanced model:

- Realized pair volatility.
- Maximum adverse excursion (MAE).
- Lower-tail daily pair returns.
- Large losses driven predominantly by one stock

Result:

Across 260 matched trades, volatility-balanced sizing **improved every aggregate risk metric**.

| Metric                     | Baseline | Volatility balanced |
| -------------------------- | -------: | ------------------: |
| Realized risk imbalance    |   14.39% |               8.70% |
| Mean dominance             |   63.27% |              58.47% |
| Dominance above 80%        |    9.62% |               4.23% |
| Dominance above 90%        |    5.00% |               1.15% |
| Annualized pair volatility |    8.08% |               7.46% |
| Mean MAE                   |    1.62% |               1.37% |
| Daily 1st percentile       |   −1.55% |              −1.40% |
| One-stock large losses     |      146 |                 108 |

(one-stock large losses: Large loss defined as baseline's fifth-percentile daily pair return, with an 80% absolute leg-contribution threshold for single-stock dominance.)

*Portfolio performance*

|Metric | Baseline 2 | Volatility balanced |
|---|---:|---:|
| Cumulative return | 33.16% | 41.76% |
| Annualized volatility | 2.50% | 2.28% |
| Sharpe ratio | 0.180 | 0.478 |
| Maximum drawdown | 3.42% | 2.24% |

The results support both economic hypothesis.

No formation ratio triggered the clipping bounds.

*Concentration test*

Window improvement rates

| Improvement versus Baseline | All 21 windows | 20 complete windows |
| --------------------------- | -------------: | ------------------: |
| Lower volatility            | 80.95% (17/21) |                 85% |
| Higher net return           | 66.67% (14/21) |                 65% |

Block bootstrap

10,000 simulations using one-year blocks over the 20 complete trading windows.

| Metric                          | Observed improvement | 95% bootstrap CI |
| ------------------------------- | -------------------: | ---------------: |
| Annualized volatility reduction |            +0.228 pp |   [0.096, 0.357] |
| Annualized return gain          |            +0.647 pp |  [−0.431, 1.885] |
| Sharpe improvement              |               +0.298 |  [−0.160, 0.782] |
| Lower-volatility windows        |                  85% |      [70%, 100%] |
| Higher-return windows           |                  65% |       [40%, 85%] |

*Research conclusion:*\
Volatility-balanced sizing demonstrates robust evidence of risk reduction. The observed improvements in returns and Sharpe remain statistically inconclusive because their confidence intervals include zero.

## 5. Alternative hedge ratio: Formation market-beta balance

First estimate $bᵢ=Cov(rᵢ,r_{M})/Var(r_{M})$, then shrink each stock’s beta to $b̃ᵢ=(1+bᵢ)/2$. Use $h=clip(b̃_{A}/b̃_{B},0.5,2)$.

Gives fewer dollars to the stock that is more sensitive to broad market moves. The hypothesis is that a pairs trade should earn from relative convergence, and reducing its estimated market exposure helps isolate that payoff.

## 6. Entry signal filtering: Wait for turn - On the signal day, the spread moves toward its formation-period mean.

A wide spread alone indicates the stocks have diverged. An inward move gives some evidence that the divergence has started to reverse. The trade-off is entering in smaller gap and can miss trades whose best entry comes before that confirmation.

*Hypothesis*\
Conditional on the current spread magnitude, a recent inward movement provides incremental information about subsequent convergence. Requiring confirmation reduces exposure to continuing divergence and improves entry timing.

*Intermediate metrics to test on*

*Plot three forward convergence curves for inward-moving and outward-moving signals and all signals, matched on current z-score.* The trejectory should include mean and quartiles.

*Metrics to calculate and compare with baseline*

- Probability of further divergence over the next 1, 3 and 5 days.
- Maximum adverse excursion in z-score units.
- Probability of reaching the stop before the convergence threshold.

*simple regression model*

Define the inward movement on the signal day:

$$
M_t=|z_{t-1}|-|z_t|
$$

The filter accepts signals where $M_t>0$, assuming the spread remains on the same side of the mean.

For each eligible signal, calculate subsequent direction-adjusted convergence.

$$
C_t(h)= \operatorname{sgn}(z_t)(z_t-z_{t+h})
$$

We want to understand whether the following variable has the prediction power on the convergence level $C_t(h)$.

$$
\mathbf{1}(M_t>0)= \begin{cases} 1 & \text{Converging}\\ 0 & \text{Not converging} \end{cases}
$$

We control some variables:

- Current absolute z-score.
- Formation spread volatility.
- Recent spread volatility.
- Market volatility.
- Time since the initial threshold crossing.

$$
C_t(h)= \alpha+ \beta_1\mathbf{1}(M_t>0) +f(|z_t|) +\gamma^\top X_t +\epsilon_t
$$

$$
\begin{aligned} \gamma^\top X_t={}& \gamma_1\sigma_{\text{formation}}\\ &+\gamma_2\sigma_{\text{recent}}\\ &+\gamma_3 VIX_t\\ &+\gamma_4 \text{DaysSinceCrossing}_t \end{aligned}
$$

Regression respectively for $h = 1, 2, 5, 10, 20, 30$

*Metrics for determining the cost of waiting*

- conformation rate for each spread that reaches the entry threshold
- average waiting time - how much execution is delayed
- z-score sacrified - how much convergence potential is lose
- avoided stop rate - how often waiting avoids continue divergence

## 7. Extra Exit signal: stalled exit

Stalled exit- After ten closes, exit if the spread has made zero or negative progress toward convergence relative to its entry close.

Economic hypothesis: Lack of progress is evidence that the pairs cointergration may weakened. This rule gives a slow but improving position more time while freeing capital from one that moved the wrong way. It can still cut a trade whose recovery starts later.

## 8. Reentry rule:

After a stop loss, allow one same-direction re-entry after a *1σ retreat* from the extreme, with a protective stop 0.5σ beyond that extreme.
