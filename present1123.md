## Full grid search with trading cost of 3bps per lag and post-stop reentry

grid:
  formation_months: [6, 12, 18]
  trading_months: [3, 6, 12]
  correlation_threshold: [0.8, 0.7]
  eg_significance: [0.01]
  entry_z: [1.5, 2.0, 2.5, 3.0]
  exit_z: [0.0, 0.5]
  stop_z: [3.0, 4.0, 5.0]
  reentry_method: [retreat_1, retreat_0.5, quadratic]
backtest:
  end_exclusive: '2026-08-25'
  cost_bps_per_leg: 3.0
  initial_capital: 100000.0
  output_root: outputs/reentry_grid_search
  max_workers: 4

Result:

 	formation_months	trading_months	correlation_threshold	eg_significance	entry_z	exit_z	stop_z	Method	Return / Volatility	Annualized Return	Annualized Volatility	Maximum Drawdown	Number of Trades	Re-entry Trades
0	18	6	0.800000	0.010000	3.000000	0.500000	4.000000	1σ retreat	0.929	1.71%	1.84%	3.99%	172	54
1	18	6	0.800000	0.010000	2.500000	0.500000	4.000000	1σ retreat	0.927	1.98%	2.13%	4.16%	210	54
2	18	6	0.800000	0.010000	3.000000	0.500000	5.000000	1σ retreat	0.910	1.79%	1.96%	3.63%	157	38
3	18	6	0.800000	0.010000	3.000000	0.500000	4.000000	Quadratic	0.908	1.65%	1.82%	4.20%	185	67
4	18	6	0.800000	0.010000	2.500000	0.500000	5.000000	1σ retreat	0.905	2.03%	2.25%	3.43%	195	38

Although all of the return is worse than treasury yield, the best result is predominatly concentrated around:

formation_months = 18
trading_months = 6
correlation_threshold = 0.80
eg_significance = 0.01
entry_z = 3 / 2.5
exit_z = 0.5
stop_z = 4.0 / 5.0
Method = 1σ retreat

This also aligns with the previous grid search with blacklisting mechanism and the grid search with no trading cost.

best_sharpe_zero_cost hyperparamteres:
parameters:
  formation_months: 18
  trading_months: 6
  correlation_threshold: 0.8
  eg_significance: 0.01
  entry_z: 1.5
  exit_z: 0.5
  stop_z: 4.0

In later investigation, we will use the best grid search result as the baseline.

## Biggest problem: strategy fail short in the last three years.

| Best Treasury-relative grid configuration | Before Aug 25, 2023 | Aug 25, 2023 onward |
|---|---:|---:|
| Strategy annualized return after fees | 3.04% | −0.25% |
| Treasury annualized return | 1.53% | 4.59% |
| Annual fee drag | 0.24% | 0.20% |
| Strategy return with full Treasury yield on flat accounts | 3.76% | 1.53% |

![alt text](image.png)

### 1. The spread stopped reliably moving back after you could enter

| Period | Annualized gross trading return | Sharpe after fees, cash interest, and Treasury benchmark |
|---|---:|---:|
| 2020–2022 | +7.45% | +1.71 |
| Rest of the pre-split period | +0.27% | −0.47 |
| Aug 25, 2023 onward | −0.01% | −0.96 |

For individual pairs:
| Entry period | Qualifying fills | Average gross pair return over the next 20 sessions |
|---|---:|---:|
| 2020–2022 | 95 | +0.90% |
| Other pre-split dates | 113 | −0.01% |
| After the split | 46 | −0.19% |

During 2020–2022, the strategy entered larger dislocations and, on average, the two prices subsequently converged. The estimated gain available if the spread fully returned to its formation mean averaged about 4.21% of gross pair capital at those fills, versus 2.72% late. More importantly, even the smaller late opportunities tended to move against the position over the next 20 sessions.

### 2. Successful reversions paid less, and more positions ran out of time

Across the full early period, 103 of 224 trades reached a mean-reversion exit, about 46%. Late, only 16 of 51 did, about 31%. Average holding time rose from 38 to 45 sessions, while the overall trade win rate fell from 61% to 49%.

I also attributed each day’s actual portfolio P&L to the trade that generated it:

| Eventual exit reason | Early contribution per year | Late contribution per year |
|---|---:|---:|
| Mean-reversion exit | +5.34 percentage points | +2.81 percentage points |
| Forced exit at end of trading window | +0.16 | −0.73 |
| Ordinary stop-loss | −2.31 | −1.98 |
| Stop after re-entry | −0.15 | −0.31 |


### 3. The selection screen supplied fewer opportunities

The average eligible universe grew from about 399 to 457 stocks. Yet the number of within-industry pairs clearing your 0.8 correlation threshold fell from 255 to 178, and the average number ultimately selected fell from 8.7 to 5.1. Banks and real estate investment trusts together grew from 23% to 60% of active capital-days.

Some earlier sources of profit disappeared entirely. Transportation pairs contributed 2.16 portfolio percentage points per year during 2020–2022 and had no late trading contribution. But changing industries explains only part of the deterioration.

### 4. Higher Treasury yields explain about a third of the decline

annualized average excess return fell from +2.22% to −2.92%, a deterioration of 5.15 percentage points

### 5. Experiment: allowed the strategy to trade only if its preceding 252 sessions of simulated excess returns were positive

| Same evaluation dates, July 2017 onward | Always trade | Use the prior-year rule |
|---|---:|---:|
| Early Sharpe | +0.86 | +0.67 |
| Late Sharpe | −0.96 | −0.21 |
| Full matched-period Sharpe | +0.29 | +0.52 |

the 95% block-bootstrap interval for its Sharpe improvement was −0.16 to +0.65

# Independent experiement in different configurations

## earning interest on flat account

The grid winner held 44.1% of opening equity in flat pair accounts on an average day. If pay interest on these account, the results improves cleanly.

| Strategy and financing assumption | Full period | Aug 25, 2023 onward |
|---|---:|---:|
| Grid winner, zero interest | −0.10 | −1.54 |
| Grid winner, half Treasury yield on flat accounts | +0.07 | −1.25 |
| Grid winner, full Treasury yield on flat accounts | +0.23 | −0.96 |
| Original training-selected rules, full yield | +0.19 | −0.91 |
| Same rules, full yield and 1% annual stock borrow | +0.10 | −1.00 |
| Rolling 63-session spread estimate, full yield | +0.13 | −0.40 |

## Captial Allocation: changing the porpotion to buy and short improves performance

The strongest improvement came from keeping the Engle–Granger signal and changing how much to buy and short.

| Sizing on the same 275 trades | Annualized return | Full Sharpe | Early Sharpe | Late Sharpe | Max drawdown |
|---|---:|---:|---:|---:|---:|
| Original EG hedge | 3.10% | 0.229 | 0.716 | −0.956 | 4.50% |
| Kalman hedge at entry | 3.23% | 0.274 | 0.762 | −0.920 | 4.47% |
| Equal dollars long and short at entry | 4.00% | 0.562 | 0.986 | −0.580 | 4.03% |

Engle–Granger estimates how the two log prices moved together during formation. The original strategy uses that estimate twice: first to decide whether the spread is unusually wide, then to size the trade. Kalman keeps the first decision and updates the second using recent prices. Equal-dollar sizing also keeps the first decision, but starts every trade with zero net dollar exposure. In the example, the original trade starts $1,112 net long, Kalman starts $526 net long, and equal-dollar starts at $0. Equal dollars can still leave market risk if the two stocks respond differently to the market.

But equal dollars won only 12 of 21 windows, and the estimated annual return advantage of 0.87 percentage points had a 95% block interval of −0.19 to +2.08.

## Mixing Pairs trading and SP500 Portfolio produce better performance 

![alt text](image-1.png)

| Pairs / SPY | Jul 2016–Dec 2022 | Full period | Jan 2020–Dec 2022 |
|---|---:|---:|---:|
| 0/100 · SPY alone | 0.610 | 0.760 | 0.387 |
| 50/50 | 0.763 | 0.788 | 0.645 |
| 70/30 | 0.927 | 0.791 | 0.942 |
| 80/20 | 1.062 | 0.756 | 1.217 |
| 90/10 | 1.187 | 0.603 | 1.589 |
| 100/0 · Pairs alone | 1.037 | 0.229 | 1.709 |

- Oil. A small allocation helped. On the 2,480 sessions with usable Brent data, 95% pairs / 5% Brent earned 0.435, versus 0.325 for pairs and 0.296 for Brent. Correlation was slightly negative in both early periods and +0.022 over the full period. This uses spot-price changes; an investable futures portfolio would have different returns.

## sizing the legs by their formation volatility produced the largest standalone gain, raising Sharpe from 0.229 to 0.613

Equal-dollar sizing reached 0.562

## widening entry from 1.5σ to 2.5σ reached 0.469

## giving each industry an equal capital budget reached 0.453

## 