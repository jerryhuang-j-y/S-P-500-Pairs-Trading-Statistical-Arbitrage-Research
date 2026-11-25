# Pairs strategy follow-up

The strongest full-period candidate earned **1.435 daily Treasury-excess Sharpe**, with **6.26% CAGR** and **2.26% maximum drawdown** from July 1, 2016 through August 24, 2026. The strongest candidate before August 25, 2023 earned **1.682 Sharpe** over that earlier interval. Both held the same two pairs books and 10% SPY. Their difference was when they moved the pairs budget into bills.

| Portfolio | Full Sharpe | Before Aug 25, 2023 | Final 3 years | Before Aug 25, 2022 | Final 4 years | Full CAGR | Full max drawdown |
|---|---:|---:|---:|---:|---:|---:|---:|
| Full-period winner, prior-return funding rule | **1.435** | 1.587 | **0.992** | **1.780** | 0.814 | 6.26% | 2.26% |
| Early-period winner, Treasury-yield funding rule | 1.419 | **1.682** | 0.545 | **1.780** | 0.773 | 6.22% | 2.14% |
| Same two pairs books and SPY, always funded | 1.199 | 1.587 | 0.132 | **1.780** | 0.335 | 5.87% | 2.26% |
| Best full-period pairs and bills, zero SPY | **1.241** | 1.502 | −0.159 | 1.695 | 0.341 | 5.22% | 2.58% |
| Best early pairs and bills, zero SPY | 1.220 | **1.636** | −0.639 | 1.695 | 0.286 | 5.19% | 1.88% |
| Published 70% pairs / 30% SPY, daily weights | 0.791 | 0.866 | 0.585 | 1.012 | 0.401 | 7.03% | 10.11% |
| Published funded EG pairs | 0.229 | 0.716 | −0.956 | 1.058 | −0.804 | 3.10% | 4.50% |
| SPY buy-and-hold | 0.760 | 0.653 | 1.086 | 0.721 | 0.837 | 15.45% | 33.72% |

All Sharpes use daily excess return against the same lagged three-month Treasury accrual. The 0.929 grid figure in the earlier presentation uses a zero hurdle. The new full-period winner had lower CAGR and lower volatility than the published 70/30 portfolio. Its 2.59% annual volatility compares with 5.77% for 70/30.

## The two strategies

At each January and July reset, allocate 10% of capital to SPY. When the pairs budget is fully funded, allocate **45% to each of two independently accounted pairs books**. Within each book, give every represented GICS industry group an equal budget, then split that budget equally across its selected pairs. Keep the holdings fixed within each trade. Each stock leg starts at half of gross trade value. The EG hedge coefficient still determines the spread signal.

- **Wide-entry book.** Use the existing 18-month formation, six-month trading window, within-industry return correlation above 0.8 and 1% EG test. Enter at a signal magnitude of at least 2.5σ and below the 5σ stop.
- **Correlation-confirmed book.** Use the same formation and exit rules. Take the original 1.5σ entries and retreat re-entries only when the two stocks’ trailing 21-session return correlation through the signal close is at least 0.60. Skip a rejected paper trade until the next entry event.
- **Shared exits.** Execute at the close following the signal, exit on convergence to zero, apply the 5σ ordinary stop, and retain the original one-time 1σ retreat re-entry and its protective stop. Liquidate all open positions at the last close of each trading window. Flat accounts earn the bill accrual. The two books can hold the same pair and each pays its own trading costs.

**Full-period funding rule.** Track the daily returns of the fully funded 50/50 pairs mixture on paper, including fees and idle cash interest. At each half-year reset, fund it only when its mean daily excess return over the preceding 252 sessions is positive. Start fully funded during warm-up. Otherwise allocate the whole 90% pairs budget to bills and continue tracking the paper mixture.

**Early-period funding rule.** At each reset, if the last available three-month Treasury yield is at least 3%, split the 90% budget evenly between pairs and bills. The portfolio then starts the window at 22.5% in each pairs book, 45% in bills and 10% in SPY. Below 3%, fund both books in full. The rule first halved exposure in January 2023. Before August 25, 2022, both funding rules and the always-funded mixture held the same positions and tied at 1.780. The four-year cutoff supplies no evidence for preferring one funding rule.

## Which individual changes helped?

| One change from the published funded EG book | Full Sharpe | Before Aug 25, 2023 | Final 3 years | Round trips |
|---|---:|---:|---:|---:|
| Published sizing and orders | 0.229 | 0.716 | −0.956 | 275 |
| Balance leg sizes by formation stock volatility | **0.613** | 0.976 | −0.324 | 275 |
| Balance leg sizes by estimated market beta | 0.580 | 0.982 | −0.487 | 275 |
| Enter with equal long and short dollars | 0.562 | 0.986 | −0.580 | 275 |
| Require an inward move on the entry signal day | 0.540 | 0.672 | 0.048 | 47 |
| Raise the entry threshold from 1.5σ to 2.5σ | 0.469 | 0.927 | −0.507 | 187 |
| Give each represented industry an equal budget | 0.453 | 0.969 | −0.974 | 275 |
| Exit after ten closes if the spread has made no progress | 0.373 | 0.649 | −0.521 | 275 |
| Require recent stock-return correlation of at least 0.60 | 0.296 | 0.815 | −0.951 | 256 |

The strongest isolated hedge was volatility balancing. Equal dollars paired well with industry budgeting. Restoring the EG hedge in both final books reduced full Sharpe from 1.435 to 1.173. Restoring equal pair budgets reduced it to 1.119. Removing the return-based funding rule reduced it to 1.199 and late Sharpe from 0.992 to 0.132. These comparisons recompute the funding decision on the changed paper book.

Lowering the formation correlation threshold to 0.7 increased the trade count from 275 to 680 and reduced full Sharpe to −0.433. Quarterly resets earned −0.402, and a 12-month formation earned −0.829. An independent rolling 63-session spread signal earned −0.006 against 0.100 for the matched frozen-spread permanent-stop control. The executed notebook includes all 27 individual alternatives, including split performance and trade counts. [Individual results](../outputs/pairs_strategy_experiments/individual_changes.csv)

## What earned the late return?

The full-period return rule funded pairs through 2023, switched them off in January 2024, and kept them off through the August 2026 endpoint. **The late result rested on one exit from pairs.** There was no subsequent reactivation in this sample to test whether the rule could recognize a recovery. Across the final three years, 90% bills and 10% SPY earned 1.083 Sharpe, compared with 0.992 for the winner. The pairs exposure remaining before the switch cost about 0.07 percentage points per year relative to that matched control. Over the full sample, pairs added 2.45 points per year against the same control. Excluding 2020–22, the full winner still earned 1.147 Sharpe, compared with 1.071 for bills plus the same SPY allocation.

At a half-year reset SPY buys at the first close and sells at the last close, paying fees on both transactions. The published daily-weight blend reproduced 0.791 using its original convention. Giving the published 70/30 book the new half-year trading convention yielded 0.777. The early and late cutoffs are reporting dates. They play no role in generating trades.

## How much confidence does the search support?

The comparison covers **2,550 sessions, 21 half-years, 74 pairs/cash templates and five SPY weights**, yielding 370 candidate portfolios. These histories overlap. The search began with individual changes, crossed promising ideas, then tried a mixture of the two best fixed books with three existing cash rules. Both the earlier grid selection and the choice of follow-up experiments used information from this history. Selecting the early winner on pre-cutoff Sharpe only still inherits that research history.

| Check | Full-span or matched-period Sharpe | Final-three-year Sharpe |
|---|---:|---:|
| Full winner, 3 bp fee, full bill accrual, zero borrow | 1.435 | 0.992 |
| Same rule, 5 bp fee, 1% annual borrow | 1.341 | 0.964 |
| Same rule, 5 bp fee, 1% borrow, half yield on idle and reserved cash | 1.017 | −0.247 |
| Highest preceding Sharpe, reselected semiannually from July 2019 | 1.035 | 0.479 |
| July 2019 selection frozen thereafter | 0.961 | 0.138 |
| Published 70/30, matched July 2019 onward | 0.738 | 0.585 |

The chronological selector only saw returns through the previous window when it chose a portfolio. Against the published 70/30 blend, the full winner gained 0.644 Sharpe. A paired 63-session block bootstrap gave a fixed-comparison 95% interval of +0.230 to +0.985. Accounting for the largest estimation error across the 370 tested portfolios gave a **one-sided 95% lower bound of −0.312** for the same improvement. Earlier searches remain outside that adjustment. The data support carrying both fully specified strategies into forward evaluation with their original rules frozen.

The base case assumes simultaneous adjusted-close fills, 3 bp per dollar traded, zero borrow, and full bill accrual on idle or reserved balances. The half-yield sensitivity reduces interest on both categories and continues to benchmark at the full yield. Historical constituent coverage, static classifications, the final shortened window, and lack of actual locates or fills also limit inference. Earnings-event exclusions, execution capacity at simultaneous closing prices, and security-specific borrow costs remain open questions for point-in-time data.

Open the executed notebook for the full rule catalog, relative-wealth and rolling-Sharpe charts, paired intervals, switches, and reproducible CSV exports. [Notebook 22](../notebooks/22_pairs_strategy_experiments.ipynb) · [Experiment code](../src/pairs_strategy_experiments.py)
