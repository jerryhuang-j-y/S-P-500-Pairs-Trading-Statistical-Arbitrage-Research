## Data preparation and quality checks

### Downloads and ticker identity

Source: [01_1_download_prices.ipynb](../notebooks/01_1_download_prices.ipynb).

Our scope of analysis is from 2015-01-01 to 2026-08-25 for the S&P 500 companies. We first download all companies' tickers that occured in the S&P 500 during the period from the GitHub repository [historical_sp500_constituents](https://github.com/chinobing/historical_sp500_constituents). This repository contains auto renew the list of S&P 500 historical constituents from 1996/01/02 to present. The source contains membership back to 1996. For downloading, we make one combined list of companies seen during our study period.

The ticker format of the GitHub repository is slightly different from the one in Yahoo Finance, which is our main source of historical price. So we change the ticker punctuation to Yahoo Finance's format, for example BRK.B becomes BRK-B.

From the GitHub database, we get in total 737 stock tickers during our study period in the S&P 500. We would then download them from Yfinance for the stock price during our study period. Yfinance may return two levels of column namse, we need only the first level: Open, High, Low, Close, Adj Close, Volume. So we process the column name to make it single indexed. We drop duplicates and drop missing close price column. Then we check whether the data is empty. If so, we report "Yahoo returned no price rows" and output the download report in the [download_report](../data/reports/download_report.csv). We try each download twice to avoid internet problems, if the download does not return data in the first time. We save every nonempty price history, even when it is short.

The exact counts are 737 tickers requested, 616 saved, and 121 unavailable, according to [download_report](../data/reports/download_report.csv). Currently, unavailable histories were logged and excluded from the downloaded dataset; recovery from alternative sources remains unfinished.

#### Problem 1: missing 100 download.

Digging deeper into the 121 unavaliable our of 737 ticker symbols (16.4%), we observed that it is mainly due to the following reasons:

1. company renamed/ ticker change (ABC → COR; ANTM → ELV)\
   The old syhmbol fails, but history may exist under the new symbold. For example, the new price history exist for Cencora and Elevance.
2. Company acquired (ATVI)\
   Microsoft completed its acquisition in 2023. Historical membership remains valid even though the company no longer trades independently.
3. Failure/ distressed delisting (SIVB, FRC)\
   These correspond to banks that failed in 2023—particularly important cases to retain in historical research.
4. Unresolved download failure

If the missing 121 memberships' data is not corrected, it introduces the following biases:

- Survivorship and availability bias: the sample favors companies whose histories remain accessible. Using historical constituents helps, but does not eliminate this bias if unavailable companies are then omitted.

- Pairs-trading risk: excluding failures and acquisitions can remove episodes where previously related stocks diverged sharply. That can make relationships appear more stable and risk smaller.

- Distorted pair selection: missing earlier histories can prevent otherwise eligible companies from entering your formation sample.

Overall, the dataset is stored at data/historical.

### Membership filtering and coverage

#### Problem 2: old ticker problem, 17 coverage still unsolved

I also found a concrete problem in your current files: the raw COR and ELV histories both start in 2015, but their membership-filtered files start only in September 2023 and June
2022, respectively. The filtering matches ticker strings without connecting their earlier identities, ABC and ANTM. Consequently, some historical prices are already downloaded but
are being discarded during filtering.

Sources: [coverage notebook](../notebooks/01_2_membership_and_price_coverage.ipynb), [coverage notes](../reports/coverage_readme.md).

The next step of data cleaning is check if the dataset is complete. That is whether each stock has enough price data while it was in the S&P 500. We test the completeness of each stock price by first calculating the theoretical coverage. This is calculated by the membership period of the S&P 500. So, if a stock entered S&P 500 at 2021-01-01 and exit at 2022-01-01, this stock theoretically should have 252 close data for 252 trading days. Then, we calculate the actual number of close data in our dataset and compare it with the theoritical number to get the coverage. Stocks with coverage higher than 90% are qualified, while those that are lower would be further investigated.

When we run through our dataset, we found that some stocks have coverage more than 100%. This turns out to be a download problem. In the data/historical database, for each stock than occured in the S&P 500 membership, we download the data according to our study period, instead of this stock's actually period. Thus, the raw file may contain prices from before a stock entred the S&P 500 or after it left. Those extra datas can make actual coverage appear higher than the theoretical coverage. It also might make those low coverage stock's coverage higher such that we cannot spot them using our method. Thus, we need to shorten the data.

To shorten the data, we load the historical S&P 500 membership from the same GitHub repository that we used [historical_sp500_constituents](https://github.com/chinobing/historical_sp500_constituents). This dataset also provide the membership time for each ticker. According to the information in the dataset, we create the membership-period file that each ourput only keeps the dates when its ticker belonged to the S&P 500. The shortened version of the data is then stored in the [Fitler_historical](../data/Filter_historical) file. From this point onward, coverage analysisi reads only from [Filter_historical](../data/Filter_historical).

We processed the 737 stocks into the shortened version to the Filter_historical. Then, we calculate the coverage. The expected memberhsip days are calculated by combining the information from the membership and the NYSE trading day information. NYSE trading days is imported from pandas_market_calendars package. The actua coverage is calculated by counting on the number of closed price in our dataset. We run through the dataset and get a list of 17 stocks that have stock coverage below 90%.

![alt text](assets/data_quality/membership_coverage.png)

Diving into those 17 companies, we discovered similar issues when downloading. Every row above is a low-coverage case after membership filtering. These stocks may need a better historical source or manual review before pair selection. The filtered files are also ready for the split-analysis notebook.

`APC` downloaded from Yahoo Finance today is no longer Anadarko Petroleum. Yahoo currently maps `APC` to ARKO Petroleum Corp. a completely different company. ARKO Petroleum only began trading on Nasdaq under `APC` on **February 12, 2026**,

FB becomes META at 2022-06-08. META/historical has the full record of FB+META starting from 2015. So FB can be deleted with META/historical replacing META/Filter_historical.

|  ticker | Historical S&P company     | What's happening now                                                                                                                              | Simple action                   |     |
| ----------- | -------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------- | --- |
| **SPLS**    | Staples                    | `SPLS` has been **reused** by a PIMCO ETF launched in Jan 2026.                                                                                   | Alternate source                |     |
| **SBNY**    | Signature Bank             | Still actually **Signature Bank** on Yahoo, now OTC. Yahoo recognizes the same company.                                                           | Alternate source  |     |
| **NFX**     | Newfield Exploration       | Old ticker disappeared after Encana acquisition; Yahoo still has old articles but no normal active NFX quote.                                     | Alternate source                |     |
| **STI**     | SunTrust Banks             | `STI` now means **Solidion Technology**, an unrelated company.                                                                                    | Alternate source                |     |
| **INFO**    | IHS Markit                 | `INFO` has been **reused**; there is now an ETF using INFO.                                                                                       | Alternate source                |     |
| **CSRA**    | CSRA Inc.                  | Old CSRA disappeared after acquisition; `CSRA` was **reused in Aug 2026** by a Cohen & Steers ETF.                                                | Alternate source                |     |
| **CAM**     | Cameron International      | Old ticker disappeared following the Schlumberger acquisition. Yahoo retains old CAM-related material but not the usable historical quote object. | Alternate source                |     |
| **BBBY**    | Original Bed Bath & Beyond | **Ticker reuse.** The current NYSE `BBBY` is the newer Bed Bath & Beyond/Beyond entity, not the bankrupt historical security in your dataset.     | Alternate source                |     |
| **TE**      | TECO Energy                | `TE` now belongs to **T1 Energy**, formerly FREYR Battery — completely unrelated to TECO.                                                         | Alternate source                |     |
| **EA**      | Electronic Arts            | Same company/ticker. Yahoo clearly still has long historical history ("All" return).                                                              | Alternate source  |     |
| **EQR**     | Equity Residential         | Same company/ticker and Yahoo still carries the security/history.                                                                                 | Alternate source  |     |
| **AVB**     | AvalonBay                  | Same company/ticker and Yahoo still has its long history.                                                                                         | Alternate source  |     |
| **SNDK**    | Old SanDisk                | `SNDK` has been **reused** by the newly independent Sandisk created in 2025. Yahoo describes the current company as incorporated in 2024.         | Alternate source                |     |
| **SCG**     | SCANA                      | Historical US `SCG` disappeared after the Dominion transaction; the old Yahoo identity is no longer normally retrievable by plain `SCG`.          | Alternate source                |     |

#### Find an alternative source for those historical ticker companies.

**Coverage rule:** [TODO: Document the current below-90% flag and justify the threshold.]

| Measure | Result |
| --- | --- |
| Tickers examined | [TODO] |
| Tickers below coverage threshold | [TODO: Previous README reports 17; confirm for this run] |
| Histories successfully corrected or replaced | [TODO] |
| Cases unresolved or excluded | [TODO] |

| Ticker / historical company | Problem | Evidence | Action and final status |
| --- | --- | --- | --- |
| [TODO] | [TODO: Ticker reuse, rename, missing prices, etc.] | [TODO] | [TODO] |

[TODO: Explain alternative-source attempts, checks for correct company identity, and any missing-data or exclusion policy. Distinguish proposed corrections from corrections actually applied.]

### Split and corporate-action analysis

Sources: [split notebook](../notebooks/01_3_stock_split_checks.ipynb), [split notes](../reports/split_analysis_readme.md).

Then, we need to check for split to see if Yfinance handled it correctly. We want to make sure every split is adjusted smoothly such that there are no artificial price changes. For YFinance website, it is suggested that Close is the closing price after adjustments for splits. Adjusted close is the closing price after adjustments for all applicable splits and dividend distributions. Close and Adjusted close are both downloaded in our dataset. For this project, Adjusted close price are selected as the main price benchmark as it also includes dividend distribution. Therefore, it more accurately reflect the overall gain of our strategy from the historical price.

In the notebook, our methodology is to check whether Adjusted closing prices remain reasonably smooth around stock split dates. A large jump around the split date may be a pure natural market behavior. Yet it also might indicate the split is not corrected adjusted. So, we will then manually review those abnormal cases afterwards.

The split dates is from Yahoo Finance, through yf.Ticker(ticker).splits. The program read the Adjusted Close price one trading day before the split day and one trading day after the split day from the 'data/Filter_historical' file. The program then compute the price change. We run through every downloaded stocks and every split days. Overall, we checked for 158 split events.

Our MAX_PRICE_CHANGE is set to be 20%. This threshold is chosen because the smallest common split ratio is 2-for-1, which produces an apparent price change of −50% (or +100% for a reverse split). A 20% threshold sits well below this, providing a safety margin for detection while avoiding false positives from ordinary volatility. Even less common ratios like 5-for-4 (−20%) sit right at the boundary.

In 158 split events the program checked, there are overall 6 events get flagged to review.:

| Ticker | Split Date | Split Factor | Close Before | Close After | Price Change (%) | Smooth |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| EQT | 2018-11-13 | 1.8370 | 17.285431 | 39.374535 | 127.79 | False |
| DHR | 2016-07-05 | 1.3190 | 42.009678 | 67.727325 | 61.22 | False |
| MNST | 2026-08-11 | 2.0000 | 90.360001 | 45.529999 | -49.61 | False |
| XRX | 2017-01-03 | 1.5180 | 12.272588 | 16.891397 | 37.64 | False |
| COL | 2016-06-01 | 0.1000 | 0.150000 | 0.200000 | 33.33 | False |
| VTR | 2015-08-18 | 0.8757 | 48.813263 | 37.305859 | -23.57 | False |

Then, we investigate the six flagged events. There are four kinds of problem here.

The first kind of problem is data-gap artefact. This is the case of EQT, 2018-11-13 (+127.79%). EQT was removed from the S&P 500 effective 2018-11-13 and returned effective 2022-10-03. Local Filter_data file made the two rows adjacent because we only leave the stock price data during its membership of S&P 500. However, the program assumes that the observations immediately before and after a Yahoo `splits` date are consecutive trading days. The assumption does not hold for this case. The compared rows are 2018-11-12 and 2022-10-03, not adjacent trading days. But it was put together in our dataset. And accidentally 2022-10-03 had a split. Thus, this was flagged by the program. This is not an incorrect processing of split. Thus, it does not need further treatment.

![alt text](assets/data_quality/eqt_split.png)

The second kind of problem comes from the problem of the Yahoo Finance dataset. This the case for MNST 2026-08-11 (-49.61%). A genuine 2-for-1 split occurred, but the local Yahoo history mixes adjusted and unadjusted pre-split days. The local Yahoo file is inconsistent around it: August 5 is \$94.46 (unadjusted), August 6 is \$47.08 (adjusted), August 7 reverts to \$90.36 (unadjusted), and August 11 is \$45.53 (adjusted); August 10 is missing altogether. An independent history reports split-adjusted closes of \$47.23, \$47.08, \$45.18, \$45.72, and \$45.53 for August 5, 6, 7, 10, and 11 respectively. This requires another independent source then Yahoo Finance to get alternative data.

![alt text](assets/data_quality/mnst_split.png)

The third kind of problem is the historical ticker problem. This is the case for COL, 2016-06-01 (+33.33%). The intended S&P 500 constituent was Rockwell Collins (NYSE: COL). The file is penny-stock data associated with a Canadian `COL` security 1-for-10 consolidation, not Rockwell Collins. The 10-1 consolidation is the inverse of Yahoo's displayed 0.1 factor. this file should be rejected and, if Rockwell Collins is required, replaced using an identifier-aware historical source.

![alt text](assets/data_quality/col_split.png)

#### where to find alternative sources

The fourth kind of problem is the special corporate action. This is the case for DHR, 2016-07-05 (+61.22%), XRX, 2017-01-03 (+37.64%), and VTR, 2015-08-18 (-23.57%). This comes from the incomplete assumption that every event returned as a split is an ordinary share split. For DHR, Danaher spun off Fortive; Yahoo's `Adj Close` adjustment changes discontinuously. For XRX, Xerox distributed Conduent; Yahoo labels/adjusts the spin-off like a split. Xerox completed the Conduent separation at year-end 2016. Holders received one CNDT share for every five XRX shares, and the two companies traded separately from 2017-01-03. For VTR, Ventas distributed Care Capital Properties and began trading ex-distribution. It was a real ex-distribution price change, while Yahoo's VTR-only adjusted series does not neutralize the value transferred to CCP. A proper return calculation must include the distributed CCP shares (or use a verified total-return series).

![alt text](assets/data_quality/dhr_split.png)

![alt text](assets/data_quality/xrx_split.png)

![alt text](assets/data_quality/vtr_split.png)

#### How to treat with these stock.

[TODO: Explain why a flagged jump is a review signal rather than proof of bad prices. State whether any files were changed and where changes are recorded.]

## GICS classification

Sources: [GICS notebook](../notebooks/01_4_gics_classifications.ipynb), [dataset notes](../data/gics/README.md).

We download the Global Industry Classification Standard (GICS) data for each stock in our database to better pair stocks up during the pairs selection. The GICS structure consists of 11 sectors, 25 industry groups, 74 industries and 163 sub-industries. GICS has four levels: a 2-digit sector, 4-digit industry group, 6-digit industry, and 8-digit sub-industry.

In the pairs selection step, we would use industry groups as a first selection mechanism to screen pairs. Then, we would implement correlation testing and cointergration testing among pairs within the same industry group. Since for two stocks in the same industry, they typically share common fundamental drivers — consumer demand, input costs, regulation, and market sentiment — so their prices tend to be more probably cointegrated. Industry group starts as a good sample space for selecting pairs because they are not too big or to specific. Searching pairs from a too broad sample space take much more computation, as the time complexity is O(n^2). Moreover, it might just take two companies that have statistically conintergrated prices only by pure chance with little economic reasons. That's why we restrict our sample space to industry based level.

Here is a quick estimation. There are in total 616 comapnies in our universe. On average, there are 24.64 (616/25) companies in each industry group, which are about 300 pairs per industry group. This is computationally possible. But if we specify more on 74 industries, there are on average 8.32 companies per each industry. And we may lose potential tradable pairs there. Thus, industry groups are a more appropriate scope for the first screening of pairs selection.

This notebook downloads GICS classifications for the stock universe and saves them separately in `data/gics`.

The public constituent source contains current S&P 500 ticker-to-sub-industry assignments. Each companies's sub industry tag is downloaded through the [Github dataset](https://github.com/datasets/s-and-p-500-companies).Then, for each sub industry ticker, we map it into the GICS code through the following GICS mapping dataset. The GICS mapping for each sub industry is downloaded through the [Github dataset](https://gist.github.com/uknj/c9bcf66ab379a35fcc8758f9a6c86cebFormer).

The problem is that the current open-source GitHub database only contains the current S&P 500 companies' current sub industry information. It doea not contain information for historical comapnies or informations about sub industry changes. A company’s GICS classification can change when its business changes, after a merger or spin-off, or when the GICS system itself is revised. The free source used here provides the current classification, not the classification that was known on each historical date.

Here is another reason why we choose industry groups as the first screening method. The more specified industries or sub industries information can possibly change throughout the development of the company. However, most companies on S&P 500, which are large and mature, do not change from a industry group to another. The change is too radical for a S&P 500 listed company. In fact, there are little major industry group change voluntarily taken by an S&P 500 listed company. The only change of a few companies are due to

| Year     | Change                                                                                                                                                                                                                                                                                                                                                                                        | Impact on Industry Group                                                                                                                                         |
| -------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **2016** | [Real Estate elevated](https://press.spglobal.com/2016-03-08-S-P-Dow-Jones-Indices-And-MSCI-Revisions-To-The-Global-Industry-Classification-Standard-GICS-Structure?asPDF=1#1#1) from an [Industry Group (4040) within Financials to its own Sector (60)](https://www.spglobal.com/spdji/en/documents/additional-material/spdji-the-new-gics-real-estate-sector-and-sp-us-benchmarks.pdf#1#1) | The **Real Estate Industry Group (4040)** was discontinued. A new **Real Estate Industry Group (6010)** was created under the new Sector.                        |
| **2018** | [Telecommunication Services](https://www.spglobal.com/spdji/en/documents/clientservices/gics_press_release-20180111.pdf#1#1) renamed/broadened to [Communication Services](https://www.nasdaq.com/articles/big-tech-sector-shake-put-these-stocks-and-etfs-focus-2018-09-24#1)                                                                                                                | The **Media Industry Group** was **removed** from Consumer Discretionary and **added** to the new Communication Services Sector (renamed Media & Entertainment). |

#### How to solve this issue

If the classification method for the first screen of the companies are changing historically and we use the currently information to approximate the historical information, this invites look-ahead biases: a backtest may group two stocks together using information that was assigned only later.

For now, since we checked that the industry group classification is stable. This project makes the simplifying assumption that each company’s current GICS industry group also applies to its past observations. This keeps the workflow straightforward. Moreover, as the industry group is only our first screening method, results that depend on industry matching is only treated as preliminary.

A future version should use point-in-time GICS history. That dataset would contain a ticker or permanent company identifier, an effective start date, an effective end date, and the GICS code for each period. The backtest could then select the classification that was valid on each date. Sources such as WRDS/Compustat HGIC or FactSet can provide this history, but they require licensed access.

We saved the avaliable companies' GICS code in [ticker_gics file](../data/gics/ticker_gics.csv).

Yet there is another problem: the GitHub data source only contains the current 503 companies' information. Our study universe contains every company occured in S&P 500 during our study time. Thus, there are 113 undocumented data and unmatched tickers. To solve it, it is sufficient to manually search for each company one by one and get the industry group information online. This is because the industry group information is open for public traded companies, especially the more prominent ones on S&P 500. The only problem is there is not a organized dataset. Manually serarch for 113 companies would take up many time. So we try to do it with AI Agent to help us search.

AI Agent searched through and output the unmatched 113 companies' industry group information in the [ticker_gics file](../data/gics/ticker_gics.csv). This turns out to be highly efficient and accurate. The information source of each companies' information is listed in [gics2_gics4_sources.csv](../data/gics/gics2_gics4_sources.csv). Every 113 companies are successfully found by the AI Agent. We manually checked for some companies choosing randomly from each indsutry group, and no mistakes are found. This demonstrates a very efficient way to use AI to gather and organize information quickly.

Now, all GICS_4 codes are downloaded for 616 stocks in our database.

## Research design and pair selection

Source: [Fixed-parameter rolling backtest](../notebooks/02_3_baseline_2.ipynb).

Section 02 uses 3 bp per dollar traded on each leg and credits lagged Treasury interest to flat accounts. The fixed reference uses 18-month formation, 6-month trading, return correlation above 0.8, EG significance 0.01, and entry/exit/stop z-scores 1.5/0.5/4.0. Both regression directions are tested; the passing direction with the lowest EG p-value is retained. Models stay frozen during each trading window, signals fill at the next close, and a stop blacklists the pair until the next window. Capital is allocated equally among selected pairs.

### Evaluation period

The baseline runs through 2026-08-24 without a new search. Formation uses preceding observations only. The initial formation history starts in 2015, and trading begins at the original common evaluation start of 2016-07-01.

### Rolling window

Contiguous six-month trading windows cover every evaluation session once. Each window uses its preceding 18 months for selection and estimation. The final window is shortened at the available data end and positions are liquidated at its final close.

The following research notes retain discussion of earlier defaults and proposed experiments; the YAML configuration and active execution order above define the current run.

### Candidate generation

First, group stocks by the existing four-digit Industry Group Code. As discussed in the GICS download section, this is for less computing and more efficient screening. It also helps screening out unrelated pairs with little economic reasons underlying but pure through randomness.

Then, calculate daily adjusted-close log returns. Here, we are using the log returns of two stocks to calculate Pearson correlation. The Pearson Correlation acts as the second screening before the last Engle-Granger test.

We use Pearson correlation as the second screening as

#### continue here

- Retain correlations strictly greater than 0.8.
- Use formation-window eligibility only. My proposed default is complete, positive prices throughout that 12-month window, with no filling of missing prices.
- Calculate returns before matching observations, so missing dates cannot silently turn daily returns into multi-day returns.

## Trading strategy and validation

### Why essentially zero edge?

We are going to test the following hypothesis in order to see which step failed:

- The spread is genuinely mean-reverting (cointegration is real, not spurious).

- The mean-reversion happens fast enough relative to your holding period.

- The z-score entry/exit thresholds capture the reversion (not too late, not too early).

- The spread's mean and variance are stable between formation and trading.

- You're not trading too many pairs (multiple testing → false positives).

## Parameter grid search

The grid compares rolling backtests over the full evaluation period. Each portfolio pays 3 bp per leg at each fill and earns lagged three-month Treasury interest on idle cash. Rank by annualized net return less annualized compounded Treasury return, divided by annualized volatility. These retrospective rankings leave the fixed Baseline 2 parameters unchanged.

| Parameter | Choices supported by the sources | Interpretation for your project |
|---|---|---|
| `formation_months` | **12** in established empirical studies; **3** in a QuantConnect intraday example | **12** is the clearest literature baseline. Shorter windows represent a more adaptive strategy. |
| `trading_months` | **6** in established empirical studies; **3** in the QuantConnect example; monthly reselection in some public implementations | **6** is the academic benchmark. Your **2** is a reasonable experimental choice, but less directly supported by these examples. |
| `correlation_threshold` | **0\.8–0.9** in implementations that use a correlation prefilter | **0\.8** is defensible, but there is no universal academic cutoff. |
| `eg_significance` | **0\.05** in several cointegration implementations | **0\.05** is a conventional baseline; **0\.01** is a useful stricter comparison. |
| `entry_z` | **2\.0** repeatedly; approximately **2\.33** in the QuantConnect example | **2\.0** has stronger support as a default than your **1\.5**. |
| `exit_z` | Convergence in the classic distance strategy; **0\.5** in several modern implementations | **0** and **0\.5** are useful benchmarks, with different exit behavior. |
| `stop_z` | **3\.0**, **3\.5**, and **4\.0** in public implementations | **3\.0** is a recognizable choice, but there is no standard stop across the literature. |

These are recurring examples, not a statistical survey of all practitioners.

### Authorship, acknowledgments, and license

[TODO: State your contributions and acknowledge any collaborators, tools, or external work as appropriate.]

[TODO: Specify the code license if you choose one, and separately explain data availability and redistribution conditions. Add contact or contribution instructions if you want them.]

### Transaction cost scenarios

Archived notebooks retain the original 5 bps and zero-cost search experiments. Later studies still reference the historical zero-cost strategy. Section 05 introduces after-cost re-entry experiments. Sharpe continues to use the historical Treasury benchmark.

### Annualized excess return

Performance tables include `Annualized Excess Return`: annualized compounded strategy return minus the annualized Treasury benchmark over the same evaluation dates. Values are stored as decimals (0.01 means 1 percentage point). This is the numerator of the existing Sharpe calculation; it is not a separately compounded excess-return series. The field is included even when volatility is zero and Sharpe is undefined.

### Notebook 05_1: sector PCA / DBSCAN / Johansen

Run [`05_1_pca_dbscan_johansen_pairs.ipynb`](../notebooks/05_1_pca_dbscan_johansen_pairs.ipynb), or `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 venv/bin/python scripts/run_pca_dbscan_johansen.py` from the project root. Requires scikit-learn in addition to the baseline dependencies. The notebook compares against the historical zero-cost result; it does not rerun the baseline.

Within each GICS2 sector and formation window, standardize daily log returns (stocks are PCA features), retain at least 80% explained variance, and cluster variance-weighted stock loadings using DBSCAN. Set `min_samples = 2d` and choose `eps` automatically from a normalized chord-distance knee of the sorted neighbor-distance curve. Skip and report sectors with insufficient stocks or no usable knee. Test all within-cluster two-stock combinations using Johansen's sequential trace test at 1%, with BIC-selected 0–10 lagged differences and `det_order=0`.

The new vector execution interface retains Johansen weights and supports more than two constituents; this experiment selects only two-stock baskets. The historical zero-cost dates, original trading rules, zero costs, and equal independent account allocation remain fixed. Fingerprinted artifacts, basket holdings, formation diagnostics, representative k-distance plots, and baseline comparisons go to `outputs/pca_dbscan_johansen_zero_cost/`. Both sector grouping and the selection method change relative to the stored GICS4 baseline. This remains retrospective full-period research.

### Notebook 05_2: three-stock Johansen baskets

[`05_2_three_stock_baskets.ipynb`](../notebooks/05_2_three_stock_baskets.ipynb) changes only basket size relative to notebook 05_1, reusing its exact stored formation-only clusters after validating the data/settings fingerprint. It tests every unique within-cluster triple, accepts Johansen rank exactly one at 1%, and retains three nonzero mixed-sign coefficients normalized to unit gross weight. Original zero-cost execution thresholds, windows, full period, equal independent account allocation, and zero costs are preserved. The stored baseline and two-stock clustering runs provide the comparisons.

Run `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 venv/bin/python scripts/run_basket3_johansen.py --screen-only --workers 8`, then execute the notebook for tables, plots, coverage reports, and streaming accounting checks. The strict full backtest stopped on missing selected-stock prices; the agreed workflow completes all screening and reports full-period performance as unavailable. It does not fill prices, drop affected baskets, or add a delisting rule. Omit `--screen-only` to attempt the strict full backtest and resume completed windows. Exhaustive triples use a numerically checked QR calculation of the same BIC lag scores and batched execution tested against the scalar vector engine. Near-singular designs and nearly tied BIC scores fall back to statsmodels. Completed windows resume automatically.

Outputs are separate under `outputs/pca_dbscan_johansen_basket3_zero_cost/`. Each `windows/XX/` folder stores compressed candidate-test and daily-holdings files, selected vectors, trades, portfolio returns, and checkpoint status. Holdings columns `Units 1`–`Units 3` follow each basket's saved ticker order. Root summaries combine all windows without loading every candidate or holding row into memory. This exhaustive search has no candidate cap or multiple-testing correction and remains retrospective research.
