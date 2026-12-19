"""Industry study calculations and figures."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from matplotlib.ticker import PercentFormatter

from allocation_analysis import concentration
from allocation_experiments import INDUSTRY_BUDGETS
from experiment_metrics import sharpe


def industry_capital(windows2):
    control2 = "Baseline 2"
    start = windows2.set_index("Window")["Initial Capital"]
    capital2 = start.iloc[0]
    return control2, capital2


def check_industry_weights(runs2):
    industry_totals = (
        runs2[INDUSTRY_BUDGETS][3].groupby(["Window", "Industry Group"])["Weight"].sum()
    )
    np.testing.assert_allclose(
        industry_totals, 1 / industry_totals.groupby(level="Window").transform("size")
    )
    print("Verified Baseline 2 daily accounts, Sharpe ratio and equal industry budgets.")


def plot_industry_returns(control2, runs2, capital2, out2):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    for label, color in [(control2, "#333333"), (INDUSTRY_BUDGETS, "#843fa1")]:
        equity = runs2[label][0].Equity
        axes[0].plot(equity / capital2 - 1, label=label, color=color)
        axes[1].plot(equity / equity.cummax().clip(lower=capital2) - 1, label=label, color=color)
    for ax, title in zip(
        axes, ["Cumulative return after costs and interest", "Drawdown from portfolio peak"]
    ):
        ax.set_title(title)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.grid(alpha=0.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out2 / "equal_industry_budgets.png", dpi=160, bbox_inches="tight")
    plt.show()


def industry_budgets(runs):
    portfolio, _, stats, _ = runs[INDUSTRY_BUDGETS][:4]
    return portfolio, 1 + stats.set_index("Window")["Return"]


def contribution_summary(t, window_impact):
    pairs = t.groupby("Pair")["Impact $"].sum().sort_values(ascending=False)
    summary = pd.DataFrame(
        {
            "Trades": concentration(t["Impact $"]),
            "Traded pairs": concentration(pairs),
            "Windows incl. interest": concentration(window_impact),
        }
    ).T
    return pairs, summary


def rank_trades(t):
    group, pnl = "Industry Group", "Net P/L ($)"
    ranked = t.sort_values("Impact $", ascending=False)
    cols = [
        "Window",
        "Pair",
        group,
        "Entry Date",
        "Base weight",
        "Weight",
        pnl + "_base",
        "Direct $",
        "Impact $",
    ]
    return ranked, cols


def show_contribution_summary(summary):
    fmt = {
        "Helped": "{:.0f}",
        "Hurt": "{:.0f}",
        "Flat": "{:.0f}",
        "To reach 50%": "{:.0f}",
        "Top 1 / gains": "{:.1%}",
        "Top 5 / gains": "{:.1%}",
        "Gains $": "{:,.0f}",
        "Offsets $": "{:,.0f}",
        "Top 5 $": "{:,.0f}",
    }
    display(summary.style.format(fmt))


def show_extremes(ranked, cols):
    pnl = "Net P/L ($)"
    print("Five largest positive and five largest negative trade impacts")
    extremes = pd.concat([ranked.head(), ranked.tail().iloc[::-1]])[cols].copy()
    extremes["Entry Date"] = extremes["Entry Date"].dt.date
    display(
        extremes.style.hide(axis="index").format(
            {
                "Base weight": "{:.1%}",
                "Weight": "{:.1%}",
                pnl + "_base": "{:,.0f}",
                "Direct $": "{:+,.0f}",
                "Impact $": "{:+,.0f}",
            }
        )
    )


def pair_contributions(t):
    pair_table = (
        t.groupby("Pair")
        .agg(
            Trades=("Pair", "size"),
            Windows=("Window", "nunique"),
            Direct=("Direct $", "sum"),
            Impact=("Impact $", "sum"),
        )
        .sort_values("Impact", ascending=False)
    )
    return pair_table


def show_pair_contributions(pair_table):
    print("Top five pairs by contribution to ending wealth ($)")
    display(pair_table.head().style.format({"Direct": "{:+,.0f}", "Impact": "{:+,.0f}"}))


def show_budget_effects(t):
    direction = np.select(
        [t.Weight > t["Base weight"] + 1e-8, t.Weight < t["Base weight"] - 1e-8],
        ["Increased", "Reduced"],
        default="Unchanged",
    )
    display(
        t.groupby(pd.Index(direction, name="Budget"))["Impact $"]
        .agg(["size", "sum"])
        .rename(columns={"size": "Trades", "sum": "Net impact ($)"})
        .round(2)
    )


def restore_industry_windows(window_impact, portfolio2, balanced, capital2, rf2, gap):
    best = window_impact.nlargest(5).index
    tests = []
    for k in [0, 1, 3, 5]:
        replace = portfolio2.Window.isin(best[:k])
        returns = balanced["Net Return"].where(~replace, portfolio2["Net Return"])
        tests.append(
            {
                "Windows reset": k,
                "IDs": ", ".join(map(str, best[:k])) or "None",
                "Advantage $": capital2 * (1 + returns).prod() - portfolio2.Equity.iloc[-1],
                "Sharpe": sharpe(returns, rf2),
            }
        )
    stress = pd.DataFrame(tests)
    np.testing.assert_allclose(stress.iloc[0]["Advantage $"], gap)
    return stress


def show_industry_stress(stress):
    print(
        "Use equal pair weights in the best windows and compound again. All trading dates are retained."
    )
    display(stress.style.hide(axis="index").format({"Advantage $": "{:+,.2f}", "Sharpe": "{:.4f}"}))


def plot_industry_impact(pairs, window_impact):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for ax, values, title in [
        (axes[0], pd.concat([pairs.head(5), pairs.tail(5)]), "Five strongest and weakest pairs"),
        (axes[1], window_impact, "Trading windows including interest"),
    ]:
        values.plot.barh(ax=ax, color=np.where(values >= 0, "#11796b", "#bc5939"))
        ax.invert_yaxis()
        ax.axvline(0, color="0.3", lw=0.8)
        ax.set(title=title, xlabel="Contribution to ending wealth ($)")
        ax.grid(axis="x", alpha=0.2)
    plt.show()


def cluster_returns(window_impact, clusters, growth, windows2):
    clusters["Impact $"] = window_impact
    clusters["Return change"] = growth - 1 - windows2.set_index("Window")["Cumulative Return"]


def concentration_stages(clusters):
    stage = pd.DataFrame(
        {
            "Actual HHI": [
                clusters["Screen HHI"].mean(),
                clusters["Selected HHI"].mean(),
                clusters["Selected HHI"].mean(),
            ],
            "Random HHI": clusters[["Random screen size", "Random screened", "Random eligible"]]
            .mean()
            .to_numpy(),
        },
        index=["Correlation vs eligible", "Cointegration vs screened", "Combined vs eligible"],
    )
    stage["Excess"] = stage["Actual HHI"] - stage["Random HHI"]
    return stage


def show_selection_effects(stage, clusters):
    display(stage.style.format("{:.3f}"))
    print(
        "Windows above the random benchmark at the correlation and cointegration stages, respectively"
    )
    print(
        (clusters["Screen HHI"] > clusters["Random screen size"] + 1e-6).sum(),
        (clusters["Selected HHI"] > clusters["Random screened"] + 1e-6).sum(),
        "out of",
        len(clusters),
    )
    print(f"Average capital moved per window {clusters.Moved.mean():.1%}")


def show_industry_cases(clusters):
    case_cols = [
        "Start",
        "Pairs",
        "Groups",
        "Largest group",
        "Count",
        "Base share",
        "Equal share",
        "Most used",
        "Uses",
        "Moved",
        "Return change",
        "Impact $",
    ]
    print("Largest reallocations. Most used counts the most frequent stock in the entire window.")
    display(
        clusters.nlargest(7, "Moved")[case_cols].style.format(
            {
                "Base share": "{:.1%}",
                "Equal share": "{:.1%}",
                "Moved": "{:.1%}",
                "Return change": "{:+.2%}",
                "Impact $": "{:+,.0f}",
            }
        )
    )


def plot_cluster_weights(clusters):
    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(12, 6), layout="constrained")
    xw = clusters.index.to_numpy()
    axes[0].bar(
        xw, clusters["Base share"], color="#c6b2dc", label="Largest group under equal pair weights"
    )
    axes[0].bar(
        xw,
        clusters["Equal share"],
        color="#514677",
        label="Same group under equal industry budgets",
    )
    axes[0].legend(ncol=2)
    axes[0].set(ylabel="Opening weight", ylim=(0, 1.1))
    axes[1].bar(
        xw,
        clusters["Return change"],
        color=np.where(clusters["Return change"] >= 0, "#11796b", "#bc5939"),
    )
    axes[1].set(ylabel="Window return difference", xlabel="Trading window", xticks=xw)
    for ax in axes:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
        ax.axhline(0, color="0.3", lw=0.7)
    plt.show()


def industry_risk_summary(clusters, risk):
    changed = clusters.Moved.gt(1e-8)
    risk_summary = (
        risk.loc[risk.Window.isin(clusters.index[changed])]
        .groupby("Method")
        .mean()
        .drop(columns="Window")
    )
    vols = risk.pivot(index="Window", columns="Method", values="Volatility")
    clusters["Vol change"] = vols.Industry - vols["Baseline 2"]
    return changed, risk_summary


def save_industry_risk(clusters, out2, risk):
    clusters.to_csv(out2 / "industry_windows.csv")
    risk.to_csv(out2 / "industry_variance.csv", index=False)


def show_industry_risk(risk_summary, changed, window_impact, clusters):
    display(
        risk_summary.style.format("{:.3f}").format("{:.2%}", subset=["Volatility", "Largest pair"])
    )
    print(
        f"Of {changed.sum()} changed windows, {(window_impact[changed] > 0).sum()} improved returns and "
        f"{(clusters.loc[changed, 'Vol change'] < 0).sum()} reduced volatility."
    )


def plot_industry_risk(clusters):
    xw = clusters.index.to_numpy()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(
        xw,
        clusters["Vol change"] * 100,
        color=np.where(clusters["Vol change"] > 0, "#bc5939", "#11796b"),
    )
    ax.set(
        xticks=xw,
        xlabel="Trading window",
        ylabel="Change in annualized volatility (pp)",
        title="How industry budgeting changed volatility relative to Baseline 2",
    )
    ax.axhline(0, color="0.3", lw=0.8)
    plt.tight_layout()
    plt.show()
