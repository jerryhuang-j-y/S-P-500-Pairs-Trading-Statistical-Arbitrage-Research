"""Basket study calculations and figures."""

import json

import numpy as np
import pandas as pd
from IPython.display import display

from baseline import run_baseline
from experiment_books import cluster_agrees, equal_weights, from_books, triple_weights
from risk_free import treasury_daily_returns


def load_reference(root):
    folder = run_baseline(root)
    baseline = pd.read_csv(folder / "portfolio_daily.csv", index_col="Date", parse_dates=["Date"])
    rf = treasury_daily_returns(baseline.index)
    return folder, baseline, rf


def basket_files(root):
    out = root / "outputs"
    fields = ["Date", "Window", "Basket", "Position", "Net Return", "Equity", "Traded Value ($)"]
    return out, fields


def load_memberships(root, out, folder):
    j2 = (
        root
        / json.loads((out / "pca_dbscan_johansen_zero_cost/latest_result.json").read_text())["run"]
    )
    keys = pd.read_csv(folder / "selected_pairs.csv")
    keys["Basket"] = ["|".join(sorted(pair)) for pair in zip(keys.A, keys.B)]
    members = pd.read_csv(j2 / "cluster_members.csv").set_index(["Window", "Ticker"])
    return j2, keys, members


def mark_cluster_agreement(members, keys):
    labels = members[["Sector Code", "Cluster"]].apply(tuple, axis=1).to_dict()
    return keys.assign(**{"Cluster agrees": [cluster_agrees(p, labels) for p in keys.itertuples()]})


def mark_intersection(two, keys):
    two_keys = set(zip(two.Window, two.Basket))
    return keys.assign(**{"Both tests": [key in two_keys for key in zip(keys.Window, keys.Basket)]})


def load_pair_paths(folder):
    audit = pd.read_csv(folder / "pair_daily.csv.gz", parse_dates=["Date"])
    audit["Basket"] = ["|".join(sorted(pair)) for pair in zip(audit.A, audit.B)]
    books = {
        w: frame.pivot(index="Date", columns="Basket", values="Net Return").add(1).cumprod()
        for w, frame in audit.groupby("Window")
    }
    return books


def cluster_portfolios(baseline, books, keys, rf):
    curves = {"Baseline 2": baseline["Net Return"]}
    for rule in ["Cluster agrees", "Both tests"]:
        curves[rule] = from_books(books, equal_weights(keys[keys[rule]]), baseline, rf)
    return curves


def show_selection_counts(keys):
    display(
        keys.groupby("Window").agg(
            Selected=("A", "size"),
            Cluster=("Cluster agrees", "sum"),
            Intersection=("Both tests", "sum"),
        )
    )


def compare_intersection(keys, johansen, baseline, rf, curves, two):
    curves = curves.copy()
    overlap = equal_weights(keys[keys["Both tests"]])
    curves["Johansen on intersection"] = from_books(johansen, overlap, baseline, rf)
    curves["Johansen universe"] = from_books(johansen, equal_weights(two), baseline, rf)
    return curves


def load_ranked_baskets(out):
    top_root = out / "basket3_topk_rank12/041e0caa3818c36bd9ff"
    top50 = top_root / "half_life_top50"
    ranked = pd.read_csv(top50 / "selected_baskets.csv").sort_values(["Window", "Quality Rank"])
    excluded = pd.read_csv(top50 / "excluded_baskets.csv")
    excluded_keys = set(zip(excluded.Window, excluded.Basket))
    return top_root, top50, ranked, excluded_keys


def ranked_selections(ranked, excluded_keys):
    selections = {
        rule: triple_weights(rule, ranked, excluded_keys) for rule in ["top10", "top50", "disjoint"]
    }
    return selections


def load_triple_audits(top50, fields):
    audit = pd.concat(
        [
            pd.read_csv(file, parse_dates=["Date"], usecols=fields)
            for file in sorted((top50 / "windows").glob("*/basket_daily.csv.gz"))
        ]
    )
    return audit


def ranked_portfolios(selections, books, baseline, rf):
    curves = {
        name: from_books(books, selection, baseline, rf)
        for name, (selection, _) in selections.items()
    }
    return curves


def show_ranked_counts(selections):
    display(
        pd.DataFrame(
            {
                name: stats[["Selected", "Names", "Reserved"]].mean()
                for name, (_, stats) in selections.items()
            }
        ).T.round(2)
    )


def verify_zero_cost(top_root, original, selections, baseline, rf):
    for rule in ["top10", "top50"]:
        saved = pd.read_csv(top_root / f"half_life_{rule}" / "portfolio_daily.csv")
        np.testing.assert_allclose(
            from_books(original, selections[rule][0], baseline, rf, 0.0),
            saved["Net Return"],
            atol=2e-11,
        )


def show_window_returns(curves, baseline):
    display((1 + pd.DataFrame(curves)).groupby(baseline.Window).prod().sub(1).round(4))
