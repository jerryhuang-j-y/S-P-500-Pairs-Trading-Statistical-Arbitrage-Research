"""Issuer study calculations and figures."""

import pandas as pd
from IPython.display import display


def issuer_scenarios(baseline, class_portfolio):
    curves = {"Baseline 2": baseline["Net Return"]}
    for label, borrow in [("Share classes", 0.0), ("With borrow", 0.01)]:
        curves[label], eligible = class_portfolio(1.0, borrow)
    return curves, eligible


def show_eligibility(issuers, eligible):
    display(
        pd.Series(issuers, name="Tickers")
        .to_frame()
        .join(eligible.Issuer.value_counts().rename("Eligible windows"))
        .fillna(0)
    )


def omit_issuers(eligible, class_portfolio):
    omitted = {name: class_portfolio(1.0, 0.01, omit=name)[0] for name in eligible.Issuer.unique()}
    return omitted
