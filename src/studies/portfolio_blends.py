"""Performance of the historical pairs and factor portfolios."""

import numpy as np


def risk_metrics(excess):
    """Annualize daily arithmetic excess returns using the allocation study convention."""
    mean = excess.mean()
    volatility = excess.std(ddof=1)
    return {
        "Excess return %/yr": 100 * 252 * mean,
        "Excess vol %/yr": 100 * np.sqrt(252) * volatility,
        "Sharpe": np.sqrt(252) * mean / volatility,
    }
