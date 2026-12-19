"""Measure follow-up after Baseline 2 stops using either signal or execution dates."""

import numpy as np
import pandas as pd

KEYS = ["Window", "A", "B"]


def band(z, threshold):
    return np.abs(z) < threshold if threshold == 4.0 else np.abs(z) <= threshold


def event_statistics(clock, stops, paths, windows, thresholds):
    rows = []
    for event, t in stops.iterrows():
        key = tuple(t[k] for k in KEYS)
        p = paths[key]
        w = windows.loc[t.Window]
        assert (p.index >= w["Trading Start"]).all() and (
            p.index < w["Trading End Exclusive"]
        ).all()
        signal, execution = t["Exit Signal Date"], t["Exit Date"]
        assert pd.notna(signal) and signal < execution
        np.testing.assert_allclose(p.loc[signal, "z"], t["Exit Signal z"], atol=1e-10)
        np.testing.assert_allclose(p.loc[execution, "z"], t["Exit z"], atol=1e-10)
        assert p.loc[signal, "Blacklisted"]
        assert p.loc[p.index >= execution, "Position"].eq(0).all()
        assert p.loc[p.index >= signal, "Blacklisted"].all()
        follow = p.loc[p.index > signal] if clock == "signal" else p.loc[p.index >= execution]
        lag = np.arange(1, len(follow) + 1) if clock == "signal" else np.arange(len(follow))
        signed = np.sign(t["Exit Signal z"]) * follow.z
        r = {
            "Event": event,
            **{k: t[k] for k in KEYS},
            "Pair": " / ".join(sorted([t.A, t.B])),
            "Stop signal": signal,
            "Stop execution": execution,
            "Window end": p.index[-1],
            "Clock": clock,
            "Follow-up observations": len(follow),
            "Remaining sessions after signal": int((p.index > signal).sum()),
            "Stop abs z": abs(t["Exit Signal z"]),
            "Execution abs z": abs(t["Exit z"]),
            "Final abs z": abs(p.z.iloc[-1]),
            "Peak abs z": follow.z.abs().max(),
            "Minimum abs z": follow.z.abs().min(),
            "Stop P&L ($)": t["Net P/L ($)"],
        }
        for h in thresholds:
            label = f"{h:g}"
            hit = np.flatnonzero(band(follow.z.to_numpy(), h))
            crossing = np.flatnonzero((signed < h if h == 4 else signed <= h).to_numpy())
            r[f"Recovered {label}"] = bool(len(hit))
            r[f"First date {label}"] = follow.index[hit[0]] if len(hit) else pd.NaT
            r[f"Lag {label}"] = int(lag[hit[0]]) if len(hit) else np.nan
            r[f"Directional crossing {label}"] = bool(len(crossing))
        r["Never below 4"] = not r["Recovered 4"]
        r["Further divergence >= 1 sigma"] = r["Peak abs z"] >= r["Stop abs z"] + 1
        rows.append(r)
    return pd.DataFrame(rows)


def save_figure(fig, name, directory):
    import matplotlib.pyplot as plt

    fig.tight_layout()
    fig.savefig(directory / (name + ".png"), dpi=150, bbox_inches="tight")
    plt.show()
