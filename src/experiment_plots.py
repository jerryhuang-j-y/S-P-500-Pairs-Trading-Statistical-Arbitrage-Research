"""Window-level diagnostics shared by Section 06."""

import matplotlib.pyplot as plt


def plot_window_changes(changes, ylabel="Window return minus Baseline 2", *, figsize=(12, 4)):
    changes.plot.bar(figsize=figsize, ylabel=ylabel)
    plt.axhline(0, color="black", linewidth=0.6)
    plt.show()
