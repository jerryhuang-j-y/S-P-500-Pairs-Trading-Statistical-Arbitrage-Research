"""Shared equity, drawdown and cluster diagnostics for the basket studies."""

import json

import matplotlib.pyplot as plt
import numpy as np


def plot_equity(frames, initial, output, title, *, figsize=(12, 8), legend_size=None):
    fig, axes = plt.subplots(2, 1, figsize=figsize, sharex=True)
    for label, frame in frames:
        axes[0].plot(frame.index, frame["Equity"], label=label)
        peak = frame["Equity"].cummax().clip(lower=initial)
        axes[1].plot(frame.index, 100 * (frame["Equity"] / peak - 1), label=label)
    axes[0].set(ylabel="Portfolio equity ($)", title=title)
    axes[1].set(ylabel="Drawdown (%)", xlabel="Trading date")
    for ax in axes:
        ax.legend(fontsize=legend_size)
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "baseline_comparison.png", dpi=150)
    plt.show()


def plot_distances(examples, sectors, diagnostics, output):
    fig, axes = plt.subplots(len(examples), 3, figsize=(15, 4 * len(examples)), squeeze=False)
    for row, window_id in enumerate(examples):
        details = json.loads((diagnostics / f'diagnostics_window_{window_id:02d}.json').read_text())
        available = sectors[(sectors['Window'] == window_id)].sort_values(
            'Eligible Stocks', ascending=False
        )
        codes = [c for c in available['Sector Code'] if 'distances' in details[c]][:3]
        for col in range(3):
            ax = axes[row, col]
            if col >= len(codes):
                ax.text(
                    0.5,
                    0.5,
                    'No additional usable distance curve',
                    ha='center',
                    transform=ax.transAxes,
                )
                ax.set_axis_off()
                continue
            sector = codes[col]
            detail = details[sector]
            curve = np.array(detail['distances'])
            info = available[available['Sector Code'] == sector].iloc[0]
            ax.plot(np.arange(1, len(curve) + 1), curve)
            if detail['knee'] is not None:
                k = detail['knee']
                ax.scatter(k + 1, curve[k], color='crimson', label=f'eps={curve[k]:.4f}')
                ax.axhline(curve[k], color='crimson', alpha=0.4)
                ax.legend()
            ax.set(
                title=f'Window {window_id}, sector {sector}\nd={info["Dimension"]}, min_samples={info["Min Samples"]}; {info["Status"]}',
                xlabel='Stocks sorted by k-distance',
                ylabel='Euclidean loading distance',
            )
            ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / 'representative_k_distances.png', dpi=150)
    plt.show()
