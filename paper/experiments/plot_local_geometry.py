"""Render only measurements in local_geometry.json; no legacy data dependency."""

import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


root = Path(__file__).resolve().parents[1]
data = json.loads((root / 'experiments/results/local_geometry.json').read_text())
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False,
                     'axes.spines.right': False, 'figure.dpi': 140})
fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.5), constrained_layout=True)
styles = {'sign': ('#0072B2', 'o'), 'spectral': ('#D55E00', 's')}
for ax, case, title in zip(axes[:2], ['symmetric', 'skew'],
                            ['A: spectral first', 'B: sign first']):
    for method, (color, marker) in styles.items():
        rows = [r for r in data['reversal_summary'] if r['case'] == case and r['method'] == method]
        ax.errorbar([r['batch'] for r in rows], [r['ratio_mean'] for r in rows],
                    yerr=[r['ratio_seed_sd'] for r in rows], color=color, marker=marker,
                    markersize=3, linewidth=1.3, label=method.capitalize())
    ax.axhline(0.9, color='0.4', linestyle=':', linewidth=1)
    ax.set(xscale='log', xlabel='Batch size', ylabel='Relative progress R(B)',
           ylim=(0.82, 1.015), title=title, xticks=[1, 4, 16], yticks=[0.85, 0.9, 0.95, 1.0])
    ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.legend(fontsize=10, loc='lower right')
ax = axes[2]
for pair, color, marker in [('weak_pair', '#0072B2', 'o'), ('strong_pair', '#D55E00', 's')]:
    batches = sorted({r['batch'] for r in data['spectral_coefficient']})
    means, deviations = [], []
    for batch in batches:
        values = [r['scaled_deficit'] for r in data['spectral_coefficient']
                  if r['batch'] == batch and r['pair'] == pair]
        means.append(np.mean(values))
        deviations.append(np.std(values, ddof=1))
    sample = next(r for r in data['spectral_coefficient'] if r['pair'] == pair)
    ax.errorbar(batches, means, yerr=deviations, color=color, marker=marker,
                markersize=4, label=pair.replace('_', ' ').capitalize())
    ax.axhline(sample['coefficient_full'], color=color, linestyle='-', linewidth=0.8)
    ax.axhline(sample['coefficient_variance_only'], color=color, linestyle='--', linewidth=0.8)
ax.set(xscale='log', yscale='log', xlabel='Batch size',
       ylabel='B[1 - R(B)]', title='C: loss vs. variance')
ax.legend(fontsize=10, loc='center right')
ax.text(0.03, 0.85, 'Solid: loss\nDashed: variance',
        transform=ax.transAxes, va='top', fontsize=10)
path = root / 'archive/research_drafts/figures/local_geometry.png'
fig.savefig(path, dpi=220)
print(path)
