"""Plot saved local results; no training claims or recomputed measurements."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
author = json.loads((root / 'experiments/results/soap_epsilon_control.json').read_text())
joint = json.loads((root / 'experiments/results/soap_joint_memory.json').read_text())
hb = json.loads((root / 'experiments/results/hyperball_state_probe.json').read_text())
plt.rcParams.update({'font.size': 9, 'axes.spines.top': False, 'axes.spines.right': False})
fig, axs = plt.subplots(2, 2, figsize=(8.1, 5.5), constrained_layout=True)
blue, orange, green = '#245A81', '#C66520', '#28816D'

ax = axs[0, 0]
for method, label, color, marker in [('soap', 'SOAP', blue, 'o'),
                                     ('klsoap', 'KL-SOAP', green, 'x')]:
    s = next(s for s in author['summary'] if s['case'] == 'positive_amplitude'
             and s['method'] == method and s['mode'] == 'batch_coupled_history')
    c = [r for r in s['curves'] if r['batch'] <= 1024]
    ax.errorbar([r['batch'] for r in c], [r['ratio_mean'] for r in c],
                yerr=[r['ratio_seed_sd'] for r in c], color=color, marker=marker,
                markersize=4, linewidth=1.5, capsize=2, label=label)
ax.axhline(1, color='0.35', linestyle=':', label='Sign / spectral')
ax.set(xscale='log', ylim=(.4, 1.08), ylabel='Progress / noiseless anchor',
       title='(a) Author steps: positive amplitude', xlabel='Batch size')
ax.legend(fontsize=8, loc='lower right')

ax = axs[0, 1]
c = joint['curves']
ax.errorbar([r['batch'] for r in c], [r['scaled_deficit_mean'] for r in c],
            yerr=[r['scaled_deficit_seed_sd'] for r in c], color=blue,
            marker='o', markersize=4, capsize=2, label='Joint-history measurement')
for key, label, color, style in [
    ('finite_horizon_coefficient', 'Finite-history theory', green, '--'),
    ('stationary_joint_coefficient', 'Stationary joint theory', orange, ':'),
    ('stationary_population_v_only_coefficient', 'Population-v approximation', '0.4', '-.')]:
    ax.axhline(joint[key], color=color, linestyle=style, label=label)
ax.set(xscale='log', ylim=(1.9, 4.5), ylabel='Scaled deficit B(1 - R)',
       title='(b) Correlated m/v histories matter', xlabel='Batch size')
ax.legend(fontsize=7.5, loc='center right')

ax = axs[1, 0]
for method, label, color in [('soap', 'SOAP branch', blue), ('soap_h', 'Normalized branch', orange)]:
    c = [r for r in hb['amplitude_heldout'] if r['method'] == method]
    ax.errorbar([r['batch'] for r in c], [r['ratio'] for r in c],
                yerr=[r['seed_sd'] for r in c], color=color, marker='o',
                markersize=4, capsize=2, label=label)
ax.axhline(.9, color='0.65', linestyle=':', linewidth=1)
ax.set(xscale='log', ylim=(.75, 1.035), ylabel='Progress / noiseless progress',
       title='(c) Magnitude noise: normalization helps', xlabel='Batch size')
ax.legend(fontsize=8, loc='lower right')

ax = axs[1, 1]
for method, label, color in [('soap', 'SOAP branch', blue), ('soap_h', 'Normalized branch', orange)]:
    c = [r for r in hb['confidence_oracle'] if r['case'] == 'confidence_zero_m'
         and r['beta1'] == .9 and r['method'] == method and r['batch'] <= 32]
    ax.plot([r['batch'] for r in c], [r['ratio'] for r in c], color=color, label=label)
ax.axhline(.9, color='0.65', linestyle=':', linewidth=1)
ax.set(xscale='log', ylim=(.25, 1.035), ylabel='Progress / noiseless progress',
       title='(d) Useful magnitudes: normalization hurts', xlabel='Batch size')
ax.legend(fontsize=8, loc='lower right')
for ax in axs.flat:
    ax.grid(alpha=.15, which='major')
fig.savefig(root / 'figures/stateful_batch_response.png', dpi=220)
print(root / 'figures/stateful_batch_response.png')
