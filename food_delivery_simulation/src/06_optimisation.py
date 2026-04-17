"""
Step 6 -- Simulation-Based Optimisation
Question: How many delivery agents are needed per scenario
          to keep SLA breach rate <= 15%?

Model: effective_time = base_time / sqrt(n_agents)
       (standard M/M/c queue approximation for scaling)
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats

np.random.seed(42)

# -- Paths ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, 'outputs')
FIG_DIR  = os.path.join(OUT_DIR, 'figures')

with open(os.path.join(OUT_DIR, 'fitted_distributions.json')) as f:
    fitted = json.load(f)

SLA_TARGET    = 0.15   # max acceptable breach rate = 15%
SLA_THRESHOLD = 30     # minutes
N_TRIALS      = 5_000

DIST_LOOKUP = {
    'normal':    stats.norm,
    'lognormal': stats.lognorm,
    'gamma':     stats.gamma,
}

# -- Core functions ------------------------------------------------------------
def sla_breach_rate_with_agents(segment_key, n_agents, fitted, n_trials=N_TRIALS):
    """
    Simulate SLA breach rate assuming n_agents deployed.
    More agents -> proportionally less load per agent -> faster effective delivery.
    Scaling: effective_time = base_time / sqrt(n_agents).
    """
    seg     = fitted[segment_key]
    dist_fn = DIST_LOOKUP[seg['name']]
    params  = seg['params']

    base_times      = dist_fn.rvs(*params, size=n_trials)
    base_times      = np.clip(base_times, 5, 90)
    effective_times = base_times / np.sqrt(n_agents)
    breach_rate     = (effective_times > SLA_THRESHOLD).mean()
    return round(float(breach_rate), 4)


def find_min_agents(segment_key, fitted, max_agents=20):
    """Sequential search for minimum agents to meet SLA target."""
    for n in range(1, max_agents + 1):
        rate = sla_breach_rate_with_agents(segment_key, n, fitted)
        if rate <= SLA_TARGET:
            return n, rate
    return max_agents, sla_breach_rate_with_agents(segment_key, max_agents, fitted)


# -- Segments to optimise ------------------------------------------------------
segments_to_optimise = {
    'Normal day (Sunny+Low)':   'sunny_low',
    'High traffic (Jam, any)':  'jam_any',
    'Worst case (Fog+Jam)':     'fog_jam',
    'Festival':                 'festival',
    'Night time slot':          'night',
    'Morning time slot':        'morning',
    'Metropolitan city':        'metropolitan',
    'Urban city':               'urban',
}

optimisation_results = []
print(f"\n{'Scenario':<35} {'Min Agents':>12} {'SLA Breach':>12}")
print("-" * 62)
for label, key in segments_to_optimise.items():
    if key not in fitted:
        print(f"  [SKIP] {label} -- key '{key}' not in fitted_distributions.json")
        continue
    min_agents, breach = find_min_agents(key, fitted)
    optimisation_results.append({
        'Scenario':             label,
        'Min_agents_needed':    min_agents,
        'Resulting_SLA_breach': breach,
        'SLA_target':           SLA_TARGET,
    })
    print(f"{label:<35} {min_agents:>12} {breach:>12.3f}")

opt_df = pd.DataFrame(optimisation_results)
opt_path = os.path.join(OUT_DIR, 'optimisation_results.csv')
opt_df.to_csv(opt_path, index=False)
print(f"\nOptimisation results saved -> {opt_path}")

# -- Plot 10 -- Agent vs SLA breach curve --------------------------------------
print("\nGenerating Plot 10 -- Agent optimisation curves ...")

KEY_SCENARIOS = {
    'Normal day (Sunny+Low)':  ('sunny_low',  '#27AE60'),
    'Peak hour (Fog+Jam)':     ('fog_jam',    '#E74C3C'),
    'Festival':                ('festival',   '#8E44AD'),
}

agent_range = range(1, 16)

fig, ax = plt.subplots(figsize=(11, 6))

for label, (key, color) in KEY_SCENARIOS.items():
    if key not in fitted:
        continue
    rates = [sla_breach_rate_with_agents(key, n, fitted) * 100 for n in agent_range]
    ax.plot(list(agent_range), rates, 'o-', color=color, lw=2.5, ms=7, label=label)

    # Mark where curve crosses SLA_TARGET
    for n, r in zip(agent_range, rates):
        if r <= SLA_TARGET * 100:
            ax.annotate(f'{n} agents', xy=(n, r),
                        xytext=(n + 0.5, r + 3),
                        fontsize=9, color=color, fontweight='bold',
                        arrowprops=dict(arrowstyle='->', color=color, lw=1.2))
            break

ax.axhline(SLA_TARGET * 100, color='black', linestyle='--', lw=2,
           label=f'SLA target {SLA_TARGET*100:.0f}%')

ax.set_xlabel('Number of Delivery Agents Deployed')
ax.set_ylabel('SLA Breach Rate (%)')
ax.set_title('Agent Count vs SLA Breach Rate\n'
             '(Minimum agents to stay below 15% breach target)')
ax.legend(frameon=True, framealpha=0.9)
ax.set_xlim(1, 15)
ax.set_ylim(0, 110)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda y, _: f'{y:.0f}%'))

fig_path = os.path.join(FIG_DIR, '10_agent_optimisation_curve.png')
fig.savefig(fig_path, bbox_inches='tight', dpi=150)
plt.close(fig)
print(f"  Saved: {fig_path}")
print("\nOptimisation step complete.")
