"""
Step 9 - Queuing Theory Simulation -- M/G/c Queue Model
Models delivery agents as servers and orders as arrivals.
Finds minimum agents needed per city per time slot.

Square-root staffing law:
  effective_delivery_time = base_time / sqrt(c)
"""

import pandas as pd
import numpy as np
from scipy import stats
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, 'outputs')
FIG_DIR  = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

np.random.seed(42)

SLA_THRESHOLD = 30     # minutes
TARGET_BREACH = 0.15   # 15% max acceptable SLA breach rate
N_TRIALS      = 8000   # simulation trials per (agent count, scenario)
MAX_AGENTS    = 20

with open(os.path.join(OUT_DIR, 'fitted_distributions.json')) as f:
    fitted = json.load(f)

DIST_MAP = {
    'normal':    stats.norm,
    'lognormal': stats.lognorm,
    'gamma':     stats.gamma,
}

# -------------------------------------------------------
# PART A -- Core queuing simulation function
# -------------------------------------------------------

def simulate_with_agents(segment_key, n_agents, fitted, n_trials=N_TRIALS):
    """
    Simulate delivery times with c agents using square-root staffing law.
    Returns dict with mean, std, p50, p95, sla_breach.
    """
    seg     = fitted[segment_key]
    dist_fn = DIST_MAP[seg['name']]
    params  = seg['params']

    base_times      = np.clip(dist_fn.rvs(*params, size=n_trials), 5, 90)
    effective_times = np.clip(base_times / np.sqrt(n_agents), 5, 90)

    return {
        'mean':       round(float(effective_times.mean()), 3),
        'std':        round(float(effective_times.std()),  3),
        'p50':        round(float(np.percentile(effective_times, 50)), 3),
        'p95':        round(float(np.percentile(effective_times, 95)), 3),
        'sla_breach': round(float((effective_times > SLA_THRESHOLD).mean()), 4),
        'n_agents':   n_agents,
    }

# -------------------------------------------------------
# PART B -- Sweep agents 1..MAX_AGENTS for each scenario
# -------------------------------------------------------

SEGMENTS_TO_RUN = {
    'Normal day (Sunny + Low)':    'sunny_low',
    'High traffic (Jam)':          'jam_any',
    'Worst case (Fog + Jam)':      'fog_jam',
    'Festival':                    'festival',
    'Night time slot':             'night',
    'Morning time slot':           'morning',
    'Metropolitan city':           'metropolitan',
    'Urban city':                  'urban',
}

all_curves = []
min_agents_results = []

print("Running queuing simulation sweep ...")
print(f"{'Scenario':<38} {'Min agents (<15% breach)':>25} {'Resulting breach':>17}")
print("-" * 82)

for label, seg_key in SEGMENTS_TO_RUN.items():
    found_min    = None
    found_breach = None
    for c in range(1, MAX_AGENTS + 1):
        result = simulate_with_agents(seg_key, c, fitted)
        result['scenario']    = label
        result['segment_key'] = seg_key
        all_curves.append(result)

        if result['sla_breach'] <= TARGET_BREACH and found_min is None:
            found_min    = c
            found_breach = result['sla_breach']

    if found_min is None:
        found_min    = MAX_AGENTS
        found_breach = result['sla_breach']

    breach_at_1 = next(r['sla_breach'] for r in all_curves
                       if r['scenario'] == label and r['n_agents'] == 1)

    min_agents_results.append({
        'Scenario':             label,
        'Segment key':          seg_key,
        'Min agents needed':    found_min,
        'Resulting SLA breach': found_breach,
        'SLA target':           TARGET_BREACH,
        'Breach reduction':     round(breach_at_1 - found_breach, 4),
    })
    print(f"  {label:<36} {found_min:>25} {found_breach:>17.3f}")

curves_df = pd.DataFrame(all_curves)
min_df    = pd.DataFrame(min_agents_results)

curves_df.to_csv(os.path.join(OUT_DIR, 'queuing_curves.csv'),    index=False)
min_df.to_csv(os.path.join(OUT_DIR, 'queuing_min_agents.csv'),   index=False)
print()
print("Saved: outputs/queuing_curves.csv")
print("Saved: outputs/queuing_min_agents.csv")

# -------------------------------------------------------
# PART C -- City x Time Slot deployment grid
# -------------------------------------------------------
df_clean   = pd.read_csv(os.path.join(OUT_DIR, 'cleaned_data.csv'))
cities     = ['Urban', 'Metropolitian']
slots      = ['Morning', 'Lunch', 'Evening', 'Night', 'Late Night']
city_slot_records = []

print()
print("=" * 70)
print("OPTIMAL AGENT DEPLOYMENT TABLE -- City x Time Slot")
print("=" * 70)

for city in cities:
    for slot in slots:
        seg_data = df_clean[(df_clean['city'] == city) & (df_clean['time_slot'] == slot)]
        if len(seg_data) < 30:
            continue

        base_mean   = float(seg_data['time_taken'].mean())
        base_std    = float(seg_data['time_taken'].std())
        base_breach = float((seg_data['time_taken'] > SLA_THRESHOLD).mean())

        found_min    = None
        found_breach = None
        safety_buf   = None

        for c in range(1, MAX_AGENTS + 1):
            samples = np.clip(
                np.random.normal(base_mean / np.sqrt(c), base_std / np.sqrt(c), N_TRIALS),
                5, 90
            )
            breach = float((samples > SLA_THRESHOLD).mean())

            if breach <= TARGET_BREACH and found_min is None:
                found_min    = c
                found_breach = breach
                safety_buf   = round(1.28 * (base_std / np.sqrt(c)), 1)

        if found_min is None:
            found_min    = MAX_AGENTS
            found_breach = breach
            safety_buf   = round(1.28 * (base_std / np.sqrt(MAX_AGENTS)), 1)

        city_slot_records.append({
            'City':                  city,
            'Time slot':             slot,
            'Avg orders in data':    len(seg_data),
            'Base mean time (min)':  round(base_mean,   1),
            'Base std (min)':        round(base_std,    1),
            'Base SLA breach':       round(base_breach, 3),
            'Min agents needed':     found_min,
            'Resulting SLA breach':  round(found_breach, 3),
            'Safety buffer (min)':   safety_buf,
            'Improvement':           round(base_breach - found_breach, 3),
        })
        print(f"  {city:<15} {slot:<12}  base={base_breach:.3f}  "
              f"agents={found_min}  after={found_breach:.3f}  buf={safety_buf}min")

deployment_df = pd.DataFrame(city_slot_records)
deployment_df.to_csv(os.path.join(OUT_DIR, 'deployment_schedule.csv'), index=False)
print()
print("Saved: outputs/deployment_schedule.csv")

# -------------------------------------------------------
# PART D -- Plots
# -------------------------------------------------------
sns.set_theme(style='whitegrid')
plt.rcParams.update({'figure.dpi': 150, 'font.family': 'DejaVu Sans',
                     'axes.titlesize': 12, 'axes.titleweight': 'bold'})

# Plot 13 -- Agent vs SLA breach curves (4 key scenarios)
key_scenarios = [
    'Normal day (Sunny + Low)',
    'High traffic (Jam)',
    'Worst case (Fog + Jam)',
    'Festival',
]
colors_13 = ['#1D9E75', '#EF9F27', '#E24B4A', '#7F77DD']

fig, ax = plt.subplots(figsize=(11, 6))
for scenario, color in zip(key_scenarios, colors_13):
    subset = curves_df[curves_df['scenario'] == scenario].sort_values('n_agents')
    ax.plot(subset['n_agents'], subset['sla_breach'],
            marker='o', markersize=4, linewidth=2, label=scenario, color=color)

ax.axhline(y=TARGET_BREACH, color='black', linestyle='--', linewidth=1.5,
           label=f'SLA target ({int(TARGET_BREACH*100)}% breach)')
ax.fill_between(range(1, MAX_AGENTS + 1), 0, TARGET_BREACH,
                alpha=0.06, color='green', label='Acceptable zone')
ax.set_xlabel('Number of delivery agents deployed', fontsize=11)
ax.set_ylabel('SLA breach rate', fontsize=11)
ax.set_title('Queuing Theory: SLA Breach Rate vs Number of Agents\n'
             '(Square-root staffing law -- M/G/c queue approximation)', fontsize=12)
ax.set_xlim(1, MAX_AGENTS)
ax.set_ylim(0, 1.05)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()
path13 = os.path.join(FIG_DIR, '13_queuing_breach_vs_agents.png')
plt.savefig(path13, dpi=150, bbox_inches='tight')
plt.close()
print("Saved: " + path13)

# Plot 14 -- Deployment schedule heatmap (city x slot)
pivot_agents = deployment_df.pivot(
    index='City', columns='Time slot', values='Min agents needed'
)
col_order_14 = [s for s in slots if s in pivot_agents.columns]
pivot_agents = pivot_agents[col_order_14]

fig, ax = plt.subplots(figsize=(10, 4))
sns.heatmap(pivot_agents.fillna(0).astype(float), annot=True, fmt='.0f',
            cmap='Blues', ax=ax, linewidths=0.5,
            cbar_kws={'label': 'Min agents needed'}, vmin=1, vmax=5)
ax.set_title('Recommended Agent Deployment Schedule\n'
             '(Minimum agents to keep SLA breach <= 15%)', fontsize=12)
ax.set_xlabel('Time slot')
ax.set_ylabel('City type')
plt.tight_layout()
path14 = os.path.join(FIG_DIR, '14_deployment_schedule_heatmap.png')
plt.savefig(path14, dpi=150, bbox_inches='tight')
plt.close()
print("Saved: " + path14)

# Plot 15 -- Before vs After breach per city+slot
labels_15 = [
    f"{r['City'][:5]}\n{r['Time slot'][:3]}"
    for _, r in deployment_df.iterrows()
]
x     = np.arange(len(deployment_df))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 5))
ax.bar(x - width / 2, deployment_df['Base SLA breach'], width,
       label='Breach without optimal agents', color='#E24B4A', alpha=0.85)
ax.bar(x + width / 2, deployment_df['Resulting SLA breach'], width,
       label='Breach with safety buffer agents', color='#1D9E75', alpha=0.85)
ax.axhline(y=TARGET_BREACH, color='black', linestyle='--',
           linewidth=1.2, label='SLA target (15%)')
ax.set_xlabel('City -- Time slot', fontsize=10)
ax.set_ylabel('SLA breach rate', fontsize=10)
ax.set_title('Impact of Safety Buffer Deployment\nBefore vs After Optimal Agent Allocation',
             fontsize=12)
ax.set_xticks(x)
ax.set_xticklabels(labels_15, fontsize=8)
ax.legend(fontsize=9)
ax.set_ylim(0, 0.70)
plt.tight_layout()
path15 = os.path.join(FIG_DIR, '15_before_after_breach.png')
plt.savefig(path15, dpi=150, bbox_inches='tight')
plt.close()
print("Saved: " + path15)

print()
print("Script 09 complete.")
