"""
Step 4 -- Monte Carlo Simulation
Runs 10,000 simulated orders by sampling (weather, traffic, city, time slot, festival)
from their real-world empirical frequencies, then drawing delivery times from the
segment-specific fitted distribution.

Validation target: overall mean ~ 26.5 min (within +/-1 min).
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from tqdm import tqdm

np.random.seed(42)

# -- Ground-truth constants (from EDA) -----------------------------------------
DATASET_ROWS       = 43592
OVERALL_MEAN       = 26.48
OVERALL_STD        = 9.35
SLA_BREACH_OVERALL = 0.304
FESTIVAL_MEAN      = 45.52
FESTIVAL_SLA       = 1.000
FOG_JAM_MEAN       = 36.83
FOG_JAM_SLA        = 0.762
SUNNY_LOW_MEAN     = 21.62
SUNNY_LOW_SLA      = 0.108
NIGHT_MEAN         = 29.27
MORNING_MEAN       = 19.66

N_TRIALS      = 10_000
SLA_THRESHOLD = 30  # minutes

# -- Paths ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, 'outputs')
FIG_DIR  = os.path.join(OUT_DIR, 'figures')

df = pd.read_csv(os.path.join(OUT_DIR, 'cleaned_data.csv'))
with open(os.path.join(OUT_DIR, 'fitted_distributions.json')) as f:
    fitted = json.load(f)

# -- Empirical probability tables ---------------------------------------------
weather_probs  = df['weather'].value_counts(normalize=True).to_dict()
traffic_probs  = df['traffic'].value_counts(normalize=True).to_dict()
city_probs     = df['city'].value_counts(normalize=True).to_dict()
slot_probs     = df['time_slot'].value_counts(normalize=True).to_dict()
festival_prob  = float((df['festival'] == 'Yes').mean())

# -- Sampling helper -----------------------------------------------------------
DIST_LOOKUP = {
    'normal':    stats.norm,
    'lognormal': stats.lognorm,
    'gamma':     stats.gamma,
}

def sample_delivery_time(weather, traffic, festival, fitted):
    """Priority: festival > specific combo > traffic-only > overall."""
    if festival == 'Yes':
        seg = fitted['festival']
    elif weather == 'Fog' and traffic == 'Jam':
        seg = fitted['fog_jam']
    elif weather == 'Cloudy' and traffic == 'Jam':
        seg = fitted['cloudy_jam']
    elif traffic == 'Jam':
        seg = fitted['jam_any']
    elif weather == 'Sunny' and traffic == 'Low':
        seg = fitted['sunny_low']
    elif traffic == 'Low':
        seg = fitted['low_any']
    else:
        seg = fitted['overall']

    dist_fn = DIST_LOOKUP[seg['name']]
    sample  = dist_fn.rvs(*seg['params'])
    return float(np.clip(sample, 5, 90))

# -- Run simulation ------------------------------------------------------------
weather_choices = list(weather_probs.keys());  weather_weights = list(weather_probs.values())
traffic_choices = list(traffic_probs.keys());  traffic_weights = list(traffic_probs.values())
city_choices    = list(city_probs.keys());     city_weights    = list(city_probs.values())
slot_choices    = list(slot_probs.keys());     slot_weights    = list(slot_probs.values())

results = []
for i in tqdm(range(N_TRIALS), desc="Running Monte Carlo simulation"):
    weather  = np.random.choice(weather_choices, p=weather_weights)
    traffic  = np.random.choice(traffic_choices, p=traffic_weights)
    city     = np.random.choice(city_choices,    p=city_weights)
    slot     = np.random.choice(slot_choices,    p=slot_weights)
    festival = 'Yes' if np.random.random() < festival_prob else 'No'

    delivery_time = sample_delivery_time(weather, traffic, festival, fitted)
    results.append({
        'trial':         i + 1,
        'weather':       weather,
        'traffic':       traffic,
        'city':          city,
        'time_slot':     slot,
        'festival':      festival,
        'delivery_time': round(delivery_time, 2),
        'sla_breach':    int(delivery_time > SLA_THRESHOLD),
    })

sim_df = pd.DataFrame(results)

# -- Summary statistics --------------------------------------------------------
mean_t  = sim_df['delivery_time'].mean()
std_t   = sim_df['delivery_time'].std()
med_t   = sim_df['delivery_time'].median()
p95_t   = sim_df['delivery_time'].quantile(0.95)
p99_t   = sim_df['delivery_time'].quantile(0.99)
breach  = sim_df['sla_breach'].mean()
p_lt20  = (sim_df['delivery_time'] < 20).mean()
p_lt30  = (sim_df['delivery_time'] < 30).mean()
p_lt45  = (sim_df['delivery_time'] < 45).mean()

print(f"\n{'='*52}")
print(f"MONTE CARLO SIMULATION RESULTS ({N_TRIALS:,} trials)")
print(f"{'='*52}")
print(f"  Mean delivery time    : {mean_t:.2f} min  (expected ~{OVERALL_MEAN})")
print(f"  Std deviation         : {std_t:.2f} min  (expected ~{OVERALL_STD})")
print(f"  Median                : {med_t:.2f} min")
print(f"  95th percentile       : {p95_t:.2f} min")
print(f"  99th percentile       : {p99_t:.2f} min")
print(f"  SLA breach rate       : {breach:.3f}  ({breach*100:.1f}%)  (expected ~{SLA_BREACH_OVERALL*100:.1f}%)")
print(f"  P(delivery < 20 min)  : {p_lt20:.3f}")
print(f"  P(delivery < 30 min)  : {p_lt30:.3f}")
print(f"  P(delivery < 45 min)  : {p_lt45:.3f}")

# -- Validation check ----------------------------------------------------------
if abs(mean_t - OVERALL_MEAN) > 1.0:
    print(f"\n  ? WARNING: Simulated mean {mean_t:.2f} deviates > 1 min from "
          f"EDA ground truth {OVERALL_MEAN}. Review distribution fitting.")
else:
    print(f"\n  [OK] Validation passed: simulated mean within +/-1 min of EDA ground truth.")

# -- Save CSV ------------------------------------------------------------------
csv_path = os.path.join(OUT_DIR, 'simulation_results.csv')
sim_df.to_csv(csv_path, index=False)
print(f"\nSimulation results saved -> {csv_path}")

# -- Plot 7 -- Simulated delivery time distribution -----------------------------
print("\nGenerating Plot 7 -- Monte Carlo distribution ...")
import seaborn as sns
sns.set_theme(style='whitegrid')

fig, ax = plt.subplots(figsize=(11, 5))
sns.histplot(sim_df['delivery_time'], bins=50, kde=True, ax=ax,
             color='#1D9E75', edgecolor='white', alpha=0.7, linewidth=0.4)

ax.axvline(mean_t, color='#1D9E75', lw=2.2, linestyle='--',
           label=f'Mean {mean_t:.1f} min')
ax.axvline(30,     color='#E05252', lw=2.5, linestyle='-',
           label='SLA threshold 30 min')
ax.axvline(p95_t,  color='#F2A900', lw=2.0, linestyle=':',
           label=f'95th pct {p95_t:.1f} min')

# Shade breach zone
ymax = ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 500
ax.fill_betweenx([0, ymax], 30, 90, color='#E05252', alpha=0.07, label='Breach zone')

# Stats text box
textstr = (f"SLA breach   = {breach*100:.1f}%\n"
           f"Mean         = {mean_t:.1f} min\n"
           f"95th pct     = {p95_t:.1f} min\n"
           f"99th pct     = {p99_t:.1f} min")
props = dict(boxstyle='round', facecolor='white', alpha=0.85, edgecolor='#CCCCCC')
ax.text(0.98, 0.97, textstr, transform=ax.transAxes,
        fontsize=10, verticalalignment='top', horizontalalignment='right',
        bbox=props, fontfamily='monospace')

ax.set_title(f'Monte Carlo Simulated Delivery Time Distribution  ({N_TRIALS:,} trials)')
ax.set_xlabel('Delivery Time (minutes)')
ax.set_ylabel('Frequency')
ax.legend(frameon=True, framealpha=0.9)

fig_path = os.path.join(FIG_DIR, '07_monte_carlo_distribution.png')
fig.savefig(fig_path, bbox_inches='tight', dpi=150)
plt.close(fig)
print(f"  Saved: {fig_path}")
