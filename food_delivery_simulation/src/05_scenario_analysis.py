"""
Step 5 -- Scenario Analysis
Runs the simulation four times with fixed or mixed conditions:
  S1: Normal day   -- Sunny, Low traffic, no Festival
  S2: Peak hour    -- Fog,   Jam traffic, no Festival
  S3: Festival night -- Cloudy, Jam, Festival
  S4: Baseline (mixed) -- real empirical proportions

Produces scenario_summary.csv and two plots (08, 09).
"""

import os
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

np.random.seed(42)

# -- Paths ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, 'outputs')
FIG_DIR  = os.path.join(OUT_DIR, 'figures')

df = pd.read_csv(os.path.join(OUT_DIR, 'cleaned_data.csv'))
with open(os.path.join(OUT_DIR, 'fitted_distributions.json')) as f:
    fitted = json.load(f)

# -- Empirical probability tables (same as Step 4) ----------------------------
weather_probs  = df['weather'].value_counts(normalize=True).to_dict()
traffic_probs  = df['traffic'].value_counts(normalize=True).to_dict()
festival_prob  = float((df['festival'] == 'Yes').mean())

weather_choices = list(weather_probs.keys());  weather_weights = list(weather_probs.values())
traffic_choices = list(traffic_probs.keys());  traffic_weights = list(traffic_probs.values())

DIST_LOOKUP = {
    'normal':    stats.norm,
    'lognormal': stats.lognorm,
    'gamma':     stats.gamma,
}

SLA_THRESHOLD = 30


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
    return float(np.clip(dist_fn.rvs(*seg['params']), 5, 90))


def run_scenario(n_trials, weather_fixed, traffic_fixed, festival_fixed, fitted, label):
    """Run simulation with fixed or randomly-sampled conditions."""
    results = []
    for _ in range(n_trials):
        weather  = weather_fixed  if weather_fixed  else np.random.choice(weather_choices,  p=weather_weights)
        traffic  = traffic_fixed  if traffic_fixed  else np.random.choice(traffic_choices,  p=traffic_weights)
        festival = festival_fixed if festival_fixed else ('Yes' if np.random.random() < festival_prob else 'No')

        t = sample_delivery_time(weather, traffic, festival, fitted)
        results.append({'delivery_time': t, 'sla_breach': int(t > SLA_THRESHOLD), 'scenario': label})
    return pd.DataFrame(results)


# -- Run all four scenarios ----------------------------------------------------
N = 10_000
s1 = run_scenario(N, 'Sunny',  'Low',  'No',  fitted, 'S1: Normal day')
s2 = run_scenario(N, 'Fog',    'Jam',  'No',  fitted, 'S2: Peak hour (Fog+Jam)')
s3 = run_scenario(N, 'Cloudy', 'Jam',  'Yes', fitted, 'S3: Festival night')
s4 = run_scenario(N, None,     None,   None,  fitted, 'S4: Baseline (mixed)')

all_scenarios = pd.concat([s1, s2, s3, s4], ignore_index=True)

# -- Summary table -------------------------------------------------------------
summary = all_scenarios.groupby('scenario').agg(
    mean_time   = ('delivery_time', 'mean'),
    std_time    = ('delivery_time', 'std'),
    median_time = ('delivery_time', 'median'),
    pct95       = ('delivery_time', lambda x: x.quantile(0.95)),
    sla_breach  = ('sla_breach', 'mean'),
).round(3)

print("\n=== SCENARIO ANALYSIS SUMMARY ===")
print(summary.to_string())

summary_path = os.path.join(OUT_DIR, 'scenario_summary.csv')
summary.to_csv(summary_path)
all_scenarios.to_csv(os.path.join(OUT_DIR, 'all_scenarios.csv'), index=False)
print(f"\nSaved -> {summary_path}")

# -- Plot 8 -- Overlapping KDE --------------------------------------------------
print("\nGenerating Plot 8 -- Scenario KDE comparison ...")
sns.set_theme(style='whitegrid')

COLORS = {
    'S1: Normal day':             '#27AE60',
    'S2: Peak hour (Fog+Jam)':    '#E74C3C',
    'S3: Festival night':         '#8E44AD',
    'S4: Baseline (mixed)':       '#2980B9',
}

fig, ax = plt.subplots(figsize=(12, 6))
for scenario, grp in all_scenarios.groupby('scenario'):
    breach_pct = grp['sla_breach'].mean() * 100
    sns.kdeplot(grp['delivery_time'], ax=ax, lw=2.5,
                color=COLORS.get(scenario, 'gray'),
                label=f"{scenario}   (SLA breach {breach_pct:.1f}%)")

ax.axvline(30, color='black', linestyle='--', lw=2, label='SLA = 30 min')
ax.fill_betweenx([0, ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 0.10],
                 30, 90, color='red', alpha=0.04)

ax.set_title('Delivery Time Distribution -- Four Scenario Comparison')
ax.set_xlabel('Delivery Time (minutes)')
ax.set_ylabel('Density')
ax.legend(frameon=True, framealpha=0.9, fontsize=10)
ax.set_xlim(0, 75)

fig_path = os.path.join(FIG_DIR, '08_scenario_comparison.png')
fig.savefig(fig_path, bbox_inches='tight', dpi=150)
plt.close(fig)
print(f"  Saved: {fig_path}")

# -- Plot 9 -- Scenario summary bar chart --------------------------------------
print("Generating Plot 9 -- Scenario summary bars ...")
fig, ax = plt.subplots(figsize=(11, 6))

scenarios = summary.index.tolist()
x         = np.arange(len(scenarios))
width     = 0.35

bar1 = ax.bar(x - width/2, summary['mean_time'], width, label='Mean delivery time',
              color='#1D9E75', edgecolor='white')
bar2 = ax.bar(x + width/2, summary['pct95'],      width, label='95th percentile',
              color='#F2A900', edgecolor='white')

ax.axhline(30, color='#E05252', linestyle='--', lw=2, label='SLA 30 min')

# Annotate SLA breach %
for i, (sc, row) in enumerate(summary.iterrows()):
    breach_pct = row['sla_breach'] * 100
    ax.text(i, row['pct95'] + 0.8, f"SLA {breach_pct:.1f}%",
            ha='center', va='bottom', fontsize=10, fontweight='bold', color='#E05252')

ax.set_xticks(x)
ax.set_xticklabels([s.split(':')[1].strip() if ':' in s else s for s in scenarios],
                   fontsize=10)
ax.set_ylabel('Delivery Time (min)')
ax.set_title('Scenario Comparison -- Mean, 95th Percentile & SLA Breach Rate')
ax.legend(frameon=True)
ax.set_ylim(0, max(summary['pct95']) + 10)

fig_path = os.path.join(FIG_DIR, '09_scenario_summary_bars.png')
fig.savefig(fig_path, bbox_inches='tight', dpi=150)
plt.close(fig)
print(f"  Saved: {fig_path}")

print("\nScenario analysis complete.")
