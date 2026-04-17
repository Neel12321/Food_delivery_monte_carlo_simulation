"""
Step 8 - Safety Buffer Analysis -- Supply Chain Extension
Applies inventory safety stock formula to delivery agent deployment.

Safety Stock formula analogy:
  Safety Buffer (min) = Z * sigma_delivery_time
  Where Z is the service level z-score and sigma is the std of delivery times.
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, 'outputs')
FIG_DIR  = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

# -------------------------------------------------------
# PART A -- Safety Buffer Formula (Inventory Analogy)
# -------------------------------------------------------
# Safety Stock = Z * sigma_lead_time
# Here: sigma = std of delivery time for that scenario
# Z = service level z-score

SERVICE_LEVELS = {
    '85%': 1.04,
    '90%': 1.28,
    '95%': 1.645,
    '99%': 2.33,
}

SLA_THRESHOLD = 30  # minutes -- the "stockout" equivalent

SCENARIOS = {
    'Normal (Sunny + Low traffic)':    {'mean': 21.62, 'std': 7.34},
    'High traffic (Jam, any weather)': {'mean': 31.35, 'std': 9.87},
    'Worst case (Fog + Jam)':          {'mean': 36.83, 'std': 7.89},
    'Festival day':                    {'mean': 45.52, 'std': 4.02},
    'Night time slot':                 {'mean': 29.27, 'std': 10.01},
    'Morning time slot':               {'mean': 19.66, 'std': 5.52},
    'Metropolitan city':               {'mean': 27.36, 'std': 9.15},
    'Urban city':                      {'mean': 23.10, 'std': 8.83},
}

records = []
for scenario, stats_vals in SCENARIOS.items():
    mu    = stats_vals['mean']
    sigma = stats_vals['std']
    cv    = sigma / mu  # Coefficient of Variation

    row = {
        'Scenario':            scenario,
        'Mean delivery (min)': round(mu, 2),
        'Std dev (min)':       round(sigma, 2),
        'CV (variability)':    round(cv, 3),
    }
    for sl_label, z in SERVICE_LEVELS.items():
        buffer           = round(z * sigma, 1)
        implied_guarantee = round(mu + buffer, 1)
        row[f'Safety buffer @ {sl_label} (min)']   = buffer
        row[f'Guaranteed time @ {sl_label} (min)'] = implied_guarantee

    records.append(row)

buffer_df = pd.DataFrame(records)

print("=" * 70)
print("SAFETY BUFFER TABLE")
print("=" * 70)
print(buffer_df[['Scenario', 'Mean delivery (min)', 'Std dev (min)',
                  'CV (variability)',
                  'Safety buffer @ 90% (min)',
                  'Safety buffer @ 95% (min)']].to_string(index=False))
print()

# -------------------------------------------------------
# PART B -- Coefficient of Variation Analysis
# -------------------------------------------------------
print("KEY INSIGHT -- Coefficient of Variation (CV = std/mean):")
print("CV > 0.35 = highly unpredictable (needs large safety buffer)")
print("CV < 0.15 = predictable (small buffer sufficient)")
print()
for r in records:
    flag = " <-- HIGH VARIABILITY" if r['CV (variability)'] > 0.30 else ""
    print(f"  {r['Scenario']:<42} CV = {r['CV (variability)']}{flag}")

# -------------------------------------------------------
# PART C -- Reorder Point Equivalent
# -------------------------------------------------------
print()
print("=" * 70)
print("DEPLOYMENT TRIGGER TABLE (Reorder Point Equivalent)")
print("=" * 70)
print("Trigger: if (mean_time + safety_buffer_90%) > 30 min --> deploy extra agents")
print()

trigger_records = []
for scenario, sv in SCENARIOS.items():
    mu          = sv['mean']
    sigma       = sv['std']
    buffer_90   = 1.28 * sigma
    trigger_pt  = mu + buffer_90
    needs_extra = trigger_pt > SLA_THRESHOLD

    trigger_records.append({
        'Scenario':            scenario,
        'Base mean (min)':     round(mu, 1),
        'Safety buffer (min)': round(buffer_90, 1),
        'Trigger point (min)': round(trigger_pt, 1),
        'Extra agents needed': 'YES -- Deploy now' if needs_extra else 'No -- baseline ok',
    })
    deploy_msg = 'DEPLOY EXTRA AGENTS' if needs_extra else 'ok'
    print(f"  {scenario:<42} trigger={trigger_pt:.1f} min  -->  {deploy_msg}")

trigger_df = pd.DataFrame(trigger_records)
trigger_df.to_csv(os.path.join(OUT_DIR, 'deployment_triggers.csv'), index=False)

# -------------------------------------------------------
# PART D -- Save full buffer table
# -------------------------------------------------------
buffer_df.to_csv(os.path.join(OUT_DIR, 'safety_buffer_results.csv'), index=False)
print()
print("Saved: outputs/safety_buffer_results.csv")
print("Saved: outputs/deployment_triggers.csv")

# -------------------------------------------------------
# PART E -- Plots
# -------------------------------------------------------
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({'figure.dpi': 150, 'font.family': 'DejaVu Sans',
                     'axes.titlesize': 13, 'axes.titleweight': 'bold'})

# Plot 11 -- Safety buffer by scenario (grouped bar: 90% and 95%)
fig, ax = plt.subplots(figsize=(12, 6))
x      = np.arange(len(SCENARIOS))
width  = 0.35
labels = [s.replace(' (', '\n(') for s in SCENARIOS.keys()]

bars_90 = [1.28  * v['std'] for v in SCENARIOS.values()]
bars_95 = [1.645 * v['std'] for v in SCENARIOS.values()]

b1 = ax.bar(x - width / 2, bars_90, width, label='Safety buffer @ 90% SL',
            color='#1D9E75', alpha=0.85)
b2 = ax.bar(x + width / 2, bars_95, width, label='Safety buffer @ 95% SL',
            color='#0F6E56', alpha=0.85)

ax.set_xlabel('Scenario', fontsize=11)
ax.set_ylabel('Safety buffer (minutes)', fontsize=11)
ax.set_title('Safety Buffer Required per Scenario\n(Inventory Safety Stock Analogy)',
             fontsize=13, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=8)
ax.legend()
ax.bar_label(b1, fmt='%.1f', fontsize=8, padding=2)
ax.bar_label(b2, fmt='%.1f', fontsize=8, padding=2)
plt.tight_layout()
path11 = os.path.join(FIG_DIR, '11_safety_buffer_by_scenario.png')
plt.savefig(path11, dpi=150, bbox_inches='tight')
plt.close()
print("Saved: " + path11)

# Plot 12 -- CV heatmap: city x time_slot
df = pd.read_csv(os.path.join(OUT_DIR, 'cleaned_data.csv'))
cv_pivot = (
    df.groupby(['city', 'time_slot'])['time_taken']
    .agg(lambda x: x.std() / x.mean())
    .unstack(fill_value=0)
    .round(3)
)

main_cities = ['Urban', 'Metropolitian']
main_slots  = ['Morning', 'Lunch', 'Evening', 'Night', 'Late Night']
cv_pivot = cv_pivot.reindex(
    index=main_cities,
    columns=[s for s in main_slots if s in cv_pivot.columns]
)

fig, ax = plt.subplots(figsize=(10, 4))
sns.heatmap(cv_pivot, annot=True, fmt='.3f', cmap='YlOrRd',
            ax=ax, linewidths=0.5, cbar_kws={'label': 'CV (std/mean)'})
ax.set_title('Coefficient of Variation (CV) -- City x Time Slot\n'
             'Higher CV = More uncertain delivery = Larger safety buffer needed',
             fontsize=12, fontweight='bold')
ax.set_xlabel('Time slot')
ax.set_ylabel('City type')
plt.tight_layout()
path12 = os.path.join(FIG_DIR, '12_cv_heatmap_city_slot.png')
plt.savefig(path12, dpi=150, bbox_inches='tight')
plt.close()
print("Saved: " + path12)

print()
print("Script 08 complete.")
