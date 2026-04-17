"""
Step 2 -- Exploratory Data Analysis
Generates 6 publication-quality plots saved to outputs/figures/.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# -- Paths ---------------------------------------------------------------------
BASE_DIR  = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR   = os.path.join(BASE_DIR, 'outputs')
FIG_DIR   = os.path.join(OUT_DIR, 'figures')
os.makedirs(FIG_DIR, exist_ok=True)

df = pd.read_csv(os.path.join(OUT_DIR, 'cleaned_data.csv'))

# -- Global style -------------------------------------------------------------
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams.update({
    'figure.dpi':       150,
    'font.family':      'DejaVu Sans',
    'axes.titlesize':   14,
    'axes.titleweight': 'bold',
    'axes.labelsize':   11,
})

TEAL  = '#1D9E75'
RED   = '#E05252'
GOLD  = '#F2A900'
GRAY  = '#7F8C8D'

def save(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f"  Saved: {path}")

# -----------------------------------------------------------------------------
# Plot 1 -- Overall delivery time distribution
# -----------------------------------------------------------------------------
print("Generating Plot 1 -- Overall distribution ...")
fig, ax = plt.subplots(figsize=(10, 5))
sns.histplot(data=df, x='time_taken', bins=30, kde=True, ax=ax,
             color=TEAL, edgecolor='white', alpha=0.75, linewidth=0.5)

mean_val   = df['time_taken'].mean()
median_val = df['time_taken'].median()

# Draw vertical reference lines
ax.axvline(mean_val,   color=TEAL, linestyle='--', lw=2, label=f'Mean {mean_val:.1f} min')
ax.axvline(median_val, color=GOLD, linestyle=':',  lw=2, label=f'Median {median_val:.0f} min')
ax.axvline(30,         color=RED,  linestyle='-',  lw=2.5, label='SLA threshold 30 min')

# Shade breach zone using current ylim
fig.canvas.draw()   # force render so ylim is populated
ymax = ax.get_ylim()[1]
ax.fill_betweenx([0, ymax], 30, 54, color=RED, alpha=0.10, label='Breach zone (>30 min)')

ax.set_xlabel('Delivery Time (minutes)')
ax.set_ylabel('Number of Orders')
ax.set_title(f'Distribution of Delivery Times  (n = {len(df):,})')
ax.legend(frameon=True, framealpha=0.9)

save(fig, '01_overall_distribution.png')

# -----------------------------------------------------------------------------
# Plot 2 -- Avg delivery time by weather condition
# -----------------------------------------------------------------------------
print("Generating Plot 2 -- Avg time by weather ...")
weather_avg = df.groupby('weather')['time_taken'].mean().sort_values()

color_map = {
    'Sunny':      '#27AE60',
    'Fog':        '#E67E22',
    'Cloudy':     '#F39C12',
    'Windy':      '#2980B9',
    'Stormy':     '#8E44AD',
    'Sandstorms': '#D35400',
}
bar_colors = [color_map.get(w, '#7F8C8D') for w in weather_avg.index]

fig, ax = plt.subplots(figsize=(9, 5))
bars = ax.barh(weather_avg.index, weather_avg.values, color=bar_colors, edgecolor='white', height=0.6)
ax.axvline(30, color=RED, linestyle='--', lw=1.8, label='SLA 30 min')
for bar, val in zip(bars, weather_avg.values):
    ax.text(val + 0.3, bar.get_y() + bar.get_height()/2,
            f'{val:.1f} min', va='center', fontsize=10, fontweight='bold')
ax.set_xlabel('Average Delivery Time (min)')
ax.set_title('Average Delivery Time by Weather Condition')
ax.legend()
ax.set_xlim(0, max(weather_avg.values) + 5)
save(fig, '02_avg_time_by_weather.png')

# -----------------------------------------------------------------------------
# Plot 3 -- Avg delivery time by traffic density (dual axis)
# -----------------------------------------------------------------------------
print("Generating Plot 3 -- Traffic impact (dual axis) ...")
traffic_order = ['Low', 'Medium', 'High', 'Jam']
traffic_stats = (
    df[df['traffic'].isin(traffic_order)]
    .groupby('traffic')
    .agg(avg_time=('time_taken', 'mean'),
         sla_breach=('time_taken', lambda x: (x > 30).mean()))
    .reindex(traffic_order)
)

fig, ax1 = plt.subplots(figsize=(9, 5))
colors = ['#27AE60', '#F39C12', '#E67E22', '#E74C3C']
bars = ax1.bar(traffic_order, traffic_stats['avg_time'], color=colors, width=0.5, edgecolor='white')
ax1.set_ylabel('Average Delivery Time (min)', color='#2C3E50')
ax1.set_ylim(0, 40)
ax1.axhline(30, color=RED, linestyle='--', lw=1.5, alpha=0.7)

for bar, val in zip(bars, traffic_stats['avg_time']):
    ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.4,
             f'{val:.1f}', ha='center', fontsize=11, fontweight='bold')

ax2 = ax1.twinx()
ax2.plot(traffic_order, traffic_stats['sla_breach'] * 100, 'o-',
         color=GOLD, lw=2.5, ms=10, label='SLA breach %', zorder=5)
ax2.set_ylabel('SLA Breach Rate (%)', color=GOLD)
ax2.set_ylim(0, 80)
for i, (tc, row) in enumerate(traffic_stats.iterrows()):
    ax2.text(i, row['sla_breach']*100 + 2.5, f"{row['sla_breach']*100:.1f}%",
             ha='center', color=GOLD, fontsize=10, fontweight='bold')

ax1.set_title('Traffic Density Impact on Delivery Time & SLA Breach Rate')
ax1.set_xlabel('Traffic Density')

handles = [mpatches.Patch(color=c, label=f'{tc}') for c, tc in zip(colors, traffic_order)]
handles.append(plt.Line2D([0], [0], color=GOLD, marker='o', lw=2, label='SLA Breach %'))
ax1.legend(handles=handles, loc='upper left', frameon=True)

save(fig, '03_traffic_impact.png')

# -----------------------------------------------------------------------------
# Plot 4 -- Heatmap: weather x traffic avg delivery time
# -----------------------------------------------------------------------------
print("Generating Plot 4 -- Weather x Traffic heatmap ...")
pivot = df.pivot_table(index='weather', columns='traffic', values='time_taken', aggfunc='mean')
# Order traffic columns
col_order = [c for c in ['Low', 'Medium', 'High', 'Jam'] if c in pivot.columns]
pivot = pivot[col_order]

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax,
            linewidths=0.5, linecolor='white',
            cbar_kws={'label': 'Avg Delivery Time (min)'})
ax.set_title('Average Delivery Time (min) -- Weather x Traffic Density\n'
             '  Hotspot: Fog + Jam traffic = highest breach risk')
ax.set_xlabel('Traffic Density')
ax.set_ylabel('Weather Condition')
save(fig, '04_weather_traffic_heatmap.png')

# -----------------------------------------------------------------------------
# Plot 5 -- Delivery time by time of day (box plot)
# -----------------------------------------------------------------------------
print("Generating Plot 5 -- Time slot boxplot ...")
slot_order = ['Morning', 'Lunch', 'Evening', 'Night', 'Late Night']
df_slots   = df[df['time_slot'].isin(slot_order)].copy()

palette = {
    'Morning':    '#27AE60',
    'Lunch':      '#2ECC71',
    'Evening':    '#F39C12',
    'Night':      '#8E44AD',
    'Late Night': '#2C3E50',
}

fig, ax = plt.subplots(figsize=(11, 6))
sns.boxplot(data=df_slots, x='time_slot', y='time_taken', order=slot_order,
            palette=palette, ax=ax, width=0.5, fliersize=2, linewidth=1.2)
ax.axhline(30, color=RED, linestyle='--', lw=2, label='SLA 30 min')

# Overlay mean points
means = df_slots.groupby('time_slot')['time_taken'].mean().reindex(slot_order)
ax.plot(range(len(slot_order)), means.values, 'D', color='white',
        markeredgecolor='#2C3E50', ms=8, zorder=5, label='Mean')
for i, (slot, m) in enumerate(means.items()):
    ax.text(i, m + 1.2, f'{m:.1f}', ha='center', fontsize=10, fontweight='bold', color='#2C3E50')

ax.set_title('Delivery Time Distribution by Time of Day')
ax.set_xlabel('Time Slot')
ax.set_ylabel('Delivery Time (min)')
ax.legend()
save(fig, '05_time_slot_boxplot.png')

# -----------------------------------------------------------------------------
# Plot 6 -- Festival vs non-festival violin
# -----------------------------------------------------------------------------
print("Generating Plot 6 -- Festival impact violin ...")
fig, ax = plt.subplots(figsize=(8, 6))

festival_map = {'Yes': 'Festival Day', 'No': 'Normal Day'}
df['festival_label'] = df['festival'].map(festival_map)

palette_f = {'Festival Day': RED, 'Normal Day': TEAL}
order_f   = ['Normal Day', 'Festival Day']

sns.violinplot(data=df, x='festival_label', y='time_taken', order=order_f,
               palette=palette_f, ax=ax, inner='box', cut=0)
ax.axhline(30, color=GOLD, linestyle='--', lw=2, label='SLA 30 min')

# Means
for label, color in palette_f.items():
    subset = df[df['festival_label'] == label]['time_taken']
    ax.text(order_f.index(label), subset.mean() + 2,
            f'Mean: {subset.mean():.1f} min', ha='center', fontsize=11,
            fontweight='bold', color=color)

ax.annotate('+19.4 min impact\nof festivals', xy=(1, 45), xytext=(0.6, 50),
            fontsize=12, fontweight='bold', color=RED,
            arrowprops=dict(arrowstyle='->', color=RED, lw=2))

ax.set_title('Festival vs Normal Day -- Delivery Time Distribution')
ax.set_xlabel('')
ax.set_ylabel('Delivery Time (min)')
ax.legend()
save(fig, '06_festival_impact.png')

print("\nAll 6 EDA plots saved to outputs/figures/")
