"""
Step 3 -- Distribution Fitting
Tests Normal, LogNormal, Gamma for each key segment.
Winner selected by lowest KS-statistic.
Saves fitted_distributions.json for use by the Monte Carlo simulation.
"""

import os
import json
import pandas as pd
import numpy as np
from scipy import stats

# -- Paths ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, 'outputs')

df = pd.read_csv(os.path.join(OUT_DIR, 'cleaned_data.csv'))

distributions = {
    'normal':    stats.norm,
    'lognormal': stats.lognorm,
    'gamma':     stats.gamma,
}

segments = {
    'overall':       df,
    'sunny_low':     df[(df['weather'] == 'Sunny') & (df['traffic'] == 'Low')],
    'fog_jam':       df[(df['weather'] == 'Fog')   & (df['traffic'] == 'Jam')],
    'cloudy_jam':    df[(df['weather'] == 'Cloudy')& (df['traffic'] == 'Jam')],
    'jam_any':       df[df['traffic'] == 'Jam'],
    'low_any':       df[df['traffic'] == 'Low'],
    'festival':      df[df['festival'] == 'Yes'],
    'night':         df[df['time_slot'] == 'Night'],
    'morning':       df[df['time_slot'] == 'Morning'],
    'metropolitan':  df[df['city'] == 'Metropolitian'],
    'urban':         df[df['city'] == 'Urban'],
}

results = {}

print(f"\n{'Segment':<20} {'Best Dist':<12} {'KS Stat':>8} {'Mean':>8} {'Std':>8} {'n':>7}")
print("-" * 70)

for seg_name, seg_df in segments.items():
    data = seg_df['time_taken'].dropna().values
    if len(data) < 10:
        print(f"  [SKIP] {seg_name} -- too few rows ({len(data)})")
        continue

    best = {'name': None, 'params': None, 'ks_stat': 999}

    for dist_name, dist in distributions.items():
        try:
            params              = dist.fit(data)
            ks_stat, p_val      = stats.kstest(data, dist.name, args=params)
            if ks_stat < best['ks_stat']:
                best = {
                    'name':    dist_name,
                    'params':  list(params),
                    'ks_stat': round(ks_stat, 5),
                    'p_value': round(p_val, 5),
                    'mean':    round(float(data.mean()), 3),
                    'std':     round(float(data.std()),  3),
                    'n':       int(len(data)),
                }
        except Exception as e:
            print(f"    [WARN] {dist_name} failed for {seg_name}: {e}")

    results[seg_name] = best
    print(f"{seg_name:<20} {best['name']:<12} {best['ks_stat']:>8.5f} "
          f"{best['mean']:>8.2f} {best['std']:>8.2f} {best['n']:>7,}")

# -- Save JSON -----------------------------------------------------------------
out_path = os.path.join(OUT_DIR, 'fitted_distributions.json')
with open(out_path, 'w') as f:
    json.dump(results, f, indent=2)

print(f"\nFitted distributions saved -> {out_path}")
