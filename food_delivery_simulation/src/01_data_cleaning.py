"""
Step 1 -- Data Cleaning
Loads raw Food_delivery.csv, applies cleaning transforms,
and saves cleaned_data.csv to outputs/.

Key ground-truth constants (from EDA):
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
"""

import os
import pandas as pd
import numpy as np
from math import radians, cos, sin, asin, sqrt

# -- Resolve paths relative to this script's location -------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, 'data')
OUT_DIR  = os.path.join(BASE_DIR, 'outputs')
os.makedirs(OUT_DIR, exist_ok=True)

# -- Load ----------------------------------------------------------------------
df = pd.read_csv(os.path.join(DATA_DIR, 'Food_delivery.csv'))
print(f"Raw dataset loaded: {len(df)} rows, {len(df.columns)} columns")

# Step 1: Strip all string columns
obj_cols = [c for c in df.columns if df[c].dtype == object]
for c in obj_cols:
    df[c] = df[c].str.strip()

# Step 2: Clean the weather column -- remove "conditions " prefix
df['weather'] = df['Weatherconditions'].str.replace('conditions ', '', regex=False)

# Step 3: Rename for cleanliness
df.rename(columns={
    'Road_traffic_density':  'traffic',
    'City':                  'city',
    'Festival':              'festival',
    'Type_of_vehicle':       'vehicle',
    'Type_of_order':         'order_type',
    'Delivery_person_Age':   'agent_age',
    'Delivery_person_Ratings': 'agent_rating',
    'multiple_deliveries':   'multi_delivery',
}, inplace=True)

# Step 4: Extract numeric time_taken (format "(min) 24" -> 24)
df['time_taken'] = df['Time_taken(min)'].str.extract(r'(\d+)').astype(float)

# Step 5: Drop rows where key categorical fields are "NaN" strings
df = df[~df['weather'].str.contains('NaN', na=False)]
df = df[~df['traffic'].str.contains('NaN', na=False)]
df = df[~df['city'].str.contains('NaN', na=False)]
df = df[~df['festival'].str.contains('NaN', na=False)]

# Step 6: Parse order timestamps -> extract hour -> create time_slot
df['Time_Orderd'] = pd.to_datetime(df['Time_Orderd'], format='%H:%M:%S', errors='coerce')
df['order_hour'] = df['Time_Orderd'].dt.hour

def assign_time_slot(h):
    if pd.isna(h): return 'Unknown'
    h = int(h)
    if   6  <= h < 11: return 'Morning'
    elif 11 <= h < 15: return 'Lunch'
    elif 15 <= h < 19: return 'Evening'
    elif 19 <= h < 23: return 'Night'
    else:              return 'Late Night'

df['time_slot'] = df['order_hour'].apply(assign_time_slot)

# Step 7: Parse order date
df['Order_Date'] = pd.to_datetime(df['Order_Date'], dayfirst=True, errors='coerce')
df['day_of_week'] = df['Order_Date'].dt.day_name()

# Step 8: Compute haversine distance (km)
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1) * cos(lat2) * sin(dlon/2)**2
    return 2 * R * asin(sqrt(a))

df['distance_km'] = df.apply(lambda r: haversine(
    r['Restaurant_latitude'],    r['Restaurant_longitude'],
    r['Delivery_location_latitude'], r['Delivery_location_longitude']), axis=1)

# Step 9: Cap distance outliers at 99th percentile
p99 = df['distance_km'].quantile(0.99)
df  = df[df['distance_km'] <= p99]

# Step 10: Drop rows with null time_taken
df = df[df['time_taken'].notna()]

# Step 11: Create a severity scenario label
def scenario_label(row):
    if row['festival'] == 'Yes':
        return 'Festival'
    elif row['traffic'] == 'Jam' and row['weather'] in ['Fog', 'Cloudy']:
        return 'Worst Case'
    elif row['traffic'] == 'Low' and row['weather'] == 'Sunny':
        return 'Best Case'
    elif row['traffic'] in ['Jam', 'High']:
        return 'High Traffic'
    else:
        return 'Normal'

df['scenario'] = df.apply(scenario_label, axis=1)

# -- Save ----------------------------------------------------------------------
out_path = os.path.join(OUT_DIR, 'cleaned_data.csv')
df.to_csv(out_path, index=False)

print(f"\nCleaned dataset: {len(df)} rows saved -> {out_path}")
print(f"Columns: {list(df.columns)}")
print(f"\nQuick validation:")
print(f"  Overall mean delivery time : {df['time_taken'].mean():.2f} min  (expected ~26.48)")
print(f"  Overall SLA breach rate    : {(df['time_taken'] > 30).mean():.3f}       (expected ~0.304)")
print(f"  Festival rows              : {(df['festival']=='Yes').sum()}          (expected ~865)")
print(f"  Weather values             : {sorted(df['weather'].unique())}")
print(f"  Traffic values             : {sorted(df['traffic'].unique())}")
print(f"  City values                : {sorted(df['city'].unique())}")
print(f"  Time slots                 : {sorted(df['time_slot'].unique())}")
