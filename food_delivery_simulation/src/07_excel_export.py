"""
Step 7 -- Excel Export
Produces a fully-formatted 5-sheet Excel workbook at outputs/simulation_results.xlsx.
"""

import os
import pandas as pd
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter

# -- Paths ---------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR  = os.path.join(BASE_DIR, 'outputs')

# -- Sheet 1 -- Summary statistics ---------------------------------------------
summary_data = {
    'Metric': [
        'Total orders in dataset',
        'Mean delivery time (min)',
        'Std deviation (min)',
        'Median delivery time (min)',
        '95th percentile (min)',
        '99th percentile (min)',
        'Overall SLA breach rate (>30 min)',
        'Festival SLA breach rate',
        'Best scenario avg (Sunny+Low)',
        'Worst scenario avg (Fog+Jam)',
        'Night time slot avg',
        'Morning time slot avg',
        'Jam traffic avg',
        'Sunny weather avg',
    ],
    'Value': [
        43592, 26.48, 9.35, 26.0, 43.0, 51.0,
        '30.4%', '100%', '21.62 min', '36.83 min',
        '29.27 min', '19.66 min', '31.35 min', '22.07 min',
    ],
    'Source': [
        'Dataset', 'EDA', 'EDA', 'EDA', 'Monte Carlo', 'Monte Carlo',
        'EDA', 'EDA', 'EDA', 'EDA', 'EDA', 'EDA', 'EDA', 'EDA'
    ]
}

# -- Build writer --------------------------------------------------------------
xl_path = os.path.join(OUT_DIR, 'simulation_results.xlsx')
writer  = pd.ExcelWriter(xl_path, engine='openpyxl')

pd.DataFrame(summary_data).to_excel(writer, sheet_name='1_Summary', index=False)

# Sheet 2 -- Scenario comparison
scenario_df = pd.read_csv(os.path.join(OUT_DIR, 'scenario_summary.csv'))
scenario_df.to_excel(writer, sheet_name='2_Scenario_Comparison', index=False)

# Sheet 3 -- Monte Carlo sample (first 500 trials)
sim_df = pd.read_csv(os.path.join(OUT_DIR, 'simulation_results.csv')).head(500)
sim_df.to_excel(writer, sheet_name='3_MC_Simulation_Sample', index=False)

# Sheet 4 -- Optimisation results
opt_df = pd.read_csv(os.path.join(OUT_DIR, 'optimisation_results.csv'))
opt_df.to_excel(writer, sheet_name='4_Agent_Optimisation', index=False)

# Sheet 5 -- EDA pivot heatmap
raw_df = pd.read_csv(os.path.join(OUT_DIR, 'cleaned_data.csv'))
pivot  = raw_df.pivot_table(
    index='weather', columns='traffic', values='time_taken', aggfunc='mean'
).round(2)
pivot.to_excel(writer, sheet_name='5_Weather_Traffic_Heatmap')

# Sheet 6 -- Safety buffer results
try:
    safety_df = pd.read_csv(os.path.join(OUT_DIR, 'safety_buffer_results.csv'))
    safety_df.to_excel(writer, sheet_name='6_Safety_Buffer', index=False)
except FileNotFoundError:
    print("  [WARN] safety_buffer_results.csv not found -- run 08_safety_buffer.py first")

# Sheet 7 -- Deployment schedule
try:
    deploy_df = pd.read_csv(os.path.join(OUT_DIR, 'deployment_schedule.csv'))
    deploy_df.to_excel(writer, sheet_name='7_Deployment_Schedule', index=False)
except FileNotFoundError:
    print("  [WARN] deployment_schedule.csv not found -- run 09_queuing_simulation.py first")

writer.close()


# -- Formatting with openpyxl --------------------------------------------------
wb = load_workbook(xl_path)

HEADER_FILL  = PatternFill('solid', fgColor='1D9E75')
HEADER_FONT  = Font(bold=True, color='FFFFFF', size=11)
HEADER_ALIGN = Alignment(horizontal='center', vertical='center', wrap_text=True)
ALT_FILL     = PatternFill('solid', fgColor='F0F7F4')
THIN         = Side(style='thin', color='CCCCCC')
BORDER       = Border(bottom=THIN)

for sheet_name in wb.sheetnames:
    ws = wb[sheet_name]

    # Header row styling
    for cell in ws[1]:
        cell.font      = HEADER_FONT
        cell.fill      = HEADER_FILL
        cell.alignment = HEADER_ALIGN
        cell.border    = BORDER

    # Alternate row shading + auto-width
    for col in ws.columns:
        col_vals = [cell.value for cell in col if cell.value is not None]
        max_len  = max((len(str(v)) for v in col_vals), default=8)
        ws.column_dimensions[get_column_letter(col[0].column)].width = min(max_len + 4, 40)

    # Row 1 height
    ws.row_dimensions[1].height = 28

    for i, row in enumerate(ws.iter_rows(min_row=2), start=2):
        for cell in row:
            cell.alignment = Alignment(horizontal='center', vertical='center')
            if i % 2 == 0:
                if not cell.fill or cell.fill.fgColor.rgb in ('00000000', 'FF000000'):
                    cell.fill = ALT_FILL

wb.save(xl_path)

print(f"Excel workbook saved: {xl_path}")
print(f"Sheets: {wb.sheetnames}")
