# -*- coding: utf-8 -*-
"""
run_all.py -- Execute all pipeline steps 1-7 in order.
Stops immediately if any step fails with a non-zero exit code.
"""
import subprocess
import sys
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

steps = [
    os.path.join(BASE_DIR, 'src', '01_data_cleaning.py'),
    os.path.join(BASE_DIR, 'src', '02_eda.py'),
    os.path.join(BASE_DIR, 'src', '03_distribution_fitting.py'),
    os.path.join(BASE_DIR, 'src', '04_monte_carlo.py'),
    os.path.join(BASE_DIR, 'src', '05_scenario_analysis.py'),
    os.path.join(BASE_DIR, 'src', '06_optimisation.py'),
    os.path.join(BASE_DIR, 'src', '08_safety_buffer.py'),       # new
    os.path.join(BASE_DIR, 'src', '09_queuing_simulation.py'),  # new
    os.path.join(BASE_DIR, 'src', '07_excel_export.py'),        # last so it picks up all CSVs
]

print("=" * 60)
print("  FOOD DELIVERY SIMULATION -- Full Pipeline Runner")
print("=" * 60)

for step in steps:
    name = os.path.basename(step)
    print("\n" + "-" * 60)
    print("  >> Running: " + name)
    print("-" * 60)
    result = subprocess.run([sys.executable, step], capture_output=False)
    if result.returncode != 0:
        print("\n  ERROR in " + name + ". Pipeline stopped.")
        sys.exit(1)
    print("  OK: " + name + " completed successfully.")

print("\n" + "=" * 60)
print("  All steps COMPLETE. Check outputs/ folder.")
print("  Run dashboard:  streamlit run dashboard/app.py")
print("=" * 60)
