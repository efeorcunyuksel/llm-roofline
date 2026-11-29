"""Print the values of Table 2 of the paper from an evaluation file.

Usage: python scripts/print_table2.py [data/processed/evaluation_final.json]
"""
import json
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "data/processed/evaluation_final.json")
metrics = json.loads(path.read_text(encoding="utf8"))["metrics"]

print(f"Table 2 values from {path}")
print(f"{'model':32} {'n':>3} {'M1':>7} {'M3':>7} {'LIN':>7} {'margin':>7}")
for model, m in metrics.items():
    if "all" not in m:
        continue
    a = m["all"]
    m1, m3, lin = (a[k]["mape_pct"] for k in ("M1_fixed", "M3_fixed", "LIN_pred"))
    n = a["M1_fixed"].get("n", "")
    print(f"{model:32} {n!s:>3} {m1:7.2f} {m3:7.2f} {lin:7.2f} {lin - m1:7.2f}")
