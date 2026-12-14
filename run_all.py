"""Run Cell 1 -> Cell 2 -> Cell 3 in one shared namespace (the cells depend on each other's globals).

Usage:  python run_all.py
Edit NUSC_ROOT / WORK in cell1_setup_data.py first (defaults are Kaggle paths).
"""
from pathlib import Path

HERE = Path(__file__).resolve().parent
CELLS = ["cell1_setup_data.py", "cell2_train.py", "cell3_eval_zip.py"]

ns = {"__name__": "__main__"}
for name in CELLS:
    print(f"\n>>> Running {name}")
    exec(compile((HERE / name).read_text(encoding="utf-8"), name, "exec"), ns)
