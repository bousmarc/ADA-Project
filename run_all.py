"""
run_all.py

Runs the whole project, from the raw data to every table and figure in Results/.
Run from the project folder: python run_all.py
Installs the packages of requirements.txt first if any is missing.
About 75 minutes in total (about 30 without tuning and gaussian_process).

Order matters, each step reads what the previous one saved:
  1. code/geo_features.py   positions and maps (~2 min, needs geopandas)
  2. code/clean_merge.py    the 2022 dataset (< 1 min)
     code/other_years.py    2023-2024 outcomes and the 2011-2022 panel (seconds)
  3. the notebooks below, each in a fresh kernel, saved with their outputs

To rerun faster, switch off steps that already ran.
"""

import subprocess
import sys
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def packages_ready():
    """True if every package of requirements.txt is installed in the exact version"""
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()       # drop the comments
        if line:
            name, wanted = line.split("==")
            try:
                if version(name) != wanted:
                    return False
            except PackageNotFoundError:
                return False
    return True


if not packages_ready():
    print("Installing the packages of requirements.txt")
    subprocess.run([sys.executable, "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")],
                   check=True)

# imported only now, because they may just have been installed
import nbformat
from nbclient import NotebookClient

RUN_GEO = True          # step 1
RUN_DATA = True         # step 2
RUN_NOTEBOOKS = True    # step 3
NOTEBOOKS = [           # remove one to skip it
    "descriptive_stats.ipynb",
    "regression_ols.ipynb",
    "specification_curve.ipynb",
    "missing_sa.ipynb",
    "machine_learning.ipynb",     # ~12 min
    "tuning.ipynb",               # ~25 min
    "gaussian_process.ipynb",     # ~25 min
    "clustering.ipynb",
    "over_time.ipynb",
]


def run_script(relative_path):
    """run a script with the same Python, from the project folder"""
    print(f"\n=== {relative_path}")
    subprocess.run([sys.executable, str(ROOT / relative_path)], cwd=ROOT, check=True)


def run_notebook(name):
    """run a notebook top to bottom in a fresh kernel (inside notebooks/, so "../code"
    works like in Jupyter) and save it with its outputs"""
    print(f"\n=== notebooks/{name}")
    path = ROOT / "notebooks" / name
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=None, kernel_name="python3",
                            resources={"metadata": {"path": str(ROOT / "notebooks")}})
    client.execute()                    # stops at the cell that fails
    nbformat.write(notebook, path)


start = time.perf_counter()
if RUN_GEO:
    run_script("code/geo_features.py")
if RUN_DATA:
    run_script("code/clean_merge.py")
    run_script("code/other_years.py")
if RUN_NOTEBOOKS:
    for name in NOTEBOOKS:
        step_start = time.perf_counter()
        run_notebook(name)
        print(f"    done in {(time.perf_counter() - step_start) / 60:.1f} min")
print(f"\nEverything ran in {(time.perf_counter() - start) / 60:.1f} minutes. Outputs are in Results/.")
