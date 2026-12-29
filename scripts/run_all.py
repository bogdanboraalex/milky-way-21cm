"""Run everything: raw rtl_power files -> spectra -> map -> all figures.

    pip install -r scripts/requirements.txt
    python3 scripts/run_all.py

The input is data/ and is only read. Everything that is made goes to results/.
Figure 1 is a photo montage, so there is no script for it.
"""
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent


def run(name):
    done = subprocess.run([sys.executable, HERE / name], capture_output=True, text=True)
    return name, done


def show(name, done):
    print(f"--- {name}\n{done.stdout}{done.stderr}", end="", flush=True)
    if done.returncode:
        raise SystemExit(f"{name} failed")


for step in ("reduce_rtl_power.py", "make_map.py"):     # in this order
    show(*run(step))
with ThreadPoolExecutor(3) as pool:                     # the figures are independent
    for result in pool.map(run, sorted(p.name for p in HERE.glob("fig*.py"))):
        show(*result)
