#!/usr/bin/env python3
"""Regenerate the benchmark outputs and compare them with expected/.

For every JSON pair (physics_benchmark.json, phase_projection_and_rank.json):
  * the key sets of every object must be identical and every list must have the same length;
  * strings, booleans and integers (ranks, run counts, convergence flags) must be equal exactly;
  * floats must satisfy |a - b| <= atol + rtol * |b| (defaults rtol 1e-6, atol 1e-9), so values at the
    finite-difference or machine-precision floor are judged on an absolute scale.
The optimizer can differ slightly across NumPy/SciPy versions; the largest float deviation is reported.
Usage: python check_expected.py [rtol] [atol]
"""
import json
import subprocess
import sys
from pathlib import Path

R = Path(__file__).resolve().parent
rtol = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-6
atol = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-9
for script in ("pinn_windkessel_symmetries.py", "phase_projection_and_rank.py"):
    subprocess.run([sys.executable, str(R / "scripts" / script)], check=True, stdout=subprocess.DEVNULL)

errors, worst = [], [0.0, ""]


def walk(x, y, p):
    if type(x) is not type(y) and not (isinstance(x, (int, float)) and isinstance(y, (int, float))
                                       and not isinstance(x, bool) and not isinstance(y, bool)):
        errors.append(f"{p}: type {type(x).__name__} != {type(y).__name__}")
    elif isinstance(x, dict):
        if set(x) != set(y):
            errors.append(f"{p}: keys differ {sorted(set(x) ^ set(y))}")
        for k in set(x) & set(y):
            walk(x[k], y[k], f"{p}/{k}")
    elif isinstance(x, list):
        if len(x) != len(y):
            errors.append(f"{p}: length {len(x)} != {len(y)}")
        for i, (u, v) in enumerate(zip(x, y)):
            walk(u, v, f"{p}[{i}]")
    elif isinstance(x, (bool, str)) or (isinstance(x, int) and isinstance(y, int)):
        if x != y:
            errors.append(f"{p}: {x!r} != {y!r}")
    else:
        d = abs(x - y)
        if d > atol + rtol * abs(y):
            errors.append(f"{p}: {x} vs {y}")
        rel = d / max(abs(y), atol)
        if rel > worst[0]:
            worst[:] = [rel, p]


for name in ("physics_benchmark.json", "phase_projection_and_rank.json"):
    a = json.loads((R / "generated" / name).read_text())
    b = json.loads((R / "expected" / name).read_text())
    walk(a, b, name)
print(f"largest relative float deviation {worst[0]:.3g} at {worst[1] or '-'}")
for e in errors[:20]:
    print("  ", e)
print("RESULT:", "PASS" if not errors else f"DIFFERENT ({len(errors)} mismatches; check library versions)")
sys.exit(0 if not errors else 1)
