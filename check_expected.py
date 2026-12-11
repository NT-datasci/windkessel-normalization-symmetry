#!/usr/bin/env python3
"""Run the benchmark and compare generated/physics_benchmark.json with expected/physics_benchmark.json.
Numbers must agree to a relative tolerance (default 1e-6); the optimizer can differ slightly across
NumPy/SciPy versions, so report the largest deviation instead of requiring bit identity."""
import json, subprocess, sys
from pathlib import Path
R = Path(__file__).resolve().parent
tol = float(sys.argv[1]) if len(sys.argv) > 1 else 1e-6
subprocess.run([sys.executable, str(R / "scripts" / "pinn_windkessel_symmetries.py")], check=True, stdout=subprocess.DEVNULL)
a = json.loads((R / "generated" / "physics_benchmark.json").read_text())
b = json.loads((R / "expected" / "physics_benchmark.json").read_text())
worst = [0.0, ""]
def walk(x, y, p):
    if isinstance(x, dict):
        for k in x:
            walk(x[k], y[k], f"{p}/{k}")
    elif isinstance(x, list):
        for i, (u, v) in enumerate(zip(x, y)):
            walk(u, v, f"{p}[{i}]")
    elif isinstance(x, (int, float)) and not isinstance(x, bool):
        d = abs(x - y) / max(abs(y), 1e-12)
        if d > worst[0]:
            worst[:] = [d, p]
walk(a, b, "")
print(f"largest relative deviation {worst[0]:.3g} at {worst[1] or '-'}")
print("RESULT:", "PASS" if worst[0] <= tol else "DIFFERENT (check library versions)")
sys.exit(0 if worst[0] <= tol else 1)
