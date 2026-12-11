#!/usr/bin/env python3
"""Supplementary checks for the normalized Windkessel benchmark.

1. Unknown-phase (nuisance-projected) sensitivity of the AC-standardized two-element model.
   With cyclic phase phi as a nuisance parameter, the information on ln tau left after removing
   the phase direction j_phi is G_eff = a^T (I - j j^T / j^T j) a, a = d(P~)/d(ln tau).
   Reported for the four benchmark inflows (and the dual-harmonic inflow without its 0.05 floor):
   value at x = tau/T_beat = 1.5, high-x log-log slope (x >= 3), and the retained fraction
   G_eff / G at large x, compared with the closed-form limit
       rho = 1 - (sum w_n)^2 / (sum w_n n^-2 * sum w_n n^2),  w_n = |Q_n|^2 / n^2,
   which is zero if and only if a single harmonic is excited.
2. Analytic RCR rank: det d(A, Phi)/d(a, b) = n2 (b - a) L'(a) L'(b) for the two-harmonic
   amplitude-ratio and shift-invariant phase observables (a = w0 tau, b = zeta a / (1 + zeta)),
   checked against finite differences; and RCR rank for the unfloored dual-harmonic inflow.
3. Inflow floor: how many samples the 0.05 floor of the dual-harmonic inflow changes.
4. Optimizer bounds: whether any accepted inverse fit reached the ln R, ln C clipping bounds of +-4.
Writes generated/phase_projection_and_rank.json.
"""
from __future__ import annotations
import importlib.util
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
spec = importlib.util.spec_from_file_location("wk", HERE / "pinn_windkessel_symmetries.py")
wk = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wk)
N, DT, T = wk.N_SAMPLES, wk.DT, wk.T_BEAT


def dual_unfloored() -> np.ndarray:
    w0 = 2.0 * np.pi / T
    q = 1.0 + 0.70 * np.sin(w0 * wk.t_grid) + 0.35 * np.sin(2.0 * w0 * wk.t_grid + 0.4)
    return q / (q.sum() * DT)


def inflow(kind: str) -> np.ndarray:
    return dual_unfloored() if kind == "dual_harmonic_unfloored" else wk.make_inflow(kind)


def phase_derivative(y: np.ndarray) -> np.ndarray:
    f = np.fft.rfftfreq(N, d=DT)
    return np.fft.irfft(1j * 2.0 * np.pi * f * np.fft.rfft(y), n=N) * T / (2.0 * np.pi)


def sensitivities(x: float, q: np.ndarray, eps: float = 1e-5) -> tuple[float, float]:
    tau = x * T
    obs = lambda t: wk.observe(wk.windkessel_2el(t, 1.0, q), "standardized")
    a = (obs(tau * np.exp(eps)) - obs(tau * np.exp(-eps))) / (2.0 * eps)
    j = phase_derivative(obs(tau))
    a_perp = a - j * (j @ a) / (j @ j)
    return float(a @ a), float(a_perp @ a_perp)


def rho_limit(q: np.ndarray) -> float:
    Qn = np.fft.rfft(q)[1:N // 2]
    n = np.arange(1, len(Qn) + 1, dtype=float)
    w = np.abs(Qn) ** 2 / n ** 2
    return float(1.0 - w.sum() ** 2 / ((w / n ** 2).sum() * (w * n ** 2).sum()))


def main() -> None:
    out: dict = {"unknown_phase": {}, "rcr_analytic": {}, "inflow_floor": {}, "optimizer_bounds": {}}
    xg = np.geomspace(0.05, 20.0, 35)
    hi = xg >= 3.0
    for kind in ("half_sine", "asymmetric", "dual_harmonic", "dual_harmonic_unfloored", "single_sinusoid"):
        q = inflow(kind)
        G = np.array([sensitivities(float(x), q) for x in xg])
        g15, p15 = sensitivities(1.5, q)
        g20, p20 = sensitivities(20.0, q)
        multi = kind != "single_sinusoid"
        rec = {
            "F_lntau_known_phase_x1p5": round(g15, 4),
            "F_lntau_unknown_phase_x1p5": round(p15, 4) if multi else float(f"{p15:.3g}"),
            "slope_known_phase": round(float(np.polyfit(np.log(xg[hi]), np.log(G[hi, 0]), 1)[0]), 4),
            "retained_fraction_x20": round(p20 / g20, 4) if multi else float(f"{p20 / g20:.3g}"),
            "retained_fraction_limit": round(rho_limit(q), 4) if multi else float(f"{rho_limit(q):.3g}"),
        }
        if multi:
            rec["slope_unknown_phase"] = round(float(np.polyfit(np.log(xg[hi]), np.log(G[hi, 1]), 1)[0]), 4)
        else:
            rec["max_unknown_phase_over_sweep"] = float(f"{G[:, 1].max():.3g}")
        out["unknown_phase"][kind] = rec

    # Analytic determinant versus finite differences
    def obs_AP(a, b, n1, n2):
        L = lambda z: 0.5 * np.log((1 + n2 ** 2 * z ** 2) / (1 + n1 ** 2 * z ** 2))
        M = lambda z: np.arctan(n2 * z) - n2 / n1 * np.arctan(n1 * z)
        return np.array([L(b) - L(a), M(b) - M(a)])
    rng = np.random.default_rng(0)
    rel = []
    for _ in range(2000):
        n1, n2 = sorted(rng.choice(np.arange(1, 8), 2, replace=False))
        a = float(np.exp(rng.uniform(-2.0, 2.0)))
        b = a * float(rng.uniform(0.05, 0.95))
        h = 1e-5 * a
        J = np.column_stack([(obs_AP(a + h, b, n1, n2) - obs_AP(a - h, b, n1, n2)) / (2 * h),
                             (obs_AP(a, b + h, n1, n2) - obs_AP(a, b - h, n1, n2)) / (2 * h)])
        Lp = lambda z: z * (n2 ** 2 - n1 ** 2) / ((1 + n1 ** 2 * z ** 2) * (1 + n2 ** 2 * z ** 2))
        pred = n2 * (b - a) * Lp(a) * Lp(b)
        rel.append(abs(np.linalg.det(J) - pred) / abs(pred))
    out["rcr_analytic"]["det_formula_median_rel_dev"] = float(f"{np.median(rel):.3g}")
    out["rcr_analytic"]["det_formula_max_rel_dev"] = float(f"{np.max(rel):.3g}")
    w0 = 2.0 * np.pi / T
    R, C, Zc = 1.2, 1.0, 0.12
    z = Zc / R
    a, b = w0 * R * C, z / (1 + z) * w0 * R * C
    H = lambda n: z + 1.0 / (1.0 + 1j * n * w0 * R * C)
    Hn = lambda n: (1 + 1j * n * b) / (1 + 1j * n * a)
    out["rcr_analytic"]["transfer_ratio_identity_dev"] = float(f"{abs(H(2) / H(1) - Hn(2) / Hn(1)):.3g}")
    qd = dual_unfloored()
    out["rcr_analytic"]["unfloored_dual_rank_fixed_phase"] = wk.rcr_fim_rank(R, C, Zc, qd, False)["param_rank"]
    out["rcr_analytic"]["unfloored_dual_param_rank_free_phase"] = wk.rcr_fim_rank(R, C, Zc, qd, True)["param_rank"]

    raw = 1.0 + 0.70 * np.sin(w0 * wk.t_grid) + 0.35 * np.sin(2.0 * w0 * wk.t_grid + 0.4)
    out["inflow_floor"] = {"unfloored_min": round(float(raw.min()), 5), "samples_floored": int((raw < 0.05).sum())}

    bench = ROOT / "generated" / "physics_benchmark.json"
    if not bench.exists():
        bench = ROOT / "expected" / "physics_benchmark.json"
    d = json.loads(bench.read_text())
    worst = [0.0]
    def walk(x, key=""):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in ("final_R_range", "final_C_range"):
                    worst[0] = max(worst[0], max(abs(np.log(t)) for t in v))
                else:
                    walk(v, k)
        elif isinstance(x, list):
            for v in x:
                walk(v, key)
    walk(d)
    out["optimizer_bounds"] = {"max_abs_log_R_or_C_at_solution": round(worst[0], 4), "bound": 4.0,
                               "any_solution_at_bound": bool(worst[0] >= 4.0 - 1e-9)}
    (ROOT / "generated").mkdir(exist_ok=True)
    (ROOT / "generated" / "phase_projection_and_rank.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
