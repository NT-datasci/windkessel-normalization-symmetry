#!/usr/bin/env python3
"""Excitation-dependent Fisher information geometry, asymptotic O((tau/T)^-2)
scaling law, 3-element RCR rank analysis, pre/post-normalization SNR sweep,
and minimal academic Elsevier-compliant figures for the manuscript.

Elsevier Artwork Compliance:
  - Exact 1:1 6.50 in (468 pt) vector PDF width (2-column journal scale)
  - Elsevier-recommended Arial sans-serif embedded (Type 42 CID TrueType, 0 Type 3)
  - Caption-matched typography (7.5–9.2 pt vs. 10 pt elsarticle caption)
  - Muted, high-luminance-contrast academic palette (colorblind-safe & grayscale-safe)
  - Minimalist design: white canvas, hairline grids, distinct line/marker styles,
    zero drop shadows, compact Bento/1x2 multi-panel layouts (2.85–4.25 in tall)

Writes (relative to the repository root):
  - generated/physics_benchmark.json
  - figures/fig1_symmetry_fim.pdf
  - figures/fig2_hemo_controls.pdf
  - figures/fig3_reflection_divergence.pdf
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize

CSF_DIR = Path(__file__).resolve().parents[1]
GEN_DIR = CSF_DIR / "generated"
FIG_DIR = CSF_DIR / "figures"
GEN_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

mpl.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": 8.4,
    "axes.titlesize": 9.1,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.72,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#111111",
    "axes.labelcolor": "#111111",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

# Muted academic palette (distinct luminance for print grayscale + colorblind safe)
C_NAVY = "#1B365D"     # Primary dark (luminance ~22%)
C_TEAL = "#2A7B7B"     # Secondary medium-dark (luminance ~44%)
C_RUST = "#B84A39"     # Alert / highlight (luminance ~41%)
C_OCHRE = "#C28B2A"    # Warm tertiary (luminance ~58%)
C_PLUM = "#6B4C7A"     # Auxiliary (luminance ~37%)
C_CHAR = "#4A4A4A"     # Neutral dark gray
C_GRAY = "#8C8C8C"     # Neutral mid gray
C_GRID = "#E6E6E6"     # Hairline grid
C_TINT = "#F7F8FA"     # Ultra-subtle zebra row tint

N_SAMPLES = 128
T_BEAT = 0.8
T_EJ = 0.3
DT = T_BEAT / N_SAMPLES
t_grid = (np.arange(N_SAMPLES) + 0.5) * DT


def make_inflow(kind: str) -> np.ndarray:
    """Periodic inflow waveforms normalized to unit mean flow over T_beat."""
    if kind == "half_sine":
        q = np.where(t_grid < T_EJ, np.sin(np.pi * t_grid / T_EJ), 0.0)
    elif kind == "asymmetric":
        u = np.clip(t_grid / T_EJ, 0.0, 1.0)
        q = np.where(t_grid < T_EJ, (u ** 1.6) * ((1.0 - u) ** 2.8), 0.0)
    elif kind == "dual_harmonic":
        w0 = 2.0 * np.pi / T_BEAT
        q = 1.0 + 0.70 * np.sin(w0 * t_grid) + 0.35 * np.sin(2.0 * w0 * t_grid + 0.4)
        q = np.maximum(q, 0.05)  # floor keeps inflow positive; changes 6 of 128 samples (unfloored min 0.029)
    elif kind == "single_sinusoid":
        w0 = 2.0 * np.pi / T_BEAT
        q = 1.0 + 0.80 * np.sin(w0 * t_grid)
    else:
        raise ValueError(kind)
    return q / (q.sum() * DT)


q_flow = make_inflow("half_sine")


def windkessel_2el(R: float, C: float, q: np.ndarray = q_flow) -> np.ndarray:
    """Exact periodic solution of C dP/dt + P/R = Q(t) under piecewise-constant Q."""
    tau = R * C
    a = np.exp(-DT / tau)
    x = 0.0
    p = np.empty(N_SAMPLES, dtype=np.float64)
    a_N = a ** N_SAMPLES
    for i in range(N_SAMPLES):
        x = a * x + (1.0 - a) * R * q[i]
        p[i] = x
    x = x / (1.0 - a_N)
    for i in range(N_SAMPLES):
        x = a * x + (1.0 - a) * R * q[i]
        p[i] = x
    return p


def windkessel_3el(R: float, C: float, Zc: float, q: np.ndarray = q_flow) -> np.ndarray:
    """Exact periodic 3-element RCR Windkessel: P_in = P_wk + Zc * Q(t)."""
    return windkessel_2el(R, C, q=q) + Zc * q


def observe(p: np.ndarray, mode: str) -> np.ndarray:
    if mode == "calibrated":
        return p
    if mode == "dc_removed":
        return p - p.mean()
    if mode == "standardized":
        s = p.std()
        return (p - p.mean()) / (s if s > 1e-12 else 1.0)
    raise ValueError(mode)


def fim_metrics(R0: float, C0: float, mode: str, q: np.ndarray = q_flow, eps: float = 1e-5) -> dict:
    """Compute Jacobian J = dy / d(ln R, ln C), its singular values, and F = J^T J."""
    d_lnR = (observe(windkessel_2el(R0 * np.exp(eps), C0, q), mode)
             - observe(windkessel_2el(R0 * np.exp(-eps), C0, q), mode)) / (2.0 * eps)
    d_lnC = (observe(windkessel_2el(R0, C0 * np.exp(eps), q), mode)
             - observe(windkessel_2el(R0, C0 * np.exp(-eps), q), mode)) / (2.0 * eps)
    J = np.column_stack([d_lnR, d_lnC])
    _, svals, vt = np.linalg.svd(J, full_matrices=False)
    ratio = float(svals[1] / svals[0]) if svals[0] > 0 else 0.0
    # Directional sensitivity along unit vector u_tau = (1, 1)^T / sqrt(2):
    # Since d_lnR = d_lnC = a for AC-standardized P, d_u_tau = sqrt(2) * a,
    # hence F_{u_tau, u_tau} = u_tau^T (J^T J) u_tau = 2 ||a||^2 = 2 * F_{ln tau, ln tau}.
    d_u_tau = (d_lnR + d_lnC) / np.sqrt(2.0)
    f_utau = float(np.dot(d_u_tau, d_u_tau))
    return {
        "R0": R0,
        "C0": C0,
        "tau0": R0 * C0,
        "sigma1": float(svals[0]),
        "sigma2": float(svals[1]),
        "sigma2_over_sigma1": ratio,
        "null_vec": [float(vt[1, 0]), float(vt[1, 1])],
        "F_tautau": f_utau,
        "F_lntau_lntau": 0.5 * f_utau,
    }


def rcr_fim_rank(R0: float, C0: float, Zc0: float, q: np.ndarray, free_phase: bool = False, eps: float = 1e-5) -> dict:
    """3-element RCR Jacobian J = d(tilde P)/d(ln R, ln C, ln Zc [, phi])."""
    y0 = observe(windkessel_3el(R0, C0, Zc0, q), "standardized")
    dR = (observe(windkessel_3el(R0 * np.exp(eps), C0, Zc0, q), "standardized")
          - observe(windkessel_3el(R0 * np.exp(-eps), C0, Zc0, q), "standardized")) / (2.0 * eps)
    dC = (observe(windkessel_3el(R0, C0 * np.exp(eps), Zc0, q), "standardized")
          - observe(windkessel_3el(R0, C0 * np.exp(-eps), Zc0, q), "standardized")) / (2.0 * eps)
    dZ = (observe(windkessel_3el(R0, C0, Zc0 * np.exp(eps), q), "standardized")
          - observe(windkessel_3el(R0, C0, Zc0 * np.exp(-eps), q), "standardized")) / (2.0 * eps)
    cols = [dR, dC, dZ]
    if free_phase:
        # Derivative with respect to cyclic phase shift via Fourier shift
        freqs = np.fft.rfftfreq(N_SAMPLES, d=DT)
        Y = np.fft.rfft(y0)
        dphi = np.fft.irfft(1j * 2.0 * np.pi * freqs * Y, n=N_SAMPLES) * T_BEAT / (2.0 * np.pi)
        cols.append(dphi)
    J = np.column_stack(cols)
    _, svals, _ = np.linalg.svd(J, full_matrices=False)
    thresh = 1e-6 * svals[0] if svals[0] > 0 else 1e-12
    eff_rank = int(np.sum(svals > thresh))
    # When free_phase is included, identifiable parameter rank is total_rank - 1 (phase is nuisance)
    param_rank = max(0, eff_rank - 1) if free_phase else eff_rank
    return {
        "svals": [float(s) for s in svals],
        "eff_rank": eff_rank,
        "param_rank": param_rank,
        "s3_over_s1": float(svals[2] / svals[0]) if len(svals) >= 3 and svals[0] > 0 else 0.0,
        "s2_over_s1": float(svals[1] / svals[0]) if len(svals) >= 2 and svals[0] > 0 else 0.0,
    }


def asymptotic_scaling_benchmark() -> dict:
    """Verify F_{u_tau, u_tau} = Theta((tau/T)^-2) across 4 periodic inflow waveforms."""
    x_grid = np.geomspace(0.05, 20.0, 35)
    out = {"x_grid": [float(x) for x in x_grid], "waveforms": {}}
    for kind in ("half_sine", "asymmetric", "dual_harmonic", "single_sinusoid"):
        q = make_inflow(kind)
        f_vals = []
        s_ratios_std = []
        s_ratios_cal = []
        for x in x_grid:
            tau = float(x * T_BEAT)
            ms = fim_metrics(tau, 1.0, "standardized", q=q)
            mc = fim_metrics(tau, 1.0, "calibrated", q=q)
            f_vals.append(ms["F_tautau"])
            s_ratios_std.append(ms["sigma2_over_sigma1"])
            s_ratios_cal.append(mc["sigma2_over_sigma1"])
        # Fit high-x asymptotic slope (x >= 3.0) in log-log space
        mask = x_grid >= 3.0
        slope, intercept = np.polyfit(np.log(x_grid[mask]), np.log(np.array(f_vals)[mask]), 1)
        # Local log-log slope inside the in-vivo operating band x = 0.8-2.5 (dense grid; n*omega0*tau = 2*pi*n*x)
        xb = np.geomspace(0.8, 2.5, 15)
        fb = [fim_metrics(float(xx * T_BEAT), 1.0, "standardized", q=q)["F_tautau"] for xx in xb]
        band_slope = float(np.polyfit(np.log(xb), np.log(fb), 1)[0])
        # Also verify unknown-phase rank on single_sinusoid vs half_sine at x = 1.5
        rcr_fixed = rcr_fim_rank(1.2, 1.0, 0.12, q, free_phase=False)
        rcr_free = rcr_fim_rank(1.2, 1.0, 0.12, q, free_phase=True)
        out["waveforms"][kind] = {
            "F_utau": f_vals,
            "s_ratio_std": s_ratios_std,
            "s_ratio_cal": s_ratios_cal,
            "high_x_loglog_slope": round(float(slope), 4),
            "invivo_band_x0p8_2p5_loglog_slope": round(band_slope, 4),
            "high_x_prefactor": round(float(np.exp(intercept)), 4),
            "F_at_x0p25": round(float(fim_metrics(0.25 * T_BEAT, 1.0, "standardized", q=q)["F_tautau"]), 4),
            "F_at_x3p50": round(float(fim_metrics(3.50 * T_BEAT, 1.0, "standardized", q=q)["F_tautau"]), 4),
            "rcr_fixed_phase_rank": rcr_fixed["param_rank"],
            "rcr_free_phase_param_rank": rcr_free["param_rank"],
            "rcr_s3_over_s1": rcr_fixed["s3_over_s1"],
            "rcr_s2_over_s1": rcr_fixed["s2_over_s1"],
        }
    return out


# Bound-constrained quasi-Newton (L-BFGS-B) on ln R and ln C in [-4, 4]; the objective is not clipped, so the
# gradient is continuous inside the box. Solutions touching a bound are counted in run_inverse_trajectories.
LN_BOUND = 4.0


def _run_bfgs_single(y_target: np.ndarray, lr0: float, lc0: float, mode: str) -> tuple[float, float, float, bool, list[tuple[float, float]]]:
    hist = [(float(lr0), float(lc0))]

    def loss_fn(theta):
        y_pred = observe(windkessel_2el(float(np.exp(theta[0])), float(np.exp(theta[1]))), mode)
        return float(np.mean((y_pred - y_target) ** 2))

    def cb(xk):
        hist.append((float(xk[0]), float(xk[1])))

    res = minimize(
        loss_fn,
        x0=np.array([lr0, lc0]),
        method="L-BFGS-B",
        bounds=[(-LN_BOUND, LN_BOUND)] * 2,
        callback=cb,
        options={"gtol": 1e-6, "ftol": 1e-15, "maxiter": 120},
    )
    R_hat = float(np.exp(res.x[0]))
    C_hat = float(np.exp(res.x[1]))
    return R_hat, C_hat, R_hat * C_hat, bool(res.success), hist


def run_inverse_trajectories(
    tau_true: float = 1.2,
    R_true: float = 1.2,
    snr_db: float | None = 25.0,
    multi_noise: bool = False,
    noise_stage: str = "post",
) -> dict:
    """Direct inverse ODE BFGS fits in (ln R, ln C).

    noise_stage='post': additive noise on observed waveform (y_clean + eps).
    noise_stage='pre': raw Gaussian noise added to P(t) BEFORE AC standardization.
    """
    C_true = tau_true / R_true
    p_clean = windkessel_2el(R_true, C_true)
    rng = np.random.default_rng(42)
    init_lnR = rng.uniform(np.log(0.35), np.log(3.0), size=24)
    init_lnC = rng.uniform(np.log(0.35), np.log(3.0), size=24)
    noise_std_draws = rng.normal(0.0, 1.0, size=(24, N_SAMPLES))

    results = {}
    for mode in ("standardized", "calibrated"):
        y_clean = observe(p_clean, mode)
        if snr_db is None:
            fixed_target = y_clean.copy()
        elif noise_stage == "pre":
            sig_p = float(np.std(p_clean) * (10.0 ** (-snr_db / 20.0)))
            fixed_target = observe(p_clean + sig_p * noise_std_draws[0], mode)
        else:
            sig_y = float(np.std(y_clean) * (10.0 ** (-snr_db / 20.0)))
            fixed_target = y_clean + sig_y * noise_std_draws[0]

        trajectories = []
        rel_err_tau, rel_err_R, rel_err_C = [], [], []
        final_R, final_C, final_tau, converged = [], [], [], []

        for k, (lr0, lc0) in enumerate(zip(init_lnR, init_lnC)):
            if snr_db is None:
                y_target = y_clean
            elif multi_noise:
                if noise_stage == "pre":
                    sig_p = float(np.std(p_clean) * (10.0 ** (-snr_db / 20.0)))
                    y_target = observe(p_clean + sig_p * noise_std_draws[k], mode)
                else:
                    sig_y = float(np.std(y_clean) * (10.0 ** (-snr_db / 20.0)))
                    y_target = y_clean + sig_y * noise_std_draws[k]
            else:
                y_target = fixed_target

            R_hat, C_hat, tau_hat, ok, hist = _run_bfgs_single(y_target, float(lr0), float(lc0), mode)
            final_R.append(R_hat)
            final_C.append(C_hat)
            final_tau.append(tau_hat)
            converged.append(ok)
            rel_err_tau.append(abs(tau_hat - tau_true) / tau_true)
            rel_err_R.append(abs(R_hat - R_true) / R_true)
            rel_err_C.append(abs(C_hat - C_true) / C_true)
            trajectories.append(hist)

        results[mode] = {
            "tau_true": tau_true,
            "R_true": R_true,
            "C_true": C_true,
            "multi_noise": multi_noise,
            "noise_stage": noise_stage,
            "n_runs": len(final_tau),
            "n_converged": int(sum(converged)),
            "n_at_bound": int(sum(max(abs(np.log(r)), abs(np.log(c))) >= LN_BOUND - 1e-6
                                  for r, c in zip(final_R, final_C))),
            "max_abs_ln_param": float(max(max(abs(np.log(r)), abs(np.log(c))) for r, c in zip(final_R, final_C))),
            "median_tau_hat": float(np.median(final_tau)),
            "iqr_tau_hat": [float(np.percentile(final_tau, 25)), float(np.percentile(final_tau, 75))],
            "median_rel_err_tau": float(np.median(rel_err_tau)),
            "iqr_rel_err_tau": [float(np.percentile(rel_err_tau, 25)), float(np.percentile(rel_err_tau, 75))],
            "median_rel_err_R": float(np.median(rel_err_R)),
            "iqr_rel_err_R": [float(np.percentile(rel_err_R, 25)), float(np.percentile(rel_err_R, 75))],
            "median_rel_err_C": float(np.median(rel_err_C)),
            "iqr_rel_err_C": [float(np.percentile(rel_err_C, 25)), float(np.percentile(rel_err_C, 75))],
            "final_R_range": [float(min(final_R)), float(max(final_R))],
            "final_C_range": [float(min(final_C)), float(max(final_C))],
            "final_tau_range": [float(min(final_tau)), float(max(final_tau))],
            "R_drift_ratio": float(max(final_R) / min(final_R)),
            "C_drift_ratio": float(max(final_C) / min(final_C)),
            "trajectories": trajectories,
            "fixed_target": fixed_target.tolist(),
        }
    return results


def snr_sweep_benchmark() -> dict:
    """Compare pre-normalization vs post-normalization noise across 10–40 dB SNR."""
    sweep = {}
    for snr in (10, 15, 20, 25, 30, 40):
        post_res = run_inverse_trajectories(1.2, 1.2, snr_db=float(snr), multi_noise=True, noise_stage="post")["standardized"]
        pre_res = run_inverse_trajectories(1.2, 1.2, snr_db=float(snr), multi_noise=True, noise_stage="pre")["standardized"]
        sweep[str(snr)] = {
            "post_med_rel_err_tau_pct": round(100.0 * post_res["median_rel_err_tau"], 3),
            "pre_med_rel_err_tau_pct": round(100.0 * pre_res["median_rel_err_tau"], 3),
            "post_R_drift": round(post_res["R_drift_ratio"], 2),
            "pre_R_drift": round(pre_res["R_drift_ratio"], 2),
            "post_converged": post_res["n_converged"],
            "pre_converged": pre_res["n_converged"],
        }
    return sweep


def reservoir_symmetry_check() -> dict:
    R0, C0, Zc0 = 1.2, 1.0, 0.1
    base = observe(windkessel_3el(R0, C0, Zc0), "standardized")
    diffs = []
    for alpha in (0.25, 0.5, 2.0, 4.0):
        w = observe(windkessel_3el(alpha * R0, C0 / alpha, alpha * Zc0), "standardized")
        diffs.append({"alpha": alpha, "max_abs_diff": float(np.max(np.abs(w - base)))})
    return {
        "max_diff_under_joint_RCZc_scaling": max(d["max_abs_diff"] for d in diffs),
        "details": diffs,
    }


def make_fig1(traj_res: dict, asym_res: dict) -> None:
    """Minimal Academic Bento-Grid (2 wide top + 1 full-width bottom) at 6.50 x 4.20 in.

    (a) 2D RMSE landscape in (ln R, ln C) showing iso-tau ridge collapse
    (b) Log-log asymptotic O((tau/T)^-2) Fisher sensitivity law across 4 waveforms
    (c) Empirical in-vivo tau partial-correlation collapse after BP & HR control
    """
    fig = plt.figure(figsize=(6.50, 4.20), constrained_layout=True)
    sub_top, sub_bot = fig.subfigures(2, 1, height_ratios=[1.48, 0.92], hspace=0.06)
    ax_a, ax_b = sub_top.subplots(1, 2, gridspec_kw={"width_ratios": [1.06, 1.02]})

    # --- Panel (a): 2D RMSE surface & BFGS collapse onto iso-tau ridge ---
    ax = ax_a
    ln_grid = np.linspace(np.log(0.30), np.log(3.5), 65)
    LR, LC = np.meshgrid(ln_grid, ln_grid)
    target_std = np.array(traj_res["standardized"]["fixed_target"], dtype=np.float64)
    tau_noisy_opt = traj_res["standardized"]["median_tau_hat"]
    Z = np.empty_like(LR)
    for i in range(LR.shape[0]):
        for j in range(LR.shape[1]):
            y = observe(windkessel_2el(float(np.exp(LR[i, j])), float(np.exp(LC[i, j]))), "standardized")
            Z[i, j] = np.sqrt(np.mean((y - target_std) ** 2))

    # Perceptually uniform cividis_r: scholarly, muted, grayscale-monotonic
    cf = ax.contourf(LR, LC, Z, levels=np.linspace(0.04, 0.36, 17), cmap="cividis_r", extend="both")
    ax.contour(LR, LC, Z, levels=[0.06, 0.12, 0.20, 0.30], colors="white", linewidths=0.45, alpha=0.50)
    cbar = sub_top.colorbar(cf, ax=ax, fraction=0.048, pad=0.025)
    cbar.ax.tick_params(labelsize=7.1)
    cbar.set_label("AC RMSE (25 dB)", fontsize=7.5)
    cbar.set_ticks([0.04, 0.12, 0.20, 0.28, 0.36])

    ax.plot(ln_grid, np.log(tau_noisy_opt) - ln_grid, color="white", lw=2.2, alpha=0.75, zorder=3)
    ax.plot(ln_grid, np.log(tau_noisy_opt) - ln_grid, color="#111111", lw=1.15, ls="--", label=r"$\ln R+\ln C=\ln\hat{\tau}$", zorder=4)
    for hist in traj_res["standardized"]["trajectories"][:14]:
        xs = [p[0] for p in hist]
        ys = [p[1] for p in hist]
        ax.plot(xs, ys, color=C_OCHRE, lw=0.85, alpha=0.92, zorder=4)
        ax.scatter(xs[-1], ys[-1], color=C_RUST, s=16, zorder=5, edgecolors="white", linewidths=0.5)
    ax.scatter([np.log(1.2)], [np.log(1.0)], color="white", marker="*", s=78, zorder=6, edgecolors="#111111", linewidths=0.7, label=r"True $(R^*, C^*)$")
    ax.set_xlim(ln_grid[0], ln_grid[-1])
    ax.set_ylim(ln_grid[0], ln_grid[-1])
    ax.set_xlabel(r"$\ln(R / R_{\mathrm{ref}})$")
    ax.set_ylabel(r"$\ln(C / C_{\mathrm{ref}})$")
    ax.set_title("(a) Inverse ODE ridge (25 dB SNR)", loc="left", pad=5, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.93, edgecolor="#CCCCCC", loc="upper right", fontsize=7.0, handlelength=1.7)

    # --- Panel (b): Multi-waveform analytical O((tau/T)^-2) scaling law ---
    ax = ax_b
    x_grid = np.array(asym_res["x_grid"])
    styles = [
        ("half_sine", "Half-sine", C_NAVY, "-", "o"),
        ("asymmetric", "Asym. pulse", C_TEAL, "--", "s"),
        ("dual_harmonic", "Dual-harmonic", C_OCHRE, "-.", "^"),
        ("single_sinusoid", "Single sinusoid", C_RUST, ":", "d"),
    ]
    ax.grid(True, which="major", color=C_GRID, linewidth=0.48, zorder=0)
    ax.set_axisbelow(True)
    for key, lbl, col, ls, mk in styles:
        vals = np.array(asym_res["waveforms"][key]["F_utau"])
        ax.loglog(x_grid, vals, color=col, ls=ls, lw=1.45, marker=mk, markevery=4, ms=3.8, mec="white", mew=0.45, label=lbl, zorder=4)

    # Exact theoretical reference slope x^{-2}
    x_ref = np.array([2.2, 18.0])
    y_ref = 11.5 * (x_ref ** -2.0)
    ax.loglog(x_ref, y_ref, color="#222222", lw=1.0, ls=(0, (3, 2)), zorder=3)
    ax.text(6.6, 0.42, r"$\propto (\tau / T_{\mathrm{beat}})^{-2}$", fontsize=7.5, fontweight="bold", color="#111111", rotation=-29, ha="center")

    # Physiological operating range bracket (tau/T in [0.8, 2.5])
    ax.axvspan(0.8, 2.5, color="#ECEFF4", alpha=0.80, zorder=1)
    ax.text(1.42, 0.014, "In-vivo\nrange", ha="center", va="bottom", fontsize=6.6, color=C_CHAR, style="italic")

    ax.set_xlim(0.045, 23.0)
    ax.set_ylim(0.008, 220.0)
    ax.set_xlabel(r"Dimensionless $\tau / T_{\mathrm{beat}}$")
    ax.set_ylabel(r"Directional $F_{u_\tau u_\tau}$ (AC shape)")
    ax.set_title(r"(b) Asymptotic $\Theta((\tau/T)^{-2})$ decay", loc="left", pad=5, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", framealpha=0.94, edgecolor="#CCCCCC", loc="lower left", fontsize=6.9, handlelength=1.8, borderpad=0.3)

    # --- Panel (c): Full-width horizontal forest plot of in-vivo tau signal ---
    ax = sub_bot.subplots(1, 1)
    labels = [
        "PINN $\\ln\\tau$ vs. SVR (raw within-pt, $N=55$)",
        "PINN $\\ln\\tau$ vs. SVR (controlled MAP, HR)",
        "Arterial $\\tau$ vs. SVR (arterial-fitted reference)",
        "Arterial $\\tau$ vs. age (ctrl SBP, DBP, $T$; $N=331$)",
    ]
    est = [0.175, 0.004, 0.143, -0.005]
    lo = [0.094, -0.056, 0.083, -0.118]
    hi = [0.261, 0.065, 0.202, 0.098]
    y_pos = np.arange(len(labels))[::-1]
    colors = [C_NAVY, C_RUST, C_CHAR, C_RUST]
    is_null = [False, True, False, True]

    for idx_row, yi in enumerate(y_pos):
        if idx_row % 2 == 0:
            ax.axhspan(yi - 0.44, yi + 0.44, color=C_TINT, zorder=0)
    ax.axvline(0.0, color="#555555", lw=0.85, ls="--", zorder=2)
    ax.grid(axis="x", color=C_GRID, linewidth=0.45, zorder=1)
    ax.set_axisbelow(True)

    for y, e, l, h, c, null_flag in zip(y_pos, est, lo, hi, colors, is_null):
        ax.hlines(y, l, h, color=c, lw=1.45, zorder=3)
        ax.scatter([l, h], [y, y], color=c, marker="|", s=30, linewidths=1.1, zorder=3)
        ax.scatter(
            [e], [y],
            color="white" if null_flag else c,
            edgecolors=c,
            s=36,
            linewidths=1.3 if null_flag else 0.8,
            zorder=5,
        )
        ax.text(
            h + 0.011, y,
            f"$r = {e:+.3f}$" + (" (null)" if null_flag else ""),
            va="center", ha="left", fontsize=7.4,
            fontweight="bold" if null_flag else "normal",
            color=C_RUST if null_flag else "#111111",
        )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(labels, fontsize=7.6)
    ax.set_xlim(-0.16, 0.36)
    ax.set_ylim(-0.55, len(labels) - 0.45)
    ax.set_xlabel("Correlation $r$ (95% patient-bootstrap CI)")
    ax.set_title(r"(c) In-vivo $\tau$ association attenuates to null after BP & HR adjustment", loc="left", pad=5, fontweight="bold")

    fig.savefig(FIG_DIR / "fig1_symmetry_fim.pdf", dpi=300)
    plt.close(fig)


HEMO3 = {"co_ape": {"physics": [27.4464, 28.4385, 27.2969, 27.4979, 28.1005],
    "unstructured": [27.5412, 28.4612, 27.1376, 27.4567, 28.0713],
    "nophys": [27.7554, 28.6849, 27.2215, 28.2709, 28.0873]}, "co_trend_r": {"physics": [0.2527, 0.2664, 0.2285, 0.229, 0.2545],
    "unstructured": [0.2615, 0.2757, 0.2332, 0.2397, 0.2405],
    "nophys": [0.2595, 0.2831, 0.2504, 0.2702, 0.2534]}, "svr_trend_r": {"physics": [0.3066, 0.2769, 0.3097, 0.3321, 0.3371],
    "unstructured": [0.3408, 0.2899, 0.3212, 0.3363, 0.324],
    "nophys": [0.3453, 0.303, 0.341, 0.2849, 0.329]}, "sv_trend_r": {"physics": [0.3533, 0.3699, 0.3289, 0.3419, 0.34],
    "unstructured": [0.3582, 0.3722, 0.3294, 0.3442, 0.3278],
    "nophys": [0.3665, 0.37, 0.3487, 0.3362, 0.3513]}, "sv_between_patient_rho": {"physics": [0.562, 0.461, 0.592, 0.567, 0.549],
    "unstructured": [0.56, 0.495, 0.614, 0.587, 0.599],
    "nophys": [0.532, 0.461, 0.574, 0.518, 0.535]}, "proxy": {"co_trend_r": [0.41, 0.386, 0.398, 0.41, 0.377],
    "svr_trend_r": [0.13, 0.139, 0.153, 0.146, 0.129]}}  # per-seed development-validation values (seeds 42, 7, 13, 3, 5)


def make_fig2_hemo_controls() -> None:
    """Three-head hemodynamic comparison (6.50 x 2.80 in): (a) per-seed CO error, (b) trends and SV agreement."""
    H = HEMO3
    heads = [("physics", "Physics-structured", C_NAVY, ""), ("unstructured", "Unstructured", C_TEAL, "//"),
             ("nophys", "Physics-free backbone", C_PLUM, "..")]
    fig, axes = plt.subplots(1, 2, figsize=(6.50, 2.80), gridspec_kw={"width_ratios": [0.80, 1.20]},
                             constrained_layout=True)
    rng = np.random.default_rng(7)
    ax = axes[0]
    ax.grid(axis="y", color=C_GRID, linewidth=0.48, zorder=0)
    ax.set_axisbelow(True)
    for i, (h, lab, col, ht) in enumerate(heads):
        arr = H["co_ape"][h]
        mu, sd = float(np.mean(arr)), float(np.std(arr, ddof=1))
        ax.bar(i, mu, width=0.5, color=col, alpha=0.85, edgecolor="#111111", linewidth=0.65, hatch=ht, zorder=2)
        ax.errorbar(i, mu, yerr=sd, fmt="none", ecolor="#111111", elinewidth=1.2, capsize=3.8, zorder=4)
        ax.scatter(i + rng.uniform(-0.1, 0.1, len(arr)), arr, color="#111111", edgecolors="white", linewidths=0.6,
                   s=20, zorder=5)
        ax.text(i, mu + sd + 0.35, f"{mu:.1f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.set_xticks(range(3))
    ax.set_xticklabels(["Physics-\nstructured", "Unstruc-\ntured", "Physics-free\nbackbone"], fontsize=7.6)
    ax.set_xlim(-0.6, 2.6)
    ax.set_ylim(22.0, 31.4)
    ax.set_ylabel("CO absolute error (%, $N=82$)")
    ax.set_title("(a) CO error, five seeds", loc="left", pad=6, fontweight="bold")
    ax = axes[1]
    ax.grid(axis="y", color=C_GRID, linewidth=0.48, zorder=0)
    ax.set_axisbelow(True)
    eps = [("co_trend_r", "CO trend $r$\n($N=82$)"), ("svr_trend_r", "SVR trend $r$\n($N=30$)"),
           ("sv_trend_r", "SV trend $r$\n($N=82$)"), ("sv_between_patient_rho", "SV between-\npatient $\\rho$ ($N=83$)")]
    x = np.arange(len(eps))
    w = 0.2
    for k, (h, lab, col, ht) in enumerate(heads):
        m = [np.mean(H[e][h]) for e, _ in eps]
        sd = [np.std(H[e][h], ddof=1) for e, _ in eps]
        ax.bar(x + (k - 1.5) * w, m, yerr=sd, width=w, color=col, alpha=0.88, edgecolor="#111111", lw=0.55, hatch=ht,
               capsize=2.4, error_kw={"lw": 1.0, "ecolor": "#111111"}, label=lab, zorder=3)
    pm = [np.mean(H["proxy"]["co_trend_r"]), np.mean(H["proxy"]["svr_trend_r"])]
    ps = [np.std(H["proxy"]["co_trend_r"], ddof=1), np.std(H["proxy"]["svr_trend_r"], ddof=1)]
    ax.bar(x[:2] + 1.5 * w, pm, yerr=ps, width=w, color=C_OCHRE, alpha=0.9, edgecolor="#111111", lw=0.55,
           capsize=2.4, error_kw={"lw": 1.0, "ecolor": "#111111"}, label=r"Proxy $\ln(\mathrm{PP}\cdot\mathrm{HR})$",
           zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([l for _, l in eps], fontsize=7.4)
    ax.set_ylim(0.0, 0.80)
    ax.set_ylabel("Correlation (mean $\\pm$ seed SD)")
    ax.set_title("(b) Trends and between-patient SV", loc="left", pad=6, fontweight="bold")
    ax.legend(frameon=True, facecolor="white", edgecolor="#CCCCCC", loc="upper left", ncol=2, fontsize=6.8,
              columnspacing=0.8, handlelength=1.4)
    fig.savefig(FIG_DIR / "fig2_hemo_controls.pdf", dpi=300)
    plt.close(fig)


def make_fig2() -> None:
    """Minimal Academic 1x2 Forest + Diverging Sign-Reversal Dumbbell (6.50 x 3.40 in)."""
    fig, axes = plt.subplots(
        1, 2, figsize=(6.50, 3.40),
        gridspec_kw={"width_ratios": [1.0, 1.04]},
        constrained_layout=True,
    )

    # --- Panel (a): Cross-channel morphology associations ---
    ax = axes[0]
    indices = ["PC1 (12 feat.)", "Morphology head", "b/a ratio", "Crest time", "Aging index", "c/a ratio"]
    pulsedb = [0.525, 0.450, 0.326, 0.304, 0.266, -0.213]
    pulsedb_lo = [0.449, 0.376, 0.228, 0.211, 0.160, -0.317]
    pulsedb_hi = [0.594, 0.524, 0.415, 0.394, 0.359, -0.109]
    mimic = [0.365, 0.331, 0.286, 0.125, 0.193, -0.223]
    finom = [0.460, 0.598, 0.614, 0.511, 0.524, -0.545]
    dpdt = [-0.252, np.nan, -0.064, -0.145, -0.051, 0.011]

    y = np.arange(len(indices))[::-1]
    for idx_row, yi in enumerate(y):
        if idx_row % 2 == 0:
            ax.axhspan(yi - 0.45, yi + 0.45, color=C_TINT, zorder=0)
    ax.axvline(0.0, color="#555555", lw=0.85, ls="--", zorder=1)
    ax.grid(axis="x", color=C_GRID, linewidth=0.45, zorder=1)
    ax.set_axisbelow(True)

    ax.errorbar(
        pulsedb, y + 0.19,
        xerr=[[p - l for p, l in zip(pulsedb, pulsedb_lo)], [h - p for p, h in zip(pulsedb, pulsedb_hi)]],
        fmt="o", color=C_NAVY, ecolor=C_NAVY, mec="white", mew=0.55,
        elinewidth=1.25, capsize=2.4, ms=4.5, label="PulseDB (95% CI)", zorder=5,
    )
    ax.scatter(mimic, y + 0.04, color=C_TEAL, marker="s", s=24, edgecolors="white", linewidths=0.5, label="MIMIC-BP", zorder=4)
    ax.scatter(finom, y - 0.09, color=C_OCHRE, marker="^", s=28, edgecolors="white", linewidths=0.5, label="Finometer", zorder=4)
    valid_dp = [i for i, v in enumerate(dpdt) if np.isfinite(v)]
    ax.scatter([dpdt[i] for i in valid_dp], [y[i] - 0.22 for i in valid_dp], color=C_RUST, marker="x", s=26, linewidths=1.25, label=r"Peak $dP/dt$ ctrl", zorder=4)

    ax.set_yticks(y)
    ax.set_yticklabels(indices, fontsize=7.6)
    ax.set_xlim(-0.68, 0.72)
    ax.set_ylim(-0.55, len(indices) - 0.45)
    ax.set_xlabel("Partial $r$ vs. arterial reflection index")
    ax.set_title("(a) Cross-channel morphology", loc="left", pad=34, fontweight="bold")
    ax.legend(
        frameon=True, facecolor="white", edgecolor="#CCCCCC",
        loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2,
        fontsize=6.8, handletextpad=0.35, columnspacing=1.05, handlelength=1.4, borderpad=0.3,
    )

    # --- Panel (b): Diverging Sign-Reversal Dumbbell Plot ---
    ax = axes[1]
    pub_names = ["b/a", "c/a *", "Aging idx *", "Refl. idx", "Crest time *", "IPA *", "PWV-fit *"]
    pwdb_pwv = [0.334, 0.473, -0.293, 0.658, -0.335, 0.000, 0.836]
    pwdb_age = [0.118, 0.432, -0.276, 0.224, -0.491, 0.369, 0.636]   # simulator_mismatch_sensitivity.json (PWV-fit: held-out PWDB half)
    real_age = [0.141, -0.185, 0.165, 0.201, 0.27, -0.138, -0.119]   # simulator_mismatch_sensitivity.json (PWV-fit: held-out PWDB half)
    real_lo = [0.029, -0.285, 0.061, 0.096, 0.167, -0.241, -0.219]   # simulator_mismatch_sensitivity.json (PWV-fit: held-out PWDB half)
    real_hi = [0.243, -0.077, 0.263, 0.301, 0.375, -0.04, -0.013]   # simulator_mismatch_sensitivity.json (PWV-fit: held-out PWDB half)

    y2 = np.arange(len(pub_names))[::-1]
    for idx_row, yi in enumerate(y2):
        if idx_row % 2 == 0:
            ax.axhspan(yi - 0.45, yi + 0.45, color=C_TINT, zorder=0)
    ax.axvline(0.0, color="#555555", lw=0.85, ls="--", zorder=1)
    ax.grid(axis="x", color=C_GRID, linewidth=0.45, zorder=1)
    ax.set_axisbelow(True)

    for yi, sim_v, real_v in zip(y2, pwdb_age, real_age):
        flipped = (sim_v * real_v) < 0
        ax.hlines(
            yi, min(sim_v, real_v), max(sim_v, real_v),
            color=C_RUST if flipped else "#CCCCCC",
            lw=1.85 if flipped else 1.0,
            alpha=0.85 if flipped else 0.90,
            zorder=2,
        )

    ax.scatter(pwdb_pwv, y2 + 0.20, color=C_PLUM, marker="D", s=22, edgecolors="white", linewidths=0.45, label="PWDB vs. PWV", zorder=4)
    ax.scatter(pwdb_age, y2, color=C_OCHRE, marker="^", s=30, edgecolors="white", linewidths=0.5, label="PWDB vs. Age", zorder=5)
    ax.errorbar(
        real_age, y2,
        xerr=[[r - l for r, l in zip(real_age, real_lo)], [h - r for r, h in zip(real_age, real_hi)]],
        fmt="o", color=C_NAVY, ecolor=C_NAVY, mec="white", mew=0.55,
        elinewidth=1.25, capsize=2.3, ms=4.5, label="PulseDB vs. Age", zorder=6,
    )
    ax.plot([], [], color=C_RUST, lw=1.85, label="Sign reversal (*)")

    ax.set_yticks(y2)
    ax.set_yticklabels(pub_names, fontsize=7.6)
    ax.set_xlim(-0.62, 0.96)
    ax.set_ylim(-0.55, len(pub_names) - 0.45)
    ax.set_xlabel("Partial $r$ (controlling SBP, DBP, HR)")
    ax.set_title("(b) In-silico vs. human sign flips", loc="left", pad=34, fontweight="bold")
    ax.legend(
        frameon=True, facecolor="white", edgecolor="#CCCCCC",
        loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=2,
        fontsize=6.8, handletextpad=0.35, columnspacing=1.05, handlelength=1.4, borderpad=0.3,
    )

    fig.savefig(FIG_DIR / "fig3_reflection_divergence.pdf", dpi=300)
    plt.close(fig)


def main() -> None:
    fim_cal = fim_metrics(1.2, 1.0, "calibrated")
    fim_dc = fim_metrics(1.2, 1.0, "dc_removed")
    fim_std = fim_metrics(1.2, 1.0, "standardized")

    asym_res = asymptotic_scaling_benchmark()
    snr_sweep = snr_sweep_benchmark()

    traj_noisy_fixed = run_inverse_trajectories(1.2, 1.2, snr_db=25.0, multi_noise=False, noise_stage="post")
    traj_noisy_multi = run_inverse_trajectories(1.2, 1.2, snr_db=25.0, multi_noise=True, noise_stage="post")
    traj_clean = run_inverse_trajectories(1.2, 1.2, snr_db=None, multi_noise=False, noise_stage="post")
    rcr_check = reservoir_symmetry_check()

    make_fig1(traj_noisy_fixed, asym_res)
    make_fig2_hemo_controls()
    make_fig2()

    strip_keys = {"trajectories", "fixed_target"}
    summary = {
        "provenance": {
            "synthetic_ode": "Direct exact periodic 2-element/3-element Windkessel solver + scipy L-BFGS-B in (ln R, ln C), bounds [-4, 4]",
            "fig1c_empirical_sources": [
                "archived aggregate output: physiology_tau_s42-7-13-3-5_bin60.txt (values embedded in this script)",
                "archived aggregate output: gate0_tau_reference.txt (values embedded in this script)",
            ],
            "fig2_hemo_sources": [
                "archived aggregate output: hemodynamic_three_head_summary_val.json (values embedded in this script)",
                "archived aggregate output: hemodynamic_model_seeds_{42,7,13,3,5}.txt (values embedded in this script)",
            ],
            "fig3_reflection_sources": [
                "archived aggregate output: validate_against_real_aix.txt (values embedded in this script)",
                "archived aggregate output: paired_bootstrap_stiffness.txt (values embedded in this script)",
                "archived aggregate output: falsify_published_indices.txt (values embedded in this script)",
                "archived aggregate output: fit_index_on_pwv.txt (values embedded in this script)",
                "archived aggregate output: transfer_pwv_index.txt (values embedded in this script)",
                "archived aggregate output: simulator_mismatch_sensitivity.json (values embedded in this script)",
            ],
        },
        "fim_at_tau_1p2": {"calibrated": fim_cal, "dc_removed": fim_dc, "standardized": fim_std},
        "asymptotic_scaling": {
            k: {sk: sv for sk, sv in v.items() if sk not in ("F_utau", "s_ratio_std", "s_ratio_cal")}
            for k, v in asym_res["waveforms"].items()
        },
        "snr_sweep_pre_vs_post": snr_sweep,
        "inverse_25dB_fixed_target": {
            m: {k: v for k, v in traj_noisy_fixed[m].items() if k not in strip_keys}
            for m in ("standardized", "calibrated")
        },
        "inverse_25dB_multi_noise": {
            m: {k: v for k, v in traj_noisy_multi[m].items() if k not in strip_keys}
            for m in ("standardized", "calibrated")
        },
        "inverse_noisefree": {
            m: {k: v for k, v in traj_clean[m].items() if k not in strip_keys}
            for m in ("standardized", "calibrated")
        },
        "rcr_symmetry": rcr_check,
    }
    (GEN_DIR / "physics_benchmark.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"asymptotic_scaling": summary["asymptotic_scaling"], "snr_sweep": snr_sweep}, indent=2))


if __name__ == "__main__":
    main()
