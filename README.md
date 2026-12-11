# Scaling symmetry and information degeneration in normalized Windkessel inverse problems

Synthetic benchmark code accompanying the manuscript *Structural Non-Identifiability and Information Degeneration in
Windkessel Physics-Informed Neural Networks Under Scale-Normalized Observations*.

It needs no patient data and runs in a few seconds:

```sh
pip install -r requirements.txt
python3 scripts/pinn_windkessel_symmetries.py   # writes generated/physics_benchmark.json and figures/*.pdf
python3 scripts/phase_projection_and_rank.py    # writes generated/phase_projection_and_rank.json
python3 check_expected.py                       # reruns both and compares every value with expected/
```

## What it computes

- Exact periodic steady-state two-element and three-element (RCR) Windkessel solutions for four periodic inflow
  waveforms, each normalized to unit stroke volume over the 0.8 s beat (mean flow 1.25).
- Jacobian singular values and directional sensitivity under calibrated, DC-removed (at tau = 1.2 s) and
  AC-standardized pressure; the 35-point sweep over x = tau / T_beat in [0.05, 20], the high-x log-log slopes and
  the local slope inside the in-vivo band x = 0.8-2.5.
- RCR Jacobian rank with known phase and with a nuisance cyclic phase (augmented rank and parameter rank).
- Unknown-phase sensitivity (phase direction projected out) for the four inflows, its high-x slope and the
  closed-form retained fraction rho; the analytic RCR determinant checked against finite differences; the effect of
  the 0.05 floor of the dual-harmonic inflow; and whether any inverse fit reached the optimizer bounds.
- Direct inverse fits in (ln R, ln C) with bound-constrained L-BFGS-B (ln R, ln C in [-4, 4]; projected-gradient
  tolerance 1e-6, 120 iterations, 24 initializations; unclipped objective),
  noise-free, at fixed 25 dB, and over 24-draw SNR sweeps from 10 to 40 dB with pre- and post-normalization noise.

## Figures

Figure 1 panels a and b and all JSON values come from the synthetic computation above. The clinical panels (Figure 1c,
Figures 2 and 3) are drawn from archived aggregate results whose values are embedded in the script; reproducing those
aggregates themselves requires the source databases cited in the manuscript (VitalDB, PulseDB, MIMIC-BP, the Finometer
volunteer cohort and the Pulse Wave Database) under their access terms. No patient-level data are included here.

## Environment

`expected/physics_benchmark.json` was produced with Python 3.13.1, NumPy 2.3.2, SciPy 1.17.1 and Matplotlib 3.10.8.
Other NumPy/SciPy versions can move optimizer end points slightly (the stopping tolerance sets the floor of the
noise-free tau error); `check_expected.py` checks key sets, list lengths, integers and flags exactly and floats with a combined
absolute/relative tolerance, and reports the largest relative deviation.

## Licence

MIT (`LICENSE`).
