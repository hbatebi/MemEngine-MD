#!/usr/bin/env python3
import sys
import os
os.environ["PYTHONUNBUFFERED"] = "1"
"""
MemEngine-MD low-level analysis engine.

The engine extracts three position-dependent friction descriptions from
restrained umbrella-sampling trajectories and propagates each through the same
one-dimensional mean-first-passage-time (MFPT) calculation:

  1. ``gamma_eff`` -- memory-renormalized effective friction from a
     multi-exponential position-autocorrelation model;
  2. ``gamma_pos`` -- position-autocorrelation friction from the linear
     autocorrelation integral;
  3. ``gamma_sol`` -- solvent-force Green-Kubo friction from reconstructed
     environmental force fluctuations.

All three kinetic calculations use the same free-energy profile, boundaries
and numerical integration grid. The default fitting and convergence settings
match the analysis protocol reported with the accompanying manuscript, while
system-specific physical inputs remain configurable.

The public command-line interface is ``memengine-md``.
"""

import argparse
import gc
import glob
import json
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import scipy.optimize

try:
    from scipy.signal import savgol_filter
    HAS_SAVGOL = True
except ImportError:
    HAS_SAVGOL = False

try:
    import scipy.fft
    HAS_SCIPY_FFT = True
except ImportError:
    HAS_SCIPY_FFT = False

try:
    from joblib import Parallel, delayed
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False

from matplotlib.lines import Line2D
import matplotlib as mpl

# ═════════════════════════════════════════════════════════════════════════════
# PUBLICATION FIGURE STYLE LAYER
# -----------------------------------------------------------------------------
# Shared plotting conventions for the supplementary diagnostic suite.
#
# Unit note: gamma in kJ ps mol^-1 nm^-2 is NUMERICALLY identical to u/ps,
# because 1 kJ/mol = 1 amu nm^2 ps^-2 exactly in MD (amu, nm, ps) units.
# Hence the S11 / friction axes are labelled [u/ps] with NO numerical change.
# ═════════════════════════════════════════════════════════════════════════════

PUB_MD_COLOR    = "#1f77b4"   # blue   - all "MD" / simulation curves
PUB_FIT_COLOR   = "#ff7f0e"   # orange - all "Fit" curves
PUB_ZERO_COLOR  = "#999999"   # gray dashed zero line
PUB_TSIM_CMAP   = "rainbow"   # convergence scans coloured by t_sim
CONV_CXX_YMIN     = 1e-8        # C^xx convergence-scan y-axis floor (the convergence diagnostic)
CONV_CXX_DECADES_FLOOR  = 1e6   # C^xx floor = peak / this (~6 decades)
CONV_FSOL_DECADES_FLOOR = 1e4   # F^sol floor = peak / this (~4 decades)
PUB_GEFF_COLOR  = "#1f77b4"   # gamma_eff : blue circles
PUB_GSOL_COLOR  = "#ff7f0e"   # gamma_sol : orange triangles
PUB_GPOS_COLOR  = "#2ca02c"   # gamma_pos : green pentagons
PUB_GEFFSM_COLOR  = "#d62728" # smoothed gamma_eff : large red circles
PUB_GEFFFIT_COLOR = "#d62728" # gamma_eff^fit : red line

LBL_T_PS       = r"$t$ [ps]"
LBL_X_NM       = r"$x$ [nm]"
LBL_PX         = r"$P(x)$ [1/nm]"
LBL_U_KBT      = r"$U/k_\mathrm{B}T$"
LBL_CXX        = r"$C^{xx}(t)$ [nm$^2$]"
LBL_CXX_RUNINT = r"$\int_0^t \mathrm{d}s\,C^{xx}(s)$ [nm$^2$ps]"
LBL_FSOL       = r"$\langle F^\mathrm{sol}(0)F^\mathrm{sol}(t)\rangle$ [u$^2$ nm$^2$ ps$^{-4}$]"
LBL_FSOL_RUNINT = (r"$\int_0^t \mathrm{d}s\,\langle F^\mathrm{sol}(0)"
                   r"F^\mathrm{sol}(s)\rangle$ [u$^2$ nm$^2$ ps$^{-3}$]")
LBL_GAMMA_UPS  = r"$\gamma$ [u/ps]"
LBL_GEFF_UPS   = r"$\gamma_\mathrm{eff}$ [u/ps]"


def apply_publication_style():
    """Set rcParams to mimic the published SI (clean, in-ticks, no grid)."""
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 150,
        "font.size": 10,
        "axes.titlesize": 10,
        "axes.labelsize": 11,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 10,
        "axes.linewidth": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "axes.grid": False,
        "legend.frameon": False,
        "mathtext.default": "regular",
    })


def publication_grid(n_panels, ncols=4, panel_w=2.7, panel_h=2.0):
    """Create an SI-style small-multiple grid for n_panels; hide extras."""
    nrows = int(np.ceil(n_panels / ncols))
    fig, axs = plt.subplots(nrows, ncols,
                            figsize=(panel_w * ncols, panel_h * nrows),
                            squeeze=False)
    axs_flat = axs.flatten()
    for j in range(n_panels, len(axs_flat)):
        axs_flat[j].set_visible(False)
    return fig, axs_flat, nrows, ncols


def publication_md_fit_legend(fig):
    """Centered 'MD' / 'Fit' legend above the grid, SI-style."""
    handles = [Line2D([0], [0], color=PUB_MD_COLOR, lw=1.5, label="MD"),
               Line2D([0], [0], color=PUB_FIT_COLOR, lw=1.5, label="Fit")]
    fig.legend(handles=handles, loc="upper center", ncol=2,
               bbox_to_anchor=(0.5, 1.005), frameon=False)


def publication_panel_title(ax, x0_val):
    """SI-style per-panel title: x_0 = VALUE [nm]."""
    ax.set_title(rf"$x_0 = {x0_val:.3g}$ [nm]", fontsize=9)


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────
def parse_args():
    p = argparse.ArgumentParser(
        description="3-method MFPT from umbrella sampling "
                    "(gamma_eff, gamma_pos, gamma_sol)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    # Files
    p.add_argument("--pmf", default="profile.xvg",
                   help="Two-column PMF file: x, U(x). Ignored when "
                        "--pmf-bootstrap/--pmf-bs is supplied.")
    p.add_argument("--pmf-bootstrap", "--pmf-bs", dest="pmf_bootstrap",
                   default=None, metavar="FILE",
                   help="GROMACS gmx wham bootstrap result (e.g. bsResult.xvg) "
                        "with columns x, mean PMF, stddev. Enables PMF and MFPT "
                        "uncertainty bands while preserving --pmf behaviour.")
    p.add_argument("--pmf-error-scale", dest="pmf_error_scale", type=float,
                   default=1.0,
                   help="Multiplier applied to the bootstrap PMF stddev. "
                        "1.0 plots/propagates mean +/- 1 sigma.")
    p.add_argument("--pullx", default="umb*_pullx.xvg")

    # Physics
    p.add_argument("--kbt", type=float, default=8.314e-3 * 310.15,
                   help="k_B T in kJ/mol (default = 310.15 K)")
    p.add_argument("--dt",  type=float, default=0.02,
                   help="Pull output time step in ps")
    p.add_argument("--k-umbrella", dest="k_umbrella", type=float, default=1000.0,
                   help="Umbrella force constant K in kJ/(mol nm^2). "
                        "Used for gamma_pos and gamma_sol.")

    # Correlation settings
    p.add_argument("--trunc-ns",      type=float, default=None,
                   help="C^xx fit/correlation lag in ns. Default: half of each trajectory, matching the publication analysis protocol.")
    p.add_argument("--trunc-max-ns",  type=float, default=None,
                   help="Adaptive-mode maximum lag in ns. Default: half of each trajectory.")
    p.add_argument("--trunc-step-ns", type=float, default=5.0)
    p.add_argument("--cov-low",  type=float, default=80.0)
    p.add_argument("--cov-high", type=float, default=100.0)
    p.add_argument("--adaptive", action="store_true")
    p.add_argument("--end-ns",   type=float, default=None)
    p.add_argument("--nexp",     type=int,   default=4)
    p.add_argument("--nsub",     type=int,   default=10000)
    p.add_argument("--stride",   type=int,   default=1,
                   help="Read every Nth frame for the C^xx pipeline. "
                        "gamma_sol always uses the un-strided trajectory.")

    # gamma_sol settings (Daldrop method)
    p.add_argument("--skip-gamma-sol", dest="skip_gamma_sol", action="store_true",
                   help="Skip solvent-force friction. Use for coarse or already-strided trajectories that do not retain high-frequency force information.")

    p.add_argument("--gsol-frames", dest="gsol_frames", type=int, default=0,
                   help="Number of raw, un-strided frames per window used for gamma_sol. "
                        "Default 0 means use the full available trajectory, matching the publication analysis protocol.")
    p.add_argument("--gsol-trunc-ps", dest="gsol_trunc_ps", type=float, default=None,
                   help="DEPRECATED / ignored for the gamma_sol value. gamma_sol "
                        "is now computed from the analytic fitted integral: from the analytic "
                        "integral (sum_i g_i)/kBT of the C_FF multi-exponential "
                        "fit over half the trajectory. This flag, if given, only "
                        "limits how far C_FF is computed for the S7/S8 PLOTS.")
    p.add_argument("--sg-window", dest="sg_window", type=int, default=11,
                   help="Savitzky-Golay window length (odd).")
    p.add_argument("--sg-poly", dest="sg_poly", type=int, default=3,
                   help="Savitzky-Golay polynomial order (> deriv).")

    # Force scan
    p.add_argument("--force-max",     type=float, default=0.0)
    p.add_argument("--force-n",       type=int,   default=40)
    p.add_argument("--system-length", type=float, default=0.0)

    # Gamma clamping
    p.add_argument("--clamp", action="store_true",
                   help="Clamp gamma profiles beyond sampled range to last value.")

    # Manual endpoints
    p.add_argument("--xs-user", type=float, default=None)
    p.add_argument("--xf-user", type=float, default=None)

    # Performance
    p.add_argument("--njobs", type=int, default=1)

    # Output
    p.add_argument("--out", default="memengine_results")
    p.add_argument("--no-plots", action="store_true",
                   help="Write numerical JSON/CSV outputs and optional scans, then skip the standard figure suite.")
    p.add_argument("--quick-plots", action="store_true",
                   help="Write only the compact PMF, friction, MFPT and MFPT-bar figures; "
                        "skip the large per-window supplementary figure suite.")

    p.add_argument("--fmt", default="svg",
                   help="Output format(s): svg, png, pdf, both, all, or a "
                        "comma-separated list such as svg,png.")

    # Robustness/convergence diagnostics
    p.add_argument("--nexp-scan", dest="nexp_scan", action="store_true",
                   help="After main run, refit C^xx with several n_exp values "
                        "and produce quantitative fit-quality / robustness "
                        "figures (S11-S13).")
    p.add_argument("--nexp-values", dest="nexp_values", default="2,3,4,5,6",
                   help="Comma-separated list of n_exp values used by "
                        "--nexp-scan, e.g. '2,3,4,5,6'.")
    p.add_argument("--conv-scan", dest="conv_scan", action="store_true",
                   help="Recompute C^xx using increasing fractions of each "
                        "window's trajectory and overlay them "
                        "(publication convergence diagnostic).")
    p.add_argument("--conv-fractions", dest="conv_fractions",
                   default="auto",
                   help="Trajectory fractions used by --conv-scan. Either a "
                        "comma-separated list (e.g. '0.33,0.66,1.0'), or 'auto' "
                        "to pick fractions scaled to each trajectory's length "
                        "(incremental chunks, ~0.5 ns steps, capped "
                        "at ~20 curves).")
    p.add_argument("--conv-stride", dest="conv_stride", type=int, default=50,
                   help="Decimation applied to the trajectory FOR THE "
                        "CONVERGENCE SCANS ONLY (cxx_convergence_scan and "
                        "fsol_convergence_scan). The scan now runs the lag out "
                        "to the full trajectory, which on "
                        "multi-GB trajectories OOM-kills at full resolution. "
                        "The scan is a log-t diagnostic where sub-ns detail is "
                        "invisible, so striding (default 50x) makes the FFTs "
                        "tractable with no visible change. Does NOT affect the "
                        "gamma values, which come from the full-resolution main "
                        "pass. Set 1 to disable.")
    p.add_argument("--latex-tables", dest="latex_tables", action="store_true",
                   help="Also write LaTeX tables (per-window friction; "
                        "smoothed-group friction) to OUTDIR/.")

    return p.parse_args()


# ─────────────────────────────────────────────────────────────────────────────
# I/O & utility (unchanged from destiny)
# ─────────────────────────────────────────────────────────────────────────────
def parse_xvg(filename: str, verbose: bool = False) -> np.ndarray:
    """Read a GROMACS pullx .xvg or pre-converted .npy."""
    import os, time
    ext = os.path.splitext(filename)[1].lower()

    if verbose:
        size_mb = os.path.getsize(filename) / (1024 * 1024)
        sys.stdout.write(f"  reading {os.path.basename(filename)} "
                         f"({size_mb:.1f} MB)...")
        sys.stdout.flush()
    t0 = time.time()

    arr = None
    if ext == ".npy":
        arr = np.load(filename, allow_pickle=False)
        if arr.ndim == 1:
            arr = arr.reshape(-1, 2) if arr.size % 2 == 0 else arr.reshape(1, -1)
        if arr.shape[1] < 2:
            raise ValueError(f".npy file has {arr.shape[1]} cols")
        arr = arr[:, :2]
    else:
        try:
            import pandas as pd
            df = pd.read_csv(filename, sep=r'\s+', comment='#', header=None,
                             usecols=[0, 1], engine='c', on_bad_lines='skip',
                             dtype=np.float64, skip_blank_lines=True)
            arr = df.values
            arr = arr[~np.isnan(arr).any(axis=1)]
        except ImportError:
            pass
        except Exception:
            arr = None

        if arr is None:
            try:
                arr = np.loadtxt(filename, comments=('#', '@'), usecols=(0, 1))
            except Exception:
                arr = None

        if arr is None:
            rows = []
            with open(filename) as fh:
                for line in fh:
                    s = line.strip()
                    if not s or s[0] in ('#', '@'):
                        continue
                    try:
                        cols = s.split()
                        rows.append([float(cols[0]), float(cols[1])])
                    except (ValueError, IndexError):
                        continue
            arr = np.asarray(rows)

    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if len(arr) >= 3 and arr[-1, 0] <= arr[-2, 0]:
        arr = arr[:-1]

    if verbose:
        dt_total = time.time() - t0
        sys.stdout.write(f" {len(arr):,} rows "
                         f"({arr[-1, 0]/1000.0:.1f} ns) [{dt_total:.1f} s]\n")
        sys.stdout.flush()
    return arr


def parse_pmf_xvg(filename: str, require_error: bool = False):
    """Read a PMF XVG file with either 2 or 3 numeric columns.

    When ``require_error`` is true, the third column is interpreted as the
    pointwise standard deviation written by ``gmx wham -nBootstrap``.
    """
    rows = []
    with open(filename, encoding="utf-8", errors="replace") as fh:
        for line in fh:
            text = line.strip()
            if not text or text[0] in ("#", "@"):
                continue
            cols = text.split()
            if len(cols) < 2:
                continue
            try:
                row = [float(cols[0]), float(cols[1])]
                if len(cols) >= 3:
                    row.append(float(cols[2]))
                rows.append(row)
            except ValueError:
                continue

    if not rows:
        raise ValueError(f"No numeric PMF data found in '{filename}'")
    ncols = max(len(r) for r in rows)
    if require_error and ncols < 3:
        raise ValueError(
            f"'{filename}' has no third PMF-error column. Use --pmf for a "
            "regular two-column profile, or supply bsResult.xvg from "
            "gmx wham -nBootstrap."
        )

    need_cols = 3 if require_error else 2
    rows = [r for r in rows if len(r) >= need_cols]
    arr = np.asarray(rows, dtype=float)
    x = arr[:, 0]
    U = arr[:, 1]
    U_err = np.abs(arr[:, 2]) if require_error else None

    finite = np.isfinite(x) & np.isfinite(U)
    if U_err is not None:
        finite &= np.isfinite(U_err)
    x, U = x[finite], U[finite]
    if U_err is not None:
        U_err = U_err[finite]
    if x.size < 2:
        raise ValueError(f"Need at least two finite PMF points in '{filename}'")

    order = np.argsort(x, kind="mergesort")
    x, U = x[order], U[order]
    if U_err is not None:
        U_err = U_err[order]
    keep = np.r_[True, np.diff(x) > 0]
    x, U = x[keep], U[keep]
    if U_err is not None:
        U_err = U_err[keep]
    if x.size < 2 or not np.all(np.diff(x) > 0):
        raise ValueError(f"PMF x values in '{filename}' are not strictly increasing")
    return x, U, U_err


def subsample_logspace(data: np.ndarray, n: int, dt: float, base: float = 2.0):
    if n >= len(data):
        return np.arange(len(data), dtype=float) * dt, data
    end = np.log(len(data)) / np.log(base)
    idxs = np.unique(np.logspace(0, end, n, base=base, dtype=int)) - 1
    return idxs.astype(float) * dt, data[idxs]


def resolve_conv_fractions(spec, traj_len_ns,
                           step_ns=0.5, max_curves=20, min_curves=3):
    """
    Turn the --conv-fractions argument into an explicit, sorted list of
    fractions in (0, 1].

    spec : str
        Either 'auto' (case-insensitive) or a comma-separated list of floats.
    traj_len_ns : float
        Length of the (shortest) trajectory in ns, used only for 'auto'.

    'auto' behaviour (incremental chunks):
        Choose n curves so that each adds roughly `step_ns` of trajectory,
        i.e. n = round(traj_len_ns / step_ns), clamped to [min_curves,
        max_curves]. Fractions are then evenly spaced and always include 1.0.
        Example: 750 ns, step 0.5 ns -> 20 curves (capped) at
        0.05, 0.10, ..., 1.00.

    Explicit list: parsed strictly. A bad token raises ValueError (loud),
    rather than silently falling back to a hidden default.
    """
    if isinstance(spec, str) and spec.strip().lower() == "auto":
        if not np.isfinite(traj_len_ns) or traj_len_ns <= 0:
            n = min_curves
        else:
            n = int(round(traj_len_ns / float(step_ns)))
            n = max(min_curves, min(max_curves, n))
        fracs = [round((i + 1) / n, 4) for i in range(n)]
        return fracs

    # Explicit comma-separated list — parse strictly, fail loudly on garbage.
    toks = [t for t in str(spec).split(",") if t.strip() != ""]
    if not toks:
        raise ValueError(f"--conv-fractions: empty specification {spec!r}")
    try:
        fracs = [float(t) for t in toks]
    except ValueError as exc:
        raise ValueError(
            f"--conv-fractions: could not parse {spec!r} as a comma-separated "
            f"list of numbers (or the literal 'auto'). Offending value: {exc}"
        ) from None
    fracs = [f for f in fracs if 0.0 < f <= 1.0]
    if not fracs:
        raise ValueError(
            f"--conv-fractions: no fractions in (0, 1] after parsing {spec!r}")
    return sorted(set(fracs))


def pos_autocorr(pos: np.ndarray, trunc: int) -> np.ndarray:
    """FFT mean-subtracted position autocorrelation, up to `trunc` lags.

    Memory-efficient: uses a real FFT and pads only to >= n + trunc (the
    minimum needed for a non-circular correlation out to `trunc` lags),
    rather than always zero-padding to 2n. This keeps the working arrays
    small when trunc << n (e.g. convergence scans on long trajectories).
    """
    pos = np.asarray(pos, dtype=np.float64)
    pos = pos - pos.mean()
    n = len(pos)
    trunc = int(min(trunc, n))
    # Linear (non-circular) autocorrelation to `trunc` lags needs length
    # >= n + trunc - 1; round up to a fast FFT size.
    nfft = int(scipy.fft.next_fast_len(n + trunc)) if HAS_SCIPY_FFT \
        else _next_pow2(n + trunc)
    fft = np.fft.rfft(pos, n=nfft)
    power = fft.real**2 + fft.imag**2
    del fft
    corr = np.fft.irfft(power, n=nfft)[:trunc]
    del power
    corr /= np.linspace(n, n - trunc + 1, trunc)
    return corr


def _next_pow2(m: int) -> int:
    p = 1
    while p < m:
        p <<= 1
    return p


def integral_convergence(corr: np.ndarray, dt: float) -> np.ndarray:
    return np.cumsum(corr**2) * dt


def auto_p0(corr: np.ndarray, dt: float, nexp: int) -> np.ndarray:
    Cxx0 = corr[0]
    t = np.arange(len(corr)) * dt
    target = Cxx0 / np.e
    below = np.where(corr < target)[0]
    idx_e = int(below[0]) if below.size else min(len(corr) - 1, max(10, len(corr) // 20))
    t_e = t[idx_e] if idx_e > 0 else dt * 10
    tau_min = max(dt * 3, t_e * 0.05)
    tau_max = min(t[-1] * 0.3, t_e * 20.0)
    taus = np.logspace(np.log10(tau_min), np.log10(tau_max), nexp)
    p0 = []
    for tau in taus:
        p0.extend([(Cxx0 / nexp) * tau, tau])
    return np.array(p0)


def cxx_model(t: np.ndarray, *params) -> np.ndarray:
    """C^xx_fit(t) = Σ_i (A_i/τ_i) exp(-t/τ_i)."""
    out = np.zeros_like(t, dtype=float)
    for i in range(len(params) // 2):
        A = params[2*i]
        tau = np.abs(params[2*i + 1]) + 1e-30
        out += A / tau * np.exp(-t / tau)
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Friction extraction — three methods
# ─────────────────────────────────────────────────────────────────────────────
def gamma_eff_from_fit(A_arr, tau_arr, Cxx0, KBT) -> float:
    """
    Memory-renormalized effective friction:
        gamma_eff = 2 k_BT * integral_0^inf [C^xx]^2 dt / C^xx(0)^3
    Analytic integral over the multi-exponential fit.
    """
    integral = 0.0
    for i in range(len(A_arr)):
        ti = np.abs(tau_arr[i])
        integral += A_arr[i]**2 / (2.0 * ti)
        for j in range(i + 1, len(A_arr)):
            tj = np.abs(tau_arr[j])
            integral += 2.0 * A_arr[i] * A_arr[j] / (ti + tj)
    D0 = Cxx0**3 / (2.0 * integral)
    return KBT / D0


def gamma_pos_from_fit(A_arr, tau_arr, K_umb, KBT) -> float:
    """
    Hummer (2005) position-autocorrelation friction:
        gamma_pos = K^2 / (k_BT) * integral_0^inf C^xx(t) dt
    With C^xx_fit(t) = Σ (A_i/tau_i) exp(-t/tau_i), the integral is just Σ A_i.

    NOTE: per the published SI (eq S6/S7 discussion), K is the variance-based stiffness
    K = kBT / <(x-<x>)^2> of the effective harmonic well. The caller is
    responsible for passing this value; the argument name K_umb is historical.
    """
    integral = float(np.sum(np.asarray(A_arr)))   # int C^xx(t) dt over [0,inf)
    return (K_umb**2 / KBT) * integral


def compute_gamma_sol(pos_raw, dt_raw, K_umb, KBT,
                      sg_window=11, sg_polyorder=3,
                      trunc_ps=None, nexp_fit=3, fit_cff=True,
                      nsub_fit=10000, fit_fraction=0.5,
                      plot_lag_ps=None):
    """
    Solvent-force Green-Kubo friction using the publication analysis settings.

    Methodological choices matched to SI section IV:
      1. Use the full un-strided trajectory supplied by the caller.
      2. Compute v(t) and a(t) using Savitzky-Golay derivatives.
      3. Use m_eff = kBT/<v^2> and K = kBT/<(x-<x>)^2>.
      4. Compute F_sol(t) = m_eff*a(t) + K*(x(t)-<x>).
      5. Compute C_FF(t) = <F_sol(0) F_sol(t)> over the requested lag range.
      6. Fit C_FF(t) to the same positive multi-exponential form as Eq. S4,
         with n_exp=3 for solvent force by default.
      7. Return gamma_sol = (sum_i g_i)/kBT from the fitted integral.

    Important: gamma_sol is NOT taken from a hand-picked finite-lag plateau in
    this strict implementation. The finite running integral is kept only for
    S8-style plotting.

    Returns
    -------
    gamma_sol : kJ ps / (mol nm^2)
    m_eff_amu : g/mol
    diag      : dict with t_lag_ps, C_FF, run_int, fit_params, fit_integral, K_eff
    """
    if not HAS_SAVGOL:
        return np.nan, np.nan, None

    n = len(pos_raw)
    if n < max(sg_window * 20, 1000):
        return np.nan, np.nan, None

    v = savgol_filter(pos_raw, sg_window, sg_polyorder,
                      deriv=1, delta=dt_raw, mode='interp')
    a = savgol_filter(pos_raw, sg_window, sg_polyorder,
                      deriv=2, delta=dt_raw, mode='interp')

    edge = sg_window
    v = v[edge:-edge]
    a = a[edge:-edge]
    x = pos_raw[edge:-edge]
    n_eff = len(x)
    if n_eff < 100:
        return np.nan, np.nan, None

    v_mean = float(np.mean(v))
    v_var = float(np.mean((v - v_mean)**2))
    if v_var <= 0 or not np.isfinite(v_var):
        return np.nan, np.nan, None
    m_eff = KBT / v_var

    x_mean = float(np.mean(x))
    dx_var = float(np.mean((x - x_mean) ** 2))
    # SI Eq. S6 uses the local harmonic stiffness K = kBT/<(x-<x>)^2>,
    # not the bare umbrella constant. The input K_umb is only a fallback.
    K_eff = (KBT / dx_var) if (dx_var > 0 and np.isfinite(dx_var)) else K_umb

    F = m_eff * a + K_eff * (x - x_mean)
    F = F - F.mean()

    # Determine how far C_FF actually needs to be computed.
    #  - The fit uses log-spaced data up to fit_fraction * n_eff.
    #  - The PLOT only needs plot_lag_ps (capped; default = trunc_ps or full).
    # We compute C_FF to the MAX of those, so the fit window is never shrunk
    # by a plotting cap, but we never compute the giant full-lag array just to
    # store it for a plot.
    fit_lag_needed = max(2, int(fit_fraction * n_eff)) if fit_cff else 2
    if trunc_ps is None or trunc_ps <= 0:
        plot_lag_frames = n_eff
    else:
        plot_lag_frames = min(int(trunc_ps / dt_raw), n_eff)
    if plot_lag_ps is not None and plot_lag_ps > 0:
        plot_lag_frames = min(plot_lag_frames, int(plot_lag_ps / dt_raw))
    plot_lag_frames = max(2, min(plot_lag_frames, n_eff))

    n_lag = max(2, min(max(fit_lag_needed, plot_lag_frames), n_eff))

    # FFT autocorrelation; memory-efficient real-FFT padded only to >= n_eff+n_lag.
    nfft = int(scipy.fft.next_fast_len(n_eff + n_lag)) if HAS_SCIPY_FFT \
        else _next_pow2(n_eff + n_lag)
    Ffft = np.fft.rfft(F, n=nfft)
    Fpow = Ffft.real**2 + Ffft.imag**2
    del Ffft
    C_FF = np.fft.irfft(Fpow, n=nfft)[:n_lag]
    del Fpow
    C_FF /= np.linspace(n_eff, n_eff - n_lag + 1, n_lag)

    t_lag_full = np.arange(n_lag) * dt_raw

    run_int = np.zeros(n_lag)
    if n_lag > 1:
        run_int[1:] = np.cumsum(0.5 * (C_FF[1:] + C_FF[:-1]) * dt_raw)

    fit_params = None
    fit_integral = np.nan
    gamma_sol = np.nan
    fit_ok = False

    if fit_cff and n_lag > 20:
        # Use logarithmically spaced data up to half the trajectory.
        # for fitting; plot can still show the full trajectory length/noisy tail.
        fit_lag = min(n_lag, max(2, int(fit_fraction * n_eff)))
        c_fit_region = C_FF[:fit_lag]
        t_sub, c_sub = subsample_logspace(c_fit_region,
                                          min(int(nsub_fit), fit_lag),
                                          dt_raw)
        C0 = float(max(C_FF[0], 1e-300))
        try:
            # Initial integral weights g_i are positive and sum to ~C0*tau scale.
            # tau guesses span the fitting window.
            t_min = max(dt_raw * 3.0, t_sub[1] if len(t_sub) > 1 else dt_raw)
            t_max = max(t_min * 10.0, t_sub[-1] * 0.3)
            taus = np.logspace(np.log10(t_min), np.log10(t_max), nexp_fit)
            p0 = []
            for tau in taus:
                p0.extend([(C0 / nexp_fit) * tau, tau])
            p0 = np.asarray(p0, dtype=float)
            lower = np.full_like(p0, 1e-300)
            upper = np.full_like(p0, np.inf)
            # Cap each tau at the physical fit-window length. gamma_sol is the
            # ANALYTIC integral Sum_i g_i (to infinity), so an unbounded tau lets
            # the optimiser park a tiny-amplitude, enormous-tau component on the
            # noisy near-zero tail: invisible on a linear ACF plot, but it makes
            # Sum_i g_i (= the integral) diverge to ~1e8 in noisy windows. The
            # force ACF here decays within ~10 ps, so no real component can have
            # tau longer than the fit window; bounding tau <= window length kills
            # exactly the spurious mode and leaves clean windows unchanged.
            tau_max_phys = float(t_sub[-1]) if len(t_sub) > 1 else dt_raw * 100.0
            upper[1::2] = tau_max_phys
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res, _ = scipy.optimize.curve_fit(
                    cxx_model, t_sub, c_sub,
                    p0=p0, maxfev=300_000,
                    bounds=(lower, upper))
            fit_params = res
            fit_integral = float(np.sum(res[::2]))
            gamma_sol = fit_integral / KBT
            fit_ok = bool(np.isfinite(gamma_sol) and gamma_sol > 0)
            if not fit_ok:
                gamma_sol = np.nan
        except Exception:
            fit_params = None
            fit_integral = np.nan
            gamma_sol = np.nan

    # For STORAGE/plotting, trim the arrays to the plot cap. The fit above used
    # the full fit window already, so trimming here only bounds the memory held
    # in gsol_diag_lst across all windows; it does not affect gamma_sol.
    store_lag = max(2, min(plot_lag_frames, n_lag))
    C_FF_store = C_FF[:store_lag]
    run_int_store = run_int[:store_lag]
    t_lag_store = t_lag_full[:store_lag]

    diag = {
        "t_lag_ps": t_lag_store,
        "C_FF": C_FF_store,
        "run_int": run_int_store,
        "fit_params": fit_params,
        "fit_integral": fit_integral,     # integral_0^inf C_fit(t) dt = sum_i g_i
        "fit_ok": fit_ok,
        "fit_lag_ps": max(2, int(fit_fraction * n_eff)) * dt_raw,
        "K_eff": K_eff,
        # Backward-compatible keys for plotting code. They now represent the
        # fitted integral, not a plateau chosen from the noisy MD running integral.
        "plateau_val": fit_integral,
        "plateau_lo_ps": np.nan,
        "plateau_hi_ps": np.nan,
        "plateau_converged": fit_ok,
    }
    return gamma_sol, m_eff, diag


# ─────────────────────────────────────────────────────────────────────────────
# Sigmoid + MFPT
# ─────────────────────────────────────────────────────────────────────────────
def log_gamma_sigmoid(x, sigma, x0_s, w, c):
    return sigma / (1.0 + np.exp((x - x0_s) / w)) + c


def compute_mfpt_profile(U, gamma, x_grid, KBT):
    beta = 1.0 / KBT
    dx = x_grid[1] - x_grid[0]
    inner = np.cumsum(np.exp(-beta * U)) * dx
    outer = (gamma / KBT) * np.exp(beta * U) * inner
    tau_ps = np.cumsum(outer) * dx
    tau_ps -= tau_ps[np.argmin(U)]
    ps_to_s = 1e-12
    ps_to_yr = ps_to_s / (365.25 * 24 * 3600)
    return tau_ps * ps_to_s, tau_ps * ps_to_yr


def format_tau(tau_s):
    if not np.isfinite(tau_s) or tau_s <= 0:
        return f"{tau_s:.2e} s"
    if tau_s < 1e-9:
        return f"{tau_s*1e12:.2f} ps"
    if tau_s < 1e-6:
        return f"{tau_s*1e9:.2f} ns"
    if tau_s < 1e-3:
        return f"{tau_s*1e6:.2f} µs"
    if tau_s < 1.0:
        return f"{tau_s*1e3:.2f} ms"
    if tau_s < 365.25*24*3600:
        return f"{tau_s:.2f} s"
    return f"{tau_s/(365.25*24*3600):.2e} yr"


def format_tau_uncertainty(tau_s, tau_low_s, tau_high_s):
    """Format an asymmetric MFPT interval using one unit."""
    if not (np.isfinite(tau_s) and np.isfinite(tau_low_s) and
            np.isfinite(tau_high_s)):
        return format_tau(tau_s)
    tau_low_s = min(tau_low_s, tau_s)
    tau_high_s = max(tau_high_s, tau_s)
    minus = max(0.0, tau_s - tau_low_s)
    plus = max(0.0, tau_high_s - tau_s)
    year_s = 365.25 * 24 * 3600
    if tau_s < 1e-9:
        scale, unit, spec = 1e12, "ps", ".2f"
    elif tau_s < 1e-6:
        scale, unit, spec = 1e9, "ns", ".2f"
    elif tau_s < 1e-3:
        scale, unit, spec = 1e6, "µs", ".2f"
    elif tau_s < 1.0:
        scale, unit, spec = 1e3, "ms", ".2f"
    elif tau_s < year_s:
        scale, unit, spec = 1.0, "s", ".2f"
    else:
        scale, unit, spec = 1.0 / year_s, "yr", ".2e"
    return (f"{tau_s*scale:{spec}} (-{minus*scale:{spec}}/"
            f"+{plus*scale:{spec}}) {unit}")


def compute_mfpt_pmf_error_envelope(U_mean, U_err, gamma, x_grid, KBT,
                                    xs_idx, error_scale=1.0):
    """Propagate pointwise PMF +/- error curves through the MFPT integral.

    bsResult.xvg contains pointwise standard deviations but no covariance or
    individual bootstrap PMF realizations. The returned interval is therefore a
    deterministic sensitivity envelope from U-error and U+error, not a
    covariance-aware confidence interval.
    """
    U_mean = np.asarray(U_mean, dtype=float)
    U_err = np.asarray(U_err, dtype=float)
    gamma = np.asarray(gamma, dtype=float)
    if U_mean.shape != U_err.shape or U_mean.shape != gamma.shape:
        raise ValueError("U_mean, U_err, and gamma must have matching shapes")
    if error_scale < 0 or not np.isfinite(error_scale):
        raise ValueError("--pmf-error-scale must be finite and >= 0")

    candidates = []
    for sign in (-1.0, +1.0):
        U_variant = U_mean + sign * error_scale * U_err
        U_variant = U_variant - np.nanmin(U_variant)
        tau_s, tau_yr = compute_mfpt_profile(U_variant, gamma, x_grid, KBT)
        tau_s = tau_s - tau_s[xs_idx]
        tau_yr = tau_yr - tau_yr[xs_idx]
        candidates.append((tau_s, tau_yr))
    tau_s_stack = np.vstack([candidates[0][0], candidates[1][0]])
    tau_yr_stack = np.vstack([candidates[0][1], candidates[1][1]])
    return {
        "tau_s_low_profile": np.nanmin(tau_s_stack, axis=0),
        "tau_s_high_profile": np.nanmax(tau_s_stack, axis=0),
        "tau_yr_low_profile": np.nanmin(tau_yr_stack, axis=0),
        "tau_yr_high_profile": np.nanmax(tau_yr_stack, axis=0),
        "tau_s_minus_pmf_profile": candidates[0][0],
        "tau_s_plus_pmf_profile": candidates[1][0],
    }


def fit_curvature(x_grid, U_grid, idx, half_width=50):
    lo = max(0, idx - half_width)
    hi = min(len(x_grid), idx + half_width)
    coeffs = np.polyfit(x_grid[lo:hi] - x_grid[idx], U_grid[lo:hi], 2)
    return abs(2.0 * coeffs[0])


def unify_grid_axes(axs, n_used, logy=True, ydecades=None, logx=True,
                    share_x=True, share_y=True, robust_pct=None,
                    ymin_floor=None):
    """
    Give every used panel in a grid the SAME x- and y-limits, so panels are
    directly comparable across windows.

    Reads data already plotted on the first `n_used` axes, computes the global
    range, applies it to all of them.
      - logy + ydecades : log-y floor = global_peak / 10**ydecades.
      - logy, no ydecades: floor = global positive min.
      - linear y (logy=False): range from global min/max, or, if robust_pct is
        given (e.g. 1.0), from the [robust_pct, 100-robust_pct] percentiles of
        all finite y-values pooled across panels. Robust mode prevents noisy
        tail spikes in running-integral / ACF grids from blowing up the shared
        axis and squashing the real signal.
      - ymin_floor: hard lower clamp applied after the above (linear only).
    """
    import numpy as _np
    axs = _np.atleast_1d(axs).flatten()
    used = [axs[i] for i in range(min(n_used, len(axs)))
            if axs[i].get_visible()]
    if not used:
        return
    gxmin = gxmax = gymin = gymax = None
    pooled_y = []
    for ax in used:
        for ln in ax.get_lines():
            xd = _np.asarray(ln.get_xdata(), dtype=float)
            yd = _np.asarray(ln.get_ydata(), dtype=float)
            m = _np.isfinite(xd) & _np.isfinite(yd)
            if logy:
                m &= yd > 0
            if logx:
                m &= xd > 0
            if not m.any():
                continue
            xx, yy = xd[m], yd[m]
            gxmin = xx.min() if gxmin is None else min(gxmin, xx.min())
            gxmax = xx.max() if gxmax is None else max(gxmax, xx.max())
            gymin = yy.min() if gymin is None else min(gymin, yy.min())
            gymax = yy.max() if gymax is None else max(gymax, yy.max())
            if robust_pct is not None:
                pooled_y.append(yy)
    if gymax is None:
        return
    if share_y:
        if logy and ydecades is not None and gymax > 0:
            ybot, ytop = gymax / (10.0 ** ydecades), gymax * 1.8
        elif robust_pct is not None and pooled_y:
            ally = _np.concatenate(pooled_y)
            lo = _np.percentile(ally, robust_pct)
            hi = _np.percentile(ally, 100.0 - robust_pct)
            pad = 0.08 * (hi - lo if hi > lo else abs(hi) + 1e-30)
            ybot, ytop = lo - pad, hi + pad
        else:
            ybot, ytop = gymin, gymax * (1.8 if logy else 1.0)
            if not logy:
                pad = 0.08 * (gymax - gymin if gymax > gymin else 1.0)
                ybot, ytop = gymin - pad, gymax + pad
        if ymin_floor is not None:
            ybot = max(ybot, ymin_floor)
        for ax in used:
            try:
                ax.set_ylim(ybot, ytop)
            except Exception:
                pass
    if share_x and gxmin is not None and gxmax > gxmin:
        for ax in used:
            try:
                ax.set_xlim(gxmin, gxmax)
            except Exception:
                pass


def savefig(fig, outdir, name, fmt):
    # fmt may be a single format ('svg'/'png'/'pdf'), 'both' (svg+png),
    # 'all' (svg+png+pdf), or a comma-separated list like 'svg,png'.
    if fmt == "both":
        fmts = ["svg", "png"]
    elif fmt == "all":
        fmts = ["svg", "png", "pdf"]
    else:
        fmts = [f.strip() for f in fmt.split(",") if f.strip()]
    for f in fmts:
        path = os.path.join(outdir, f"{name}.{f}")
        fig.savefig(path, bbox_inches='tight', dpi=150)
        sys.stdout.write(f"  Saved: {path}\n")
        sys.stdout.flush()
    plt.close(fig)


def fit_one_window(corr, Cxx0, NEXP, NSUB, DT_EFF, KBT):
    """Fit multi-exp to C^xx; returns (res, t_fit, c_fit, ok, gamma_eff)."""
    t_fit, c_fit = subsample_logspace(corr, NSUB, DT_EFF)
    p0_auto = auto_p0(corr, DT_EFF, NEXP)
    p0_fallback = p0_auto.copy()
    p0_fallback[1::2] *= 10.0

    for p0_try in [p0_auto, p0_fallback]:
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                lower = np.full_like(p0_try, 1e-300, dtype=float)
                upper = np.full_like(p0_try, np.inf, dtype=float)
                # Relative-error weighting: without this, curve_fit minimises
                # ABSOLUTE residuals over ~10^4 log-spaced points, the vast
                # majority of which sit in the low-amplitude tail. The few
                # high-amplitude points near t=0 are then swamped and the fit
                # undershoots C^xx(0) (= the normalisation in gamma_eff). Using
                # sigma = |c_fit| makes every point contribute in proportion to
                # its own magnitude, so the t->0 amplitude is respected.
                sigma = np.abs(c_fit)
                sigma[sigma < 1e-30] = 1e-30
                res, _ = scipy.optimize.curve_fit(
                    cxx_model, t_fit, c_fit,
                    p0=p0_try, maxfev=300_000,
                    sigma=sigma, absolute_sigma=False,
                    bounds=(lower, upper))
            g = gamma_eff_from_fit(res[::2], res[1::2], Cxx0, KBT)
            if g > 0 and np.isfinite(g):
                return res, t_fit, c_fit, True, g
        except Exception:
            pass
    return None, t_fit, c_fit, False, np.nan


def compute_coverage(corr, res, DT_EFF, cov_low=80.0, cov_high=100.0):
    sign_changes = np.where(np.diff(np.sign(corr)))[0]
    corr_trunc = corr[:sign_changes[0] + 1] if len(sign_changes) else corr
    conv_int_full = integral_convergence(corr, DT_EFF)
    conv_int_trunc = integral_convergence(corr_trunc, DT_EFF)
    A_fit = res[::2]
    tau_fit = np.abs(res[1::2])
    total = 0.0
    for i in range(len(A_fit)):
        total += A_fit[i]**2 / (2.0 * tau_fit[i])
        for j in range(i+1, len(A_fit)):
            total += 2*A_fit[i]*A_fit[j] / (tau_fit[i]+tau_fit[j])
    coverage = (min(conv_int_trunc[-1] / total * 100.0, 100.0)
                if total > 0 else np.nan)
    return coverage, conv_int_full


# ─────────────────────────────────────────────────────────────────────────────
# Per-window worker
# ─────────────────────────────────────────────────────────────────────────────
def process_one_window(fname, TRUNC, TRUNC_MAX, TRUNC_STEP, END,
                       NEXP, NSUB, DT, KBT, ADAPTIVE,
                       COV_LOW, COV_HIGH, STRIDE, DT_EFF,
                       K_UMB, GSOL_FRAMES, GSOL_TRUNC_PS,
                       SG_WINDOW, SG_POLY, SKIP_GAMMA_SOL=False):
    """
    Process one umbrella window. Computes:
      - gamma_eff (multi-exp fit on C^xx, then the analytic squared-ACF integral)
      - gamma_pos (Hummer: K^2/kBT * int C^xx dt = K^2/kBT * Σ A_i)
      - gamma_sol (solvent-force Green-Kubo: 1/kBT * sum_i g_i from the fitted
                   solvent-force autocorrelation)
      - m_eff    (from equipartition, used inside gamma_sol)
    """
    raw = parse_xvg(fname, verbose=True)
    n_avail = len(raw)
    n_use = n_avail if END is None else min(END, n_avail)
    pos_full = raw[:n_use, 1]
    pos = pos_full[::STRIDE] if STRIDE > 1 else pos_full
    xmean = float(pos.mean())
    sim_length_ns = len(pos_full) * DT / 1000.0

    # ── gamma_eff via C^xx multi-exp fit ──────────────────────────────────
    # Fit C^xx using logarithmically spaced data from the first half
    # of the autocorrelation lag range, leaving out the very noisy second half.
    lucas_half_trunc = max(10, len(pos) // 2)
    requested_trunc = lucas_half_trunc if TRUNC is None else int(TRUNC)
    requested_trunc = max(10, min(requested_trunc, lucas_half_trunc))
    max_trunc_hard = (lucas_half_trunc if TRUNC_MAX is None
                      else max(10, min(int(TRUNC_MAX), lucas_half_trunc)))

    if ADAPTIVE:
        # Non-default diagnostic mode: scan trunc until C^xx reaches zero AND
        # coverage is OK. The default is a fixed half-trajectory fit window
        # branch below.
        start_trunc = min(requested_trunc, max_trunc_hard)
        best_res = best_t_fit = best_c_fit = best_corr = None
        best_gamma = best_covered = np.nan
        best_trunc_f = start_trunc
        best_zero = False
        best_cov_ok = False

        for trunc_try in range(start_trunc, max_trunc_hard + TRUNC_STEP, TRUNC_STEP):
            trunc_try = min(trunc_try, max_trunc_hard)
            corr = pos_autocorr(pos, trunc_try)
            Cxx0 = float(corr[0])
            res, t_fit, c_fit, fit_ok, g = fit_one_window(
                corr, Cxx0, NEXP, NSUB, DT_EFF, KBT)
            if fit_ok:
                covered, _ = compute_coverage(corr, res, DT_EFF, COV_LOW, COV_HIGH)
                cxx_zero = len(np.where(np.diff(np.sign(corr)))[0]) > 0
                cov_ok = COV_LOW <= covered <= COV_HIGH
                score_cur = 2 if (cxx_zero and cov_ok) else 1 if (cxx_zero or cov_ok) else 0
                score_best = (-1 if best_res is None else
                              2 if (best_zero and best_cov_ok) else
                              1 if (best_zero or best_cov_ok) else 0)
                better = (best_res is None or score_cur > score_best or
                          (score_cur == score_best and
                           abs(covered - (COV_LOW+COV_HIGH)/2) <
                           abs((best_covered if np.isfinite(best_covered) else 999)
                               - (COV_LOW+COV_HIGH)/2)))
                if better:
                    best_res, best_t_fit, best_c_fit = res, t_fit, c_fit
                    best_gamma, best_covered = g, covered
                    best_corr = corr.copy()
                    best_trunc_f = trunc_try
                    best_zero = cxx_zero
                    best_cov_ok = cov_ok
                tau_max_ps = float(np.max(np.abs(res[1::2])))
                if cxx_zero and cov_ok and trunc_try*DT_EFF >= 5.0*tau_max_ps:
                    break
            if trunc_try >= max_trunc_hard:
                break

        corr = best_corr if best_corr is not None else pos_autocorr(pos, requested_trunc)
        Cxx0 = float(corr[0])
        res_best = best_res
        t_fit = (best_t_fit if best_t_fit is not None
                 else subsample_logspace(corr, NSUB, DT_EFF)[0])
        c_fit = (best_c_fit if best_c_fit is not None
                 else subsample_logspace(corr, NSUB, DT_EFF)[1])
        fit_ok = best_res is not None
        gamma_eff = best_gamma
        covered = best_covered
        used_trunc_ns = best_trunc_f * DT_EFF / 1000.0
        status = "OK" if fit_ok else "FAILED"
    else:
        # Fixed-lag mode: single C^xx pass using the first half
        # of the trajectory lag range unless --trunc-ns explicitly overrides.
        trunc = requested_trunc
        if trunc < 10:
            trunc = min(len(pos), 10)
        corr = pos_autocorr(pos, trunc)
        Cxx0 = float(corr[0])
        res_best, t_fit, c_fit, fit_ok, gamma_eff = fit_one_window(
            corr, Cxx0, NEXP, NSUB, DT_EFF, KBT)
        used_trunc_ns = trunc * DT_EFF / 1000.0
        if fit_ok and res_best is not None:
            covered, _ = compute_coverage(corr, res_best, DT_EFF, COV_LOW, COV_HIGH)
        else:
            covered = np.nan
        zc = (len(np.where(np.diff(np.sign(corr)))[0]) > 0) if corr is not None else False
        status = "OK" if (fit_ok and zc) else "NO_ZERO" if fit_ok else "FAILED"

    t_conv = np.arange(len(corr)) * DT_EFF / 1000.0
    conv_int = (integral_convergence(corr, DT_EFF) if fit_ok
                else integral_convergence(corr, DT_EFF))

    # ── gamma_pos: position-autocorrelation friction from the same fit ──────────
    # Published SI eq S9 uses K = kBT / <(x-<x>)^2> (variance-based stiffness
    # of the effective harmonic well), NOT the bare umbrella constant K_UMB.
    dx_var_pos = float(np.mean((pos - xmean) ** 2))
    K_pos = (KBT / dx_var_pos) if (dx_var_pos > 0 and np.isfinite(dx_var_pos)) else K_UMB
    if fit_ok and res_best is not None:
        gamma_pos = gamma_pos_from_fit(res_best[::2], res_best[1::2],
                                       K_pos, KBT)
    else:
        gamma_pos = np.nan

    # ── gamma_sol: solvent-force Green-Kubo friction ────────────────────────────
    # The solvent-force ACF fit uses the same shared fitting conventions, with
    # as above", i.e. the SAME recipe as C^xx -> first HALF of the trajectory,
    # noisy second half discarded, positive g_i/tau_i, only nexp differs (3).
    # We pass the full un-strided trajectory in and let fit_fraction=0.5 cut
    # the FIT to the first half, exactly mirroring the C^xx path (len(pos)//2).
    if SKIP_GAMMA_SOL:
        n_sol = 0
        gamma_sol, m_eff, gsol_diag = np.nan, np.nan, None
    else:
        n_sol = len(pos_full) if GSOL_FRAMES is None or GSOL_FRAMES <= 0 else min(GSOL_FRAMES, len(pos_full))
        pos_sol = pos_full[:n_sol]
        gamma_sol, m_eff, gsol_diag = compute_gamma_sol(
            pos_sol, DT, K_UMB, KBT,
            sg_window=SG_WINDOW, sg_polyorder=SG_POLY,
            trunc_ps=GSOL_TRUNC_PS, nexp_fit=3, nsub_fit=NSUB,
            fit_fraction=0.5,
            plot_lag_ps=50_000.0)

    return {
        "fname": fname,
        "xmean": xmean,
        "gamma_eff": gamma_eff,
        "gamma_pos": gamma_pos,
        "gamma_sol": gamma_sol,
        "m_eff_amu": m_eff,
        "fit_ok": fit_ok,
        "status": status,
        "used_trunc_ns": used_trunc_ns,
        "covered": covered,
        "sim_length_ns": sim_length_ns,
        "n_sol_ns": n_sol * DT / 1000.0,
        "t_fit": t_fit,
        "c_fit": c_fit,
        "res_best": res_best,
        "Cxx0": Cxx0,
        "conv_int": conv_int,
        "t_conv": t_conv,
        "gsol_diag": gsol_diag,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Profile builder: window-level gammas → smooth gamma(x) on dense grid
# ─────────────────────────────────────────────────────────────────────────────
def build_profile(x_windows, g_windows, x_dense, label,
                  clamp=False, x_full_range=None):
    """
    Sigmoid (or interp) fit log10(gamma) vs x, evaluated on x_dense.
    Returns: gamma_dense, use_sigmoid_flag, sig_params (or None).
    """
    good = np.isfinite(g_windows) & (g_windows > 0)
    if good.sum() < 4:
        print(f"  [{label}] only {good.sum()} good windows — falling back to NaN profile")
        return np.full_like(x_dense, np.nan), False, None

    xg = np.asarray(x_windows)[good]
    yg = np.asarray(g_windows)[good]
    order = np.argsort(xg)
    xg, yg = xg[order], yg[order]

    log10_g = np.log10(yg)
    p0 = [float(np.ptp(log10_g)),
          float(np.median(xg)),
          0.1 * float(np.ptp(xg)),
          float(log10_g.min())]

    use_sigmoid = False
    sig_res = None
    try:
        sig_res, _ = scipy.optimize.curve_fit(
            log_gamma_sigmoid, xg, log10_g, p0=p0, maxfev=50_000)
        use_sigmoid = True
    except Exception as exc:
        print(f"  [{label}] sigmoid fit failed ({exc}) — using interpolation")

    if use_sigmoid:
        gamma_dense = 10**log_gamma_sigmoid(x_dense, *sig_res)
    else:
        gamma_dense = 10**np.interp(x_dense, xg, log10_g,
                                    left=log10_g[0], right=log10_g[-1])

    if clamp:
        gleft = float(yg[0])
        gright = float(yg[-1])
        gamma_dense[x_dense < xg[0]] = gleft
        gamma_dense[x_dense > xg[-1]] = gright

    return gamma_dense, use_sigmoid, sig_res


def log_running_mean(x_sorted, g_sorted, k=3):
    """Centered running mean of gamma in log10 space over k neighbours.

    x_sorted / g_sorted must be finite and already sorted by x. Returns
    (x, g_mean). k is forced odd (>=1); the window shrinks at the edges so the
    smoothed curve spans the same x-range as the data. This is the same kind of
    'k-point mean' shown next to the sigmoid fit in the manuscript friction
    panel, applied here once per estimator.
    """
    x = np.asarray(x_sorted, float)
    g = np.asarray(g_sorted, float)
    n = x.size
    if n == 0:
        return x, g
    k = max(1, int(k))
    if k % 2 == 0:
        k += 1
    half = k // 2
    logg = np.log10(g)
    out = np.empty(n)
    for i in range(n):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        out[i] = np.mean(logg[lo:hi])
    return x, 10 ** out


# ─────────────────────────────────────────────────────────────────────────────
# Robustness / convergence diagnostics
# ─────────────────────────────────────────────────────────────────────────────
def refit_subsampled(t_fit, c_fit, Cxx0, KBT, nexp):
    """
    Refit a (subsampled) C^xx series with a given number of exponentials.
    Returns (params, gamma_eff) or (None, nan) on failure.
    """
    dt_eff = t_fit[1] - t_fit[0] if len(t_fit) > 1 else 1.0
    tau_min = max(dt_eff * 3.0, t_fit[1] if len(t_fit) > 1 else 1.0)
    tau_max = max(tau_min * 10.0, t_fit[-1] * 0.3)
    taus = np.logspace(np.log10(tau_min), np.log10(tau_max), nexp)
    p0 = []
    for tau in taus:
        p0.extend([(Cxx0 / nexp) * tau, tau])
    p0 = np.array(p0)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            lower = np.full_like(p0, 1e-300, dtype=float)
            upper = np.full_like(p0, np.inf, dtype=float)
            sigma = np.abs(c_fit)
            sigma[sigma < 1e-30] = 1e-30
            res, _ = scipy.optimize.curve_fit(
                cxx_model, t_fit, c_fit, p0=p0, maxfev=300_000,
                sigma=sigma, absolute_sigma=False,
                bounds=(lower, upper))
        g = gamma_eff_from_fit(res[::2], res[1::2], Cxx0, KBT)
        if g > 0 and np.isfinite(g):
            return res, g
    except Exception:
        pass
    return None, np.nan



def cxx2_integral_analytic(params, tmax=None):
    """Analytic integral of [Cxx_fit(t)]^2.

    Cxx_fit(t) = sum_i (A_i/tau_i) exp(-t/tau_i).
    If tmax is None, returns the integral from 0 to infinity. Otherwise
    returns the integral from 0 to tmax.
    """
    if params is None:
        return np.nan
    A = np.asarray(params[::2], dtype=float)
    tau = np.abs(np.asarray(params[1::2], dtype=float)) + 1e-300
    total = 0.0
    for i in range(len(A)):
        for j in range(len(A)):
            lam = 1.0 / tau[i] + 1.0 / tau[j]
            pref = (A[i] / tau[i]) * (A[j] / tau[j])
            if tmax is None:
                total += pref / lam
            else:
                total += pref * (1.0 - np.exp(-lam * tmax)) / lam
    return float(total)


def cxx_fit_quality_metrics(t_fit, c_fit, params):
    """Return fit-quality metrics for one Cxx fit.

    The key metrics are integral-based because gamma_eff depends on
    integral Cxx(t)^2 dt, not on pointwise visual agreement. The fit interval
    is treated as the statistically reliable/noise-free region; the analytical
    tail is reported separately as a fraction of the total fitted integral.
    """
    out = {
        "n_points": int(len(t_fit)),
        "n_params": int(0 if params is None else len(params)),
        "mse": np.nan,
        "nrmse": np.nan,
        "rel_l2": np.nan,
        "aicc": np.nan,
        "bic": np.nan,
        "I_md_fit_window": np.nan,
        "I_fit_fit_window": np.nan,
        "I_fit_total": np.nan,
        "integral_ratio_RI": np.nan,
        "tail_fraction": np.nan,
    }
    if params is None or len(t_fit) < 4:
        return out
    y = np.asarray(c_fit, dtype=float)
    yhat = cxx_model(np.asarray(t_fit, dtype=float), *params)
    ok = np.isfinite(y) & np.isfinite(yhat)
    if ok.sum() < max(4, len(params) + 2):
        return out
    y = y[ok]
    yhat = yhat[ok]
    tt = np.asarray(t_fit, dtype=float)[ok]
    resid = y - yhat
    rss = float(np.sum(resid**2))
    denom = float(np.sum(y**2))
    n = int(ok.sum())
    k = int(len(params))
    out["mse"] = rss / max(n, 1)
    out["nrmse"] = float(np.sqrt(rss / max(n, 1)) / (np.max(y) - np.min(y) + 1e-300))
    out["rel_l2"] = float(np.sqrt(rss / (denom + 1e-300)))
    # AICc/BIC on the same sampled fit points; useful for overfitting checks,
    # not for assigning physical meaning to individual exponentials.
    rss_n = max(rss / max(n, 1), 1e-300)
    aic = n * np.log(rss_n) + 2 * k
    out["bic"] = float(n * np.log(rss_n) + k * np.log(max(n, 2)))
    out["aicc"] = float(aic + (2 * k * (k + 1)) / max(n - k - 1, 1))
    I_md = float(np.trapezoid(y**2, tt)) if len(tt) > 1 else np.nan
    t_cut = float(np.max(tt))
    I_fit_cut = cxx2_integral_analytic(params, tmax=t_cut)
    I_fit_total = cxx2_integral_analytic(params, tmax=None)
    out["I_md_fit_window"] = I_md
    out["I_fit_fit_window"] = I_fit_cut
    out["I_fit_total"] = I_fit_total
    out["integral_ratio_RI"] = float(I_fit_cut / I_md) if I_md > 0 else np.nan
    out["tail_fraction"] = (float(max(I_fit_total - I_fit_cut, 0.0) / I_fit_total)
                                if I_fit_total > 0 else np.nan)
    return out


def parse_nexp_values(spec):
    vals = []
    for tok in str(spec).split(','):
        tok = tok.strip()
        if not tok:
            continue
        vals.append(int(tok))
    vals = sorted(set(v for v in vals if v >= 1))
    if not vals:
        raise ValueError("--nexp-values must contain at least one positive integer")
    return tuple(vals)

def run_nexp_scan(cxx_store, win_x_orig, KBT, OUTDIR, FMT,
                  nexp_values=(2, 3, 4, 5, 6),
                  x_dense=None, U_dense=None, xs_idx=None, barrier_idx=None,
                  clamp=False, selected_nexp=4):
    """
    Refit every window's C^xx with each n_exp value and produce a compact,
    fit-quality and robustness package:

      S11_nexp_model_selection
        Average AICc/BIC and integrated-fit error versus n_exp. This addresses
        which number of exponentials is statistically justified without
        assigning physical meaning to the individual exponential components.

      S12_nexp_gamma_mfpt_sensitivity
        gamma_eff(x) profiles and final MFPT versus n_exp. This addresses the
        robustness question: does the residence time depend on an
        arbitrary choice of n_exp?

      S13_cxx_fit_quality_integral_metrics
        Per-window integral ratio R_I and fitted-tail fraction for the chosen
        default n_exp (closest available to the main run's n_exp). This shows
        that the fitted integral is controlled by the resolved decay regime,
        not by the noisy long-time tail.

    A CSV table with per-window metrics is also written.
    """
    print(f"\n  n_exp scan: refitting {len(cxx_store)} windows with "
          f"n_exp = {list(nexp_values)} ...")

    xw = np.asarray(win_x_orig, dtype=float)
    order_x = np.argsort(xw)
    results = {n: {"gamma_eff": [], "mse": [], "nrmse": [], "rel_l2": [],
                   "aicc": [], "bic": [], "RI": [], "tail_fraction": [],
                   "params": []}
               for n in nexp_values}

    rows = []
    for k, (t_fit, c_fit, _, Cxx0, ok, _, _) in enumerate(cxx_store):
        if not ok or Cxx0 <= 0:
            for n in nexp_values:
                for key in ("gamma_eff", "mse", "nrmse", "rel_l2", "aicc", "bic", "RI", "tail_fraction"):
                    results[n][key].append(np.nan)
                results[n]["params"].append(None)
            continue
        for n in nexp_values:
            res, g = refit_subsampled(t_fit, c_fit, Cxx0, KBT, n)
            met = cxx_fit_quality_metrics(t_fit, c_fit, res)
            results[n]["gamma_eff"].append(g)
            results[n]["mse"].append(met["mse"])
            results[n]["nrmse"].append(met["nrmse"])
            results[n]["rel_l2"].append(met["rel_l2"])
            results[n]["aicc"].append(met["aicc"])
            results[n]["bic"].append(met["bic"])
            results[n]["RI"].append(met["integral_ratio_RI"])
            results[n]["tail_fraction"].append(met["tail_fraction"])
            results[n]["params"].append(res)
            rows.append([k, float(xw[k]), n, g, met["mse"], met["nrmse"],
                         met["rel_l2"], met["aicc"], met["bic"],
                         met["integral_ratio_RI"], met["tail_fraction"],
                         met["I_md_fit_window"], met["I_fit_fit_window"],
                         met["I_fit_total"]])

    # Save the full numerical table for the SI and downstream analysis.
    csv_path = os.path.join(OUTDIR, "S11_S13_nexp_fit_quality_metrics.csv")
    header = ("window,x_nm,nexp,gamma_eff_u_per_ps,mse,nrmse,rel_l2,aicc,bic,"
              "integral_ratio_RI,tail_fraction,I_md_fit_window,I_fit_fit_window,I_fit_total")
    try:
        np.savetxt(csv_path, np.asarray(rows, dtype=float), delimiter=",",
                   header=header, comments="", fmt="%.8e")
        print(f"  Saved: {csv_path}")
    except Exception as exc:
        print(f"  [WARN] could not write {csv_path}: {exc}")

    # Summary metrics per n_exp.
    summary = []
    tau_by_n = {}
    for n in nexp_values:
        RI = np.asarray(results[n]["RI"], dtype=float)
        tail = np.asarray(results[n]["tail_fraction"], dtype=float)
        rel = np.asarray(results[n]["rel_l2"], dtype=float)
        aicc = np.asarray(results[n]["aicc"], dtype=float)
        bic = np.asarray(results[n]["bic"], dtype=float)
        ge = np.asarray(results[n]["gamma_eff"], dtype=float)
        tau_s = np.nan
        if x_dense is not None and U_dense is not None and xs_idx is not None and barrier_idx is not None:
            g_dense, _, _ = build_profile(xw[order_x], ge[order_x], x_dense,
                                          f"gamma_eff_nexp{n}", clamp=clamp)
            if np.any(np.isfinite(g_dense)):
                prof_s, _ = compute_mfpt_profile(U_dense, g_dense, x_dense, KBT)
                prof_s = prof_s - prof_s[xs_idx]
                tau_s = float(prof_s[barrier_idx])
        tau_by_n[n] = tau_s
        summary.append([n,
                        float(np.nanmean(aicc)), float(np.nanmean(bic)),
                        float(np.nanmedian(rel)),
                        float(np.nanmedian(np.abs(RI - 1.0))),
                        float(np.nanmedian(tail)),
                        tau_s])

    summary = np.asarray(summary, dtype=float)
    sum_path = os.path.join(OUTDIR, "S11_nexp_summary.csv")
    try:
        np.savetxt(sum_path, summary, delimiter=",",
                   header=("nexp,mean_aicc,mean_bic,median_rel_l2,"
                           "median_abs_RI_minus_1,median_tail_fraction,tau_eff_s"),
                   comments="", fmt="%.8e")
        print(f"  Saved: {sum_path}")
    except Exception as exc:
        print(f"  [WARN] could not write {sum_path}: {exc}")

    # Model-selection diagnostic:
    # AICc/BIC minima are reported, but the dashed guide marks the selected
    # production value. This avoids visually implying that the AICc minimum
    # must be used when the MFPT has already converged at a simpler model.
    finite_aicc = summary[:, 1]
    best_idx = int(np.nanargmin(finite_aicc)) if np.any(np.isfinite(finite_aicc)) else 0
    best_n = int(summary[best_idx, 0])

    ns = summary[:, 0].astype(int)
    selected_n = int(selected_nexp)
    if selected_n not in ns:
        print(f"  [WARN] selected_nexp = {selected_n} is not in nexp_values = {list(ns)}; "
              f"using closest available value for dashed guide.")
        selected_n = int(ns[np.argmin(np.abs(ns - selected_n))])

    print(f"  n_exp scan: lowest mean AICc at n_exp = {best_n}. "
          f"Selected production/default n_exp = {selected_n}, based on parsimony "
          "and MFPT stability.")

    # ── S11: model selection / fit-quality metrics ──────────────────────
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), constrained_layout=True)

    ax = axes[0]
    aicc = summary[:, 1]
    bic = summary[:, 2]
    # Shift criteria to their minima to avoid huge negative offsets on plot.
    ax.plot(ns, aicc - np.nanmin(aicc), 'o-', lw=1.3, label=r'AICc - min')
    ax.plot(ns, bic - np.nanmin(bic), 's-', lw=1.3, label=r'BIC - min')
    ax.axvline(selected_n, color='0.4', ls='--', lw=0.9)
    ax.set_xlabel(r'$n_{\rm exp}$')
    ax.set_ylabel('relative information criterion')
    ax.set_title('Model-selection penalty')
    ax.set_xticks(ns)
    ax.legend()
    ax.tick_params(which='both', direction='in')

    ax = axes[1]
    ax.plot(ns, summary[:, 3], 'o-', lw=1.3, label='median relative L2')
    ax.plot(ns, summary[:, 4], 's-', lw=1.3, label=r'median $|R_I-1|$')
    ax.axvline(selected_n, color='0.4', ls='--', lw=0.9)
    ax.set_xlabel(r'$n_{\rm exp}$')
    ax.set_ylabel('fit / integral error')
    ax.set_title('Fit quality')
    ax.set_xticks(ns)
    ax.legend()
    ax.tick_params(which='both', direction='in')

    ax = axes[2]
    ax.plot(ns, summary[:, 5], 'o-', lw=1.3)
    ax.axvline(selected_n, color='0.4', ls='--', lw=0.9)
    ax.set_xlabel(r'$n_{\rm exp}$')
    ax.set_ylabel('median fitted-tail fraction')
    ax.set_title('Contribution beyond fit window')
    ax.set_xticks(ns)
    ax.tick_params(which='both', direction='in')

    fig.suptitle(r'Choice of $n_{\rm exp}$ for multi-exponential $C^{xx}(t)$ fits', y=1.03)
    savefig(fig, OUTDIR, "S11_nexp_model_selection", FMT)

    # ── S12: gamma profile and MFPT sensitivity ─────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.2), constrained_layout=True)
    ax = axes[0]
    cmap = plt.get_cmap('viridis')
    for i, n in enumerate(nexp_values):
        ge = np.asarray(results[n]["gamma_eff"], dtype=float)
        col = cmap(i / max(1, len(nexp_values)-1))
        ax.semilogy(xw[order_x], ge[order_x], 'o-', lw=1.0, ms=4,
                    color=col, label=rf'$n_{{\rm exp}}={n}$')
    ax.set_xlabel(r'$x$ [nm]')
    ax.set_ylabel(r'$\gamma_{\rm eff}$ [u/ps]')
    ax.set_title(r'$\gamma_{\rm eff}(x)$ sensitivity')
    ax.legend(ncol=2, fontsize=8)
    ax.tick_params(which='both', direction='in')

    ax = axes[1]
    taus = np.asarray([tau_by_n[n] for n in nexp_values], dtype=float)
    if np.any(np.isfinite(taus) & (taus > 0)):
        ax.semilogy(ns, taus, 'o-', lw=1.5)
        for n, tau in zip(ns, taus):
            if np.isfinite(tau) and tau > 0:
                ax.text(n, tau*1.12, format_tau(tau), ha='center', va='bottom', fontsize=8)
    else:
        ax.plot(ns, np.zeros_like(ns), 'o-')
        ax.text(0.5, 0.5, 'MFPT not available\n(pass x_dense/U_dense)',
                transform=ax.transAxes, ha='center', va='center')
    ax.axvline(selected_n, color='0.4', ls='--', lw=0.9)
    ax.set_xlabel(r'$n_{\rm exp}$')
    ax.set_ylabel(r'$\tau_{\rm eff}^{\rm MFPT}$ [s]')
    ax.set_title('Residence-time sensitivity')
    ax.set_xticks(ns)
    ax.tick_params(which='both', direction='in')

    fig.suptitle(r'Robustness of friction and MFPT to $n_{\rm exp}$', y=1.03)
    savefig(fig, OUTDIR, "S12_nexp_gamma_mfpt_sensitivity", FMT)

    # ── S13: per-window integral metrics for selected/default n_exp ─────
    n_default = best_n
    RI = np.asarray(results[n_default]["RI"], dtype=float)
    tail = np.asarray(results[n_default]["tail_fraction"], dtype=float)
    rel = np.asarray(results[n_default]["rel_l2"], dtype=float)
    ge = np.asarray(results[n_default]["gamma_eff"], dtype=float)

    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9), constrained_layout=True)
    ax = axes[0]
    ax.plot(xw[order_x], RI[order_x], 'o-', lw=1.0)
    ax.axhline(1.0, color='0.4', ls='--', lw=0.9)
    ax.set_xlabel(r'$x$ [nm]')
    ax.set_ylabel(r'$R_I = I_{\rm fit}/I_{\rm MD}$')
    ax.set_title('Integral agreement on fit window')
    ax.tick_params(which='both', direction='in')

    ax = axes[1]
    ax.plot(xw[order_x], tail[order_x], 'o-', lw=1.0)
    ax.set_xlabel(r'$x$ [nm]')
    ax.set_ylabel('fitted-tail fraction')
    ax.set_title('Extrapolated contribution')
    ax.tick_params(which='both', direction='in')

    ax = axes[2]
    sc = ax.scatter(rel, np.abs(RI - 1.0), c=np.log10(ge), s=45)
    ax.set_xlabel('relative L2 residual')
    ax.set_ylabel(r'$|R_I-1|$')
    ax.set_title(r'Pointwise vs integral error')
    cb = fig.colorbar(sc, ax=ax)
    cb.set_label(r'$\log_{10}\gamma_{\rm eff}$')
    ax.tick_params(which='both', direction='in')

    fig.suptitle(rf'Integral-based fit diagnostics for $n_{{\rm exp}}={n_default}$', y=1.03)
    savefig(fig, OUTDIR, "S13_cxx_fit_quality_integral_metrics", FMT)

    # Bundle the sensitivity data so the combined S17 figure can be assembled
    # later in main() alongside the friction and P(x) panels.
    s17_data = {
        "xw": xw,
        "order_x": order_x,
        "nexp_values": list(nexp_values),
        "ns": ns,
        "tau_by_n": tau_by_n,
        "selected_n": selected_n,
        "gamma_eff_by_n": {n: np.asarray(results[n]["gamma_eff"], dtype=float)
                           for n in nexp_values},
    }
    return results, summary, best_n, s17_data


def make_s17_combined(OUTDIR, FMT, *,
                      x_win_sorted, gvals_sorted, method_styles,
                      x_dense_orig, profiles, log_mean_fn,
                      xs_val, xf_val, lbl_x, lbl_gamma,
                      px_centers, px_vals, px_color, lbl_px,
                      s17_data=None):
    """
    Combined supplementary figure S17, laid out at A4 width.

    A four-panel summary of the friction / MFPT analysis along the c-NBS
    collective variable:

        (a) friction profiles from the three estimators (gamma_eff, gamma_pos,
            gamma_sol): faint per-window points, a 3-point running mean, and the
            sigmoid fit, with the start/barrier positions x_s and x_f marked;
        (b) gamma_eff(x) sensitivity to the number of exponentials n_exp;
        (c) residence-time (MFPT) sensitivity to n_exp;
        (d) pooled umbrella-sampling position density P(x).

    Panels (b) and (c) require the n_exp scan (run with --nexp-scan); if that
    data is absent they are drawn with a short placeholder note instead.
    """
    LBLF, TCKF, TITF, LEGF, PANF = 13, 11, 13, 10, 16

    fig = plt.figure(figsize=(8.27, 10.4))           # A4 portrait width
    gs = fig.add_gridspec(3, 2, height_ratios=[1.18, 1.0, 0.82],
                          hspace=0.45, wspace=0.30,
                          left=0.105, right=0.97, top=0.93, bottom=0.055)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])
    ax_d = fig.add_subplot(gs[2, :])

    def _plabel(ax, s):
        ax.text(-0.045, 1.06, s, transform=ax.transAxes, fontsize=PANF,
                fontweight='bold', va='bottom', ha='right')

    # ── Panel a: friction profiles, three estimators ────────────────────
    for label in ("gamma_eff", "gamma_pos", "gamma_sol"):
        st = method_styles[label]
        g = np.asarray(gvals_sorted[label], dtype=float)
        fin = np.isfinite(g)
        xf, gf = np.asarray(x_win_sorted)[fin], g[fin]
        ax_a.semilogy(xf, gf, st["marker"], color=st["color"], ms=5,
                      mfc=st["color"], mec=st["color"], mew=0.6,
                      alpha=0.40, ls='none', label=st["label"], zorder=2)
        xm, gm = log_mean_fn(xf, gf, k=3)
        if xm.size:
            ax_a.semilogy(xm, gm, '-', color=st["color"], lw=2.0,
                          alpha=0.95, zorder=4)
        gd = profiles[label]["g_dense"]
        if np.any(np.isfinite(gd)):
            ax_a.semilogy(x_dense_orig, gd, '--', color=st["color"],
                          lw=1.3, alpha=0.85, zorder=3)
    ax_a.plot([], [], '-',  color='0.35', lw=2.0, label='3-pt running mean')
    ax_a.plot([], [], '--', color='0.35', lw=1.3, label='sigmoid fit')
    ax_a.axvline(xs_val, color='gray',  ls=':', lw=1.2,
                 label=f'$x_s$ = {xs_val:.3f} nm')
    ax_a.axvline(xf_val, color='black', ls=':', lw=1.2,
                 label=f'$x_f$ = {xf_val:.3f} nm')
    ax_a.set_xlabel(lbl_x, fontsize=LBLF)
    ax_a.set_ylabel(lbl_gamma, fontsize=LBLF)
    ax_a.set_title('Friction profiles — three estimators',
                   fontsize=TITF, pad=8)
    ax_a.legend(fontsize=LEGF, loc='upper right', ncol=2, framealpha=0.9)
    ax_a.tick_params(which='both', direction='in', labelsize=TCKF, length=5)
    ax_a.tick_params(which='minor', length=3)
    ax_a.minorticks_on()
    _plabel(ax_a, 'a')

    # ── Panel b: gamma_eff(x) sensitivity to n_exp ──────────────────────
    ax_b.set_xlabel(lbl_x, fontsize=LBLF)
    ax_b.set_ylabel(lbl_gamma, fontsize=LBLF)
    ax_b.set_title(r'$\gamma_{\rm eff}(x)$ sensitivity to $n_{\rm exp}$',
                   fontsize=TITF, pad=8)
    if s17_data is not None:
        cmap = plt.get_cmap('viridis')
        xw, ox = s17_data["xw"], s17_data["order_x"]
        nv = s17_data["nexp_values"]
        for i, n in enumerate(nv):
            ge = s17_data["gamma_eff_by_n"][n]
            ax_b.semilogy(xw[ox], ge[ox], 'o-', lw=1.1, ms=4,
                          color=cmap(i / max(1, len(nv) - 1)),
                          label=rf'$n_{{\rm exp}}={n}$')
        ax_b.legend(ncol=2, fontsize=9)
    else:
        ax_b.text(0.5, 0.5, 'run with --nexp-scan', transform=ax_b.transAxes,
                  ha='center', va='center', fontsize=11, color='0.4')
    ax_b.tick_params(which='both', direction='in', labelsize=TCKF, length=5)
    ax_b.tick_params(which='minor', length=3)
    ax_b.minorticks_on()
    _plabel(ax_b, 'b')

    # ── Panel c: residence-time sensitivity to n_exp ────────────────────
    ax_c.set_xlabel(r'$n_{\rm exp}$', fontsize=LBLF)
    ax_c.set_ylabel(r'$\tau_{\rm eff}^{\rm MFPT}$  (s)', fontsize=LBLF)
    ax_c.set_title(r'Residence-time sensitivity to $n_{\rm exp}$',
                   fontsize=TITF, pad=8)
    if s17_data is not None:
        ns = np.asarray(s17_data["ns"], dtype=float)
        nv = s17_data["nexp_values"]
        taus = np.asarray([s17_data["tau_by_n"][n] for n in nv], dtype=float)
        good = np.isfinite(taus) & (taus > 0)
        if np.any(good):
            ax_c.semilogy(ns[good], taus[good], 'o-', lw=1.8, ms=6,
                          color='steelblue')
        ax_c.axvline(s17_data["selected_n"], color='0.4', ls='--', lw=1.0)
        ax_c.set_xticks(ns)
    else:
        ax_c.text(0.5, 0.5, 'run with --nexp-scan', transform=ax_c.transAxes,
                  ha='center', va='center', fontsize=11, color='0.4')
    ax_c.tick_params(which='both', direction='in', labelsize=TCKF, length=5)
    _plabel(ax_c, 'c')

    # ── Panel d: pooled umbrella-sampling position density ───────────────
    ax_d.semilogy(px_centers, np.maximum(px_vals, 1e-6), '-',
                  color=px_color, lw=1.6)
    ax_d.set_xlabel(lbl_x, fontsize=LBLF)
    ax_d.set_ylabel(lbl_px, fontsize=LBLF)
    ax_d.set_title('Umbrella-sampling coverage — pooled position density',
                   fontsize=TITF, pad=8)
    ax_d.set_ylim(1e-5, ax_d.get_ylim()[1])
    ax_d.tick_params(which='both', direction='in', labelsize=TCKF, length=5)
    ax_d.tick_params(which='minor', length=3)
    ax_d.minorticks_on()
    _plabel(ax_d, 'd')

    fig.suptitle('Friction, MFPT robustness, and sampling coverage '
                 'along the c-NBS coordinate', fontsize=14, y=0.985)
    savefig(fig, OUTDIR, "S17_friction_mfpt_robustness", FMT)


def run_convergence_scan(pullx_files, fractions, end, dt, stride,
                         trunc_frames, win_x_orig, OUTDIR, FMT,
                         traj_len_ns=None):
    """
    Recompute C^xx(t) for each window using increasingly long pieces of the
    trajectory. Produces a grid of small panels (one per window), with each
    fraction shown as a coloured line.

    Lines are coloured and labelled by the
    ABSOLUTE simulation length used (t_sim in us), and the lag runs out to the
    full half-trajectory so the decay is shown over the entire trajectory, not
    just the first few ns.
    """
    print(f"\n  convergence scan: recomputing C^xx for {len(pullx_files)} "
          f"windows at fractions = {fractions} ...")
    dt_eff = dt * max(1, stride)
    n_win = len(pullx_files)
    cmap = plt.get_cmap(PUB_TSIM_CMAP)

    ncols = 4
    nrows = int(np.ceil(n_win / ncols))
    fig, axs = plt.subplots(nrows, ncols,
                            figsize=(2.8 * ncols, 2.0 * nrows),
                            constrained_layout=True)
    axs = np.atleast_1d(axs).flatten()

    # Show the lag out to the full trajectory length so the
    # whole decay (and its noisy tail) is visible. We therefore cap the lag at
    # half the trajectory (the usual Wiener-Khinchin reliable range) rather
    # than a few ns. On very long trajectories this makes each FFT large; if
    # memory is a concern, restrict via --conv-fractions or --end. An explicit
    # --trunc-ns still overrides. Set CONV_LAG_CAP_NS to a finite number to
    # re-impose a hard ceiling.
    CONV_LAG_CAP_NS = None  # None -> cap at n_use//2 (full half-trajectory)
    cap_frames = (int(CONV_LAG_CAP_NS * 1000.0 / dt_eff)
                  if CONV_LAG_CAP_NS is not None else None)

    for k, fname in enumerate(pullx_files):
        ax = axs[k]
        try:
            raw = parse_xvg(fname)
        except Exception:
            ax.set_visible(False)
            continue
        n_avail = len(raw)
        n_full = n_avail if end is None else min(end, n_avail)
        pos = raw[:n_full, 1]
        if stride > 1:
            pos = pos[::stride]
        del raw   # free the (time, x) array immediately

        panel_peak_cxx = 0.0
        for fi, frac in enumerate(fractions):
            n_use = max(int(frac * len(pos)), 100)
            n_use = min(n_use, len(pos))
            sub = pos[:n_use]
            if trunc_frames is not None:
                trunc_requested = int(trunc_frames)
            else:
                trunc_requested = n_use // 2
            trunc_use = min(trunc_requested, n_use // 2)
            if cap_frames is not None:
                trunc_use = min(trunc_use, cap_frames)
            if trunc_use < 10:
                continue
            corr = pos_autocorr(sub, trunc_use)
            t_arr = np.arange(trunc_use) * dt_eff   # ps
            col = cmap(fi / max(1, len(fractions) - 1))
            corr_plot = np.where(corr > 0, corr, np.nan)
            finite = corr_plot[np.isfinite(corr_plot)]
            if finite.size:
                panel_peak_cxx = max(panel_peak_cxx, float(finite.max()))
            ax.loglog(t_arr, corr_plot, '-', color=col, lw=0.9, alpha=0.85)
            del corr, corr_plot
        del pos   # free before next window

        ax.set_title(f"$x_0$ = {win_x_orig[k]:.3g} nm",
                     fontsize=9, pad=2)
        # Floor relative to this panel's peak (~6 visible decades).
        floor_cxx = (panel_peak_cxx / CONV_CXX_DECADES_FLOOR
                     if panel_peak_cxx > 0 else CONV_CXX_YMIN)
        ax.set_ylim(bottom=max(floor_cxx, CONV_CXX_YMIN))
        ax.tick_params(labelsize=9, which='both', direction='in')
        ax.minorticks_on()

    for ax in axs[n_win:]:
        ax.set_visible(False)

    for k in range(n_win):
        ax = axs[k]
        col_idx = k % ncols
        row_idx = k // ncols
        if row_idx == nrows - 1 or k >= n_win - ncols:
            ax.set_xlabel("$t$ [ps]", fontsize=10)
        if col_idx == 0:
            ax.set_ylabel("$C^{xx}(t)$ [nm$^2$]", fontsize=10)

    from matplotlib.lines import Line2D
    if traj_len_ns is not None and np.isfinite(traj_len_ns):
        labels = [f'{frac * traj_len_ns / 1000.0:.1f}' for frac in fractions]
        leg_title = r'$t_{\mathrm{sim}}$ [$\mu$s]'
    else:
        labels = [f'{frac:.2g}' for frac in fractions]
        leg_title = 'trajectory fraction'
    handles = [Line2D([0], [0],
                      color=cmap(fi / max(1, len(fractions) - 1)),
                      lw=1.5, label=labels[fi])
               for fi, frac in enumerate(fractions)]
    fig.legend(handles=handles, loc='upper center',
               ncol=min(len(fractions), 10), fontsize=8, frameon=False,
               title=leg_title, title_fontsize=9,
               bbox_to_anchor=(0.5, 1.04))

    unify_grid_axes(axs, n_win, logy=True,
                    ydecades=np.log10(CONV_CXX_DECADES_FLOOR))
    savefig(fig, OUTDIR, "S4_cxx_convergence_scan", FMT)


def dump_latex_tables(pullx_files, win_x_orig, win_g_eff, win_g_pos,
                      win_g_sol, win_m_eff, K_UMB, OUTDIR):
    """
    Two LaTeX tables, written to OUTDIR/tables_si.tex:
      Table A: per-window friction values
      Table B: position-binned (group-averaged log10) profile
              
    """
    n = len(pullx_files)
    order = np.argsort(win_x_orig)
    xs = np.asarray(win_x_orig)[order]
    ge = np.asarray(win_g_eff)[order]
    gp = np.asarray(win_g_pos)[order]
    gs = np.asarray(win_g_sol)[order]
    me = np.asarray(win_m_eff)[order]

    def sci(v):
        """Render v as LaTeX sci-notation: 1.23e+09 -> $1.23\\cdot 10^{9}$."""
        if not np.isfinite(v):
            return "n/a"
        s = f"{v:.3e}"
        mant, exp = s.split("e")
        exp_int = int(exp)
        if exp_int == 0:
            return f"${mant}$"
        return f"${mant}\\cdot 10^{{{exp_int}}}$"

    # ── Table S1: van der Waals radii used in the geometric estimate ───────────
    lines_s1 = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Van der Waals radii of elements used for the "
        r"cross-sectional area estimate.}",
        r"\label{tab:vdw_radii}",
        r"\begin{tabular}{cc}",
        r"\hline",
        r"Element & Van der Waals radius [nm] \\",
        r"\hline",
        r"S & 0.20 \\",
        r"C & 0.18 \\",
        r"N & 0.17 \\",
        r"O & 0.165 \\",
        r"H & 0.15 \\",
        r"\hline",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]

    lines_a = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Per-window friction values from each of the three "
        r"extraction methods. $K$ is the umbrella force constant.}",
        r"\label{tab:friction_per_window}",
        r"\begin{tabular}{cccccc}",
        r"\hline",
        r"$x_0$ [nm] & $K$ [kJ/(mol\,nm$^2$)] & $m_\mathrm{eff}$ [amu] & "
        r"$\gamma_\mathrm{eff}$ [u/ps] & "
        r"$\gamma_\mathrm{sol}$ [u/ps] & "
        r"$\gamma_\mathrm{pos}$ [u/ps] \\",
        r"\hline",
    ]
    for i in range(n):
        lines_a.append(
            f"{xs[i]:.3f} & {K_UMB:.0f} & "
            f"{('%.2f' % me[i]) if np.isfinite(me[i]) else 'n/a'} & "
            f"{sci(ge[i])} & {sci(gs[i])} & {sci(gp[i])} \\\\"
        )
    lines_a += [r"\hline", r"\end{tabular}", r"\end{table}", ""]

    nbins = min(6, n)
    bin_edges = np.quantile(xs, np.linspace(0, 1, nbins + 1))
    bin_edges[0] -= 1e-9
    bin_edges[-1] += 1e-9
    bin_idx = np.digitize(xs, bin_edges) - 1
    bin_idx = np.clip(bin_idx, 0, nbins - 1)

    def log_avg(v):
        v = np.asarray(v)
        v = v[np.isfinite(v) & (v > 0)]
        if v.size == 0:
            return np.nan
        return 10.0 ** float(np.mean(np.log10(v)))

    lines_b = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Position-binned, logarithmically averaged friction "
        r"$\gamma_\mathrm{eff}(\overline{x})$ across umbrella windows. "
        r"$\overline{x}$ is the arithmetic mean of window centres in each bin.}",
        r"\label{tab:friction_smoothed}",
        r"\begin{tabular}{ccc}",
        r"\hline",
        r"range of $x_0$ [nm] & $\overline{x}$ [nm] & "
        r"$\gamma_\mathrm{eff}(\overline{x})$ [u/ps] \\",
        r"\hline",
    ]
    for b in range(nbins):
        sel = bin_idx == b
        if sel.sum() == 0:
            continue
        lo = float(xs[sel].min())
        hi = float(xs[sel].max())
        xbar = float(xs[sel].mean())
        g_la = log_avg(ge[sel])
        lines_b.append(
            f"{lo:.3f} -- {hi:.3f} & {xbar:.3f} & {sci(g_la)} \\\\"
        )
    lines_b += [r"\hline", r"\end{tabular}", r"\end{table}", ""]

    out_path = os.path.join(OUTDIR, "tables_si.tex")
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines_s1 + lines_a + lines_b))
    print(f"  LaTeX tables: {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────
def main():
    args = parse_args()
    apply_publication_style()
    if args.kbt is None:
        raise ValueError("--kbt is required. Supply k_B T explicitly, or use a YAML config with physics.temperature_K.")
    KBT       = args.kbt
    DT        = args.dt
    STRIDE    = max(1, args.stride)
    DT_EFF    = DT * STRIDE
    TRUNC     = (None if args.trunc_ns is None
                 else int(args.trunc_ns * 1000.0 / DT_EFF))
    TRUNC_MAX = (None if args.trunc_max_ns is None
                 else int(args.trunc_max_ns * 1000.0 / DT_EFF))
    TRUNC_STEP= max(1, int(args.trunc_step_ns * 1000.0 / DT_EFF))
    END       = None if args.end_ns is None else int(args.end_ns * 1000.0 / DT)
    NEXP      = args.nexp
    NSUB      = args.nsub
    OUTDIR    = args.out
    FMT       = args.fmt
    ADAPTIVE  = args.adaptive
    COV_LOW   = args.cov_low
    COV_HIGH  = args.cov_high
    NJOBS     = args.njobs if HAS_JOBLIB else 1

    K_UMB         = args.k_umbrella
    GSOL_FRAMES   = args.gsol_frames
    GSOL_TRUNC_PS = args.gsol_trunc_ps
    SG_WINDOW     = args.sg_window
    SG_POLY       = args.sg_poly
    if SG_WINDOW % 2 == 0:
        SG_WINDOW += 1   # SG requires odd window length

    if not HAS_SAVGOL:
        print("  [WARN] scipy.signal.savgol_filter not available — "
              "gamma_sol will be NaN. Upgrade scipy >= 0.14.")
    if args.njobs != 1 and not HAS_JOBLIB:
        print("  [WARN] joblib not installed — running single-threaded.")

    os.makedirs(OUTDIR, exist_ok=True)

    print("=" * 70)
    print("  3-METHOD MFPT — gamma_eff | gamma_pos | gamma_sol")
    print("  >>>>>>>>>>>>>>>>>>> SCRIPT VERSION: MemEngine-MD 0.1.1  <<<<<<<<<<<<<<<<<<")
    print("=" * 70)
    print(f"  KBT          = {KBT:.4f} kJ/mol")
    print(f"  DT (raw)     = {DT} ps")
    print(f"  STRIDE       = {STRIDE}  (DT_EFF = {DT_EFF:.3f} ps for C^xx)")
    print(f"  K_umbrella   = {K_UMB:g} kJ/(mol nm^2)")
    if args.skip_gamma_sol:
        print("  gamma_sol    : skipped (coarse/high-frequency information unavailable)")
    elif GSOL_FRAMES is None or GSOL_FRAMES <= 0:
        print("  gamma_sol    : full un-strided trajectory; "
              f"lag = {'full' if GSOL_TRUNC_PS is None else str(GSOL_TRUNC_PS) + ' ps'}; "
              "gamma_sol = sum_i g_i / kBT from n_exp=3 fit")
    else:
        print(f"  gamma_sol    : first {GSOL_FRAMES:,} raw frames "
              f"(~{GSOL_FRAMES*DT/1000:.1f} ns), "
              f"lag = {'full' if GSOL_TRUNC_PS is None else str(GSOL_TRUNC_PS) + ' ps'}; "
              "gamma_sol = sum_i g_i / kBT from n_exp=3 fit")
    print(f"  SG filter    : window={SG_WINDOW}, polyorder={SG_POLY}")
    print(f"  NEXP         = {NEXP}")
    print(f"  Mode         = {'ADAPTIVE' if ADAPTIVE else 'fixed-lag'}")
    if END is None:
        print(f"  END          = full files")
    else:
        print(f"  END          = {END:,} frames ({args.end_ns} ns)")
    print(f"  Output dir   = {OUTDIR}/")

    # ── Step 1: load PMF, set xs/xf, possibly flip ────────────────────────
    pmf_has_error = args.pmf_bootstrap is not None
    pmf_source = args.pmf_bootstrap if pmf_has_error else args.pmf
    if args.pmf_error_scale < 0 or not np.isfinite(args.pmf_error_scale):
        raise ValueError("--pmf-error-scale must be finite and >= 0")
    source_kind = "bootstrap PMF (x, mean, stddev)" if pmf_has_error else "PMF"
    print(f"\nStep 1 - Loading {source_kind} from '{pmf_source}'")
    pmf_x, pmf_U, pmf_err = parse_pmf_xvg(
        pmf_source, require_error=pmf_has_error)
    pmf_x = pmf_x.copy()
    pmf_U = pmf_U.copy()
    pmf_err = pmf_err.copy() if pmf_err is not None else None
    pmf_U -= pmf_U.min()

    min_idx_pmf = np.argmin(pmf_U)
    max_idx_pmf = np.argmax(pmf_U)
    pmf_x_orig = pmf_x.copy()
    pmf_U_orig = pmf_U.copy()
    pmf_err_orig = pmf_err.copy() if pmf_err is not None else None
    min_idx_orig = np.argmin(pmf_U_orig)
    max_idx_orig = np.argmax(pmf_U_orig)
    xs_val_orig = pmf_x_orig[min_idx_orig]
    xf_val_orig = pmf_x_orig[max_idx_orig]

    flipped = (max_idx_pmf < min_idx_pmf)
    if args.xf_user is not None or args.xs_user is not None:
        xs_auto_orig = pmf_x_orig[min_idx_orig]
        xs_for_dir = args.xs_user if args.xs_user is not None else xs_auto_orig
        xf_for_dir = args.xf_user if args.xf_user is not None else pmf_x_orig[max_idx_orig]
        flipped = (xf_for_dir < xs_for_dir)
        print(f"  USER OVERRIDE: xs = {xs_for_dir:.3f} nm  xf = {xf_for_dir:.3f} nm")

    if flipped:
        print("  -> Barrier on LEFT — flipping x for MFPT integration.")
        xL, xR = pmf_x[0], pmf_x[-1]
        pmf_x = (xL + xR) - pmf_x[::-1]
        pmf_U = pmf_U[::-1]
        if pmf_err is not None:
            pmf_err = pmf_err[::-1]
        min_idx_pmf = np.argmin(pmf_U)
        max_idx_pmf = np.argmax(pmf_U)

    xs_val = pmf_x[min_idx_pmf]
    xf_val = pmf_x[max_idx_pmf]
    print(f"  Minimum   xs = {xs_val_orig:.3f} nm (original)")
    print(f"  Barrier   xf = {xf_val_orig:.3f} nm (original)")
    print(f"  DU = {pmf_U.max():.1f} kJ/mol = {pmf_U.max()/KBT:.1f} kBT")
    if pmf_err is not None:
        print(f"  PMF error   = pointwise +/- {args.pmf_error_scale:g} sigma "
              f"(max {args.pmf_error_scale*np.max(pmf_err):.2f} kJ/mol)")

    # ── Step 2: per-window gammas (3 methods) ────────────────────────────
    print(f"\nStep 2 - Per-window friction (gamma_eff, gamma_pos, gamma_sol)")
    pullx_files = sorted(glob.glob(args.pullx))
    if not pullx_files:
        raise FileNotFoundError(f"No files matching '{args.pullx}'")
    print(f"  Found {len(pullx_files)} pullx files.\n")

    common_args = (TRUNC, TRUNC_MAX, TRUNC_STEP, END, NEXP, NSUB, DT, KBT,
                   ADAPTIVE, COV_LOW, COV_HIGH, STRIDE, DT_EFF,
                   K_UMB, GSOL_FRAMES, GSOL_TRUNC_PS, SG_WINDOW, SG_POLY,
                   args.skip_gamma_sol)

    if NJOBS != 1 and HAS_JOBLIB:
        print(f"  Running with joblib (n_jobs={NJOBS})...\n")
        results_par = Parallel(n_jobs=NJOBS, verbose=5)(
            delayed(process_one_window)(fname, *common_args)
            for fname in pullx_files)
    else:
        results_par = [process_one_window(fname, *common_args)
                       for fname in pullx_files]

    win_x       = np.array([r["xmean"] for r in results_par])
    win_g_eff   = np.array([r["gamma_eff"] for r in results_par])
    win_g_pos   = np.array([r["gamma_pos"] for r in results_par])
    win_g_sol   = np.array([r["gamma_sol"] for r in results_par])
    win_m_eff   = np.array([r["m_eff_amu"] for r in results_par])
    win_ok      = np.array([r["fit_ok"] for r in results_par])
    win_trunc   = np.array([r["used_trunc_ns"] for r in results_par])
    win_cov     = np.array([r["covered"] for r in results_par])
    # The only consumer of t_conv/conv_int is the combined-figure panel e,
    # which plots at most the first ~40 ns. Storing the full-length arrays
    # (≈ half the trajectory per window) keeps hundreds of MB alive for the
    # whole run and is the main driver of the OOM kill at the final figure.
    # Cap to the plotted range here so the originals can be freed below.
    def _cap_tconv(tc, max_ns=40.0, max_pts=4000):
        if tc is None or len(tc) == 0:
            return np.zeros(0)
        tc = np.asarray(tc)
        sel = tc <= max_ns
        tcc = tc[sel] if sel.any() else tc[:1]
        if len(tcc) > max_pts:
            idx = np.linspace(0, len(tcc) - 1, max_pts).astype(int)
            tcc = tcc[idx]
        return np.ascontiguousarray(tcc)

    cxx_store   = [(r["t_fit"], r["c_fit"], r["res_best"], r["Cxx0"],
                    r["fit_ok"], None, _cap_tconv(r["t_conv"]))
                   for r in results_par]
    gsol_diag_lst = [r["gsol_diag"] for r in results_par]
    sim_lengths_ns = [r.get("sim_length_ns", np.nan) for r in results_par]

    # ── Per-window summary table ────────────────────────────────────────
    print(f"\n  {'Win':>3} {'x (nm)':>8}  {'g_eff':>11} {'g_pos':>11} "
          f"{'g_sol':>11} {'m_eff':>7} {'cov':>6} {'status':>8}")
    print(f"  {'-'*78}")
    for k, r in enumerate(results_par):
        g_eff_s = f"{win_g_eff[k]:.2e}" if np.isfinite(win_g_eff[k]) else "n/a"
        g_pos_s = f"{win_g_pos[k]:.2e}" if np.isfinite(win_g_pos[k]) else "n/a"
        g_sol_s = f"{win_g_sol[k]:.2e}" if np.isfinite(win_g_sol[k]) else "n/a"
        m_s     = f"{win_m_eff[k]:.2f}" if np.isfinite(win_m_eff[k]) else "n/a"
        cov_s   = f"{win_cov[k]:.0f}%"  if np.isfinite(win_cov[k]) else "n/a"
        print(f"  {k:>3d} {win_x[k]:>8.3f}  {g_eff_s:>11} {g_pos_s:>11} "
              f"{g_sol_s:>11} {m_s:>7} {cov_s:>6} {r['status']:>8}")

    # Flag implausible m_eff (Cα–Cα reduced mass ≈ 6 amu)
    m_finite = win_m_eff[np.isfinite(win_m_eff)]
    if len(m_finite):
        m_med = float(np.median(m_finite))
        m_std = float(np.std(m_finite))
        print(f"\n  m_eff stats: median = {m_med:.2f} amu, "
              f"std = {m_std:.2f} amu, range = "
              f"[{np.min(m_finite):.2f}, {np.max(m_finite):.2f}]")
        if abs(m_med - 6.0) > 3.0:
            print("  [NOTE] m_eff is far from the Cα–Cα reduced mass (~6 amu).")
            print("         Check --dt, the trajectory frequency, and the SG window.")

    # ── x in plotting (original) vs integration (possibly flipped) coords ─
    if flipped:
        xL_pmf, xR_pmf = pmf_x[0], pmf_x[-1]
        win_x_plot = (xL_pmf + xR_pmf) - win_x   # flipped for integration
        win_x_orig = win_x.copy()                # original for display
    else:
        win_x_plot = win_x.copy()
        win_x_orig = win_x.copy()

    # ── Step 3: sigmoid fits — three profiles on dense x-grid ───────────
    print("\nStep 3 - Sigmoid fits (one per friction method)")
    x_dense = np.linspace(pmf_x[0], pmf_x[-1], 5000)
    U_dense = np.interp(x_dense, pmf_x, pmf_U)
    U_dense -= U_dense.min()
    pmf_err_dense = (np.interp(x_dense, pmf_x, pmf_err)
                     if pmf_err is not None else None)

    sort_idx = np.argsort(win_x_plot)
    x_sorted = win_x_plot[sort_idx]

    profiles = {}
    for label, gvals in [("gamma_eff", win_g_eff),
                         ("gamma_pos", win_g_pos),
                         ("gamma_sol", win_g_sol)]:
        gsort = gvals[sort_idx]
        g_dense, use_sig, sig_p = build_profile(
            x_sorted, gsort, x_dense, label,
            clamp=args.clamp)
        profiles[label] = {
            "x_windows": x_sorted,
            "g_windows": gsort,
            "g_dense": g_dense,
            "use_sigmoid": use_sig,
            "sig_params": sig_p,
        }
        if use_sig:
            print(f"  [{label}] sigmoid: sigma={sig_p[0]:.2f} x0={sig_p[1]:.3f} nm "
                  f"w={sig_p[2]:.4f} c={sig_p[3]:.2f}")

    # ── Step 4: MFPT — once per profile ──────────────────────────────────
    print("\nStep 4 - Fokker-Planck MFPT per friction method")
    xs_idx = int(np.argmin(U_dense))
    barrier_idx = int(np.argmax(U_dense))

    if args.xs_user is not None or args.xf_user is not None:
        xL_o, xR_o = pmf_x_orig[0], pmf_x_orig[-1]
        _o2w = lambda x: (xL_o + xR_o - x) if flipped else x
        if args.xs_user is not None:
            xs_idx = int(np.argmin(np.abs(x_dense - _o2w(args.xs_user))))
            xs_val_orig = args.xs_user
        if args.xf_user is not None:
            barrier_idx = int(np.argmin(np.abs(x_dense - _o2w(args.xf_user))))
            xf_val_orig = args.xf_user

    xs_dense = x_dense[xs_idx]
    xf_dense = x_dense[barrier_idx]
    delta_U  = float(U_dense[barrier_idx])
    delta_x  = float(xf_dense - xs_dense)

    mfpt_summary = {}
    for label in ("gamma_eff", "gamma_pos", "gamma_sol"):
        g_dense = profiles[label]["g_dense"]
        if not np.any(np.isfinite(g_dense)):
            mfpt_summary[label] = {"tau_s": np.nan, "tau_yr": np.nan}
            print(f"  [{label}] all-NaN profile — skipping MFPT")
            continue
        tau_s, tau_yr = compute_mfpt_profile(U_dense, g_dense, x_dense, KBT)
        tau_s  = tau_s  - tau_s[xs_idx]
        tau_yr = tau_yr - tau_yr[xs_idx]
        tau_at_barrier_s = float(tau_s[barrier_idx])
        mfpt_summary[label] = {
            "tau_s": tau_at_barrier_s,
            "tau_yr": float(tau_yr[barrier_idx]),
            "tau_s_profile": tau_s,
            "tau_yr_profile": tau_yr,
            "gamma_at_min": float(g_dense[xs_idx]),
            "gamma_at_barrier": float(g_dense[barrier_idx]),
        }
        if pmf_err_dense is not None:
            env = compute_mfpt_pmf_error_envelope(
                U_dense, pmf_err_dense, g_dense, x_dense, KBT, xs_idx,
                error_scale=args.pmf_error_scale)
            env["tau_s_low_profile"] = np.minimum(
                env["tau_s_low_profile"], tau_s)
            env["tau_s_high_profile"] = np.maximum(
                env["tau_s_high_profile"], tau_s)
            env["tau_yr_low_profile"] = np.minimum(
                env["tau_yr_low_profile"], tau_yr)
            env["tau_yr_high_profile"] = np.maximum(
                env["tau_yr_high_profile"], tau_yr)
            mfpt_summary[label].update(env)
            mfpt_summary[label].update({
                "tau_s_low": float(env["tau_s_low_profile"][barrier_idx]),
                "tau_s_high": float(env["tau_s_high_profile"][barrier_idx]),
                "tau_yr_low": float(env["tau_yr_low_profile"][barrier_idx]),
                "tau_yr_high": float(env["tau_yr_high_profile"][barrier_idx]),
            })

    print(f"\n  DU = {delta_U:.1f} kJ/mol = {delta_U/KBT:.1f} kBT, "
          f"Dx = {delta_x:.3f} nm")
    print(f"\n  {'Method':<20} {'gamma(xs)':>12} {'gamma(xf)':>12} "
          f"{'tau (s)':>12} {'tau (formatted)':>18}")
    print(f"  {'-'*78}")
    for label in ("gamma_eff", "gamma_pos", "gamma_sol"):
        m = mfpt_summary[label]
        if not np.isfinite(m["tau_s"]):
            print(f"  {label:<20} {'n/a':>12} {'n/a':>12} {'n/a':>12} {'n/a':>18}")
            continue
        tau_text = (format_tau_uncertainty(m["tau_s"], m["tau_s_low"],
                                               m["tau_s_high"])
                    if "tau_s_low" in m else format_tau(m["tau_s"]))
        print(f"  {label:<20} {m['gamma_at_min']:>12.3e} "
              f"{m['gamma_at_barrier']:>12.3e} {m['tau_s']:>12.3e} "
              f"{tau_text:>18}")

    t_eff = mfpt_summary["gamma_eff"]["tau_s"]
    if np.isfinite(t_eff) and t_eff > 0:
        print(f"\n  Ratios relative to gamma_eff:")
        for label in ("gamma_pos", "gamma_sol"):
            t = mfpt_summary[label]["tau_s"]
            if np.isfinite(t) and t > 0:
                print(f"    tau({label}) / tau(gamma_eff) = {t/t_eff:.2f}")

    # ── Save JSON results ────────────────────────────────────────────────
    out_json = {
        "settings": {
            "KBT_kJ_mol": KBT,
            "DT_ps": DT,
            "stride": STRIDE,
            "K_umbrella_kJ_per_mol_nm2": K_UMB,
            "gsol_frames": GSOL_FRAMES,
            "gsol_trunc_ps": GSOL_TRUNC_PS,
            "sg_window": SG_WINDOW,
            "sg_polyorder": SG_POLY,
            "nexp": NEXP,
            "trunc_ns": args.trunc_ns,
            "end_ns": args.end_ns,
            "adaptive": ADAPTIVE,
            "pmf_source": pmf_source,
            "pmf_bootstrap_error_enabled": pmf_has_error,
            "pmf_error_scale_sigma": args.pmf_error_scale,
        },
        "pmf": {
            "xs_nm": float(xs_dense),
            "xf_nm": float(xf_dense),
            "delta_U_kJ": delta_U,
            "delta_U_kBT": delta_U / KBT,
            "flipped": bool(flipped),
            "has_pointwise_error": bool(pmf_err is not None),
            "max_error_kJ_mol": (float(np.max(pmf_err) * args.pmf_error_scale)
                                 if pmf_err is not None else None),
            "error_interpretation": (
                "pointwise mean +/- scaled stddev propagated as a deterministic "
                "MFPT sensitivity envelope; covariance is unavailable"
                if pmf_err is not None else None),
        },
        "per_window": [
            {
                "file": pullx_files[k],
                "x_nm": float(win_x_plot[k]),
                "x_orig_nm": float(win_x_orig[k]),
                "gamma_eff": (float(win_g_eff[k])
                              if np.isfinite(win_g_eff[k]) else None),
                "gamma_pos": (float(win_g_pos[k])
                              if np.isfinite(win_g_pos[k]) else None),
                "gamma_sol": (float(win_g_sol[k])
                              if np.isfinite(win_g_sol[k]) else None),
                "m_eff_amu": (float(win_m_eff[k])
                              if np.isfinite(win_m_eff[k]) else None),
                "fit_ok": bool(win_ok[k]),
                "trunc_ns": float(win_trunc[k]),
                "coverage_%": (float(win_cov[k])
                               if np.isfinite(win_cov[k]) else None),
            }
            for k in range(len(pullx_files))
        ],
        "mfpt": {
            label: {
                "tau_s": m["tau_s"],
                "tau_ms": m["tau_s"] * 1e3 if np.isfinite(m["tau_s"]) else None,
                "tau_us": m["tau_s"] * 1e6 if np.isfinite(m["tau_s"]) else None,
                "tau_yr": m["tau_yr"],
                "tau_s_low": m.get("tau_s_low"),
                "tau_s_high": m.get("tau_s_high"),
                "tau_s_err_minus": (m["tau_s"] - m["tau_s_low"]
                                    if "tau_s_low" in m else None),
                "tau_s_err_plus": (m["tau_s_high"] - m["tau_s"]
                                   if "tau_s_high" in m else None),
                "tau_yr_low": m.get("tau_yr_low"),
                "tau_yr_high": m.get("tau_yr_high"),
                "gamma_at_xs": m.get("gamma_at_min"),
                "gamma_at_barrier": m.get("gamma_at_barrier"),
            }
            for label, m in mfpt_summary.items()
        },
    }
    json_path = os.path.join(OUTDIR, "memengine_results.json")
    with open(json_path, "w") as fh:
        json.dump(out_json, fh, indent=2, default=lambda v: None)
    print(f"\n  Results JSON: {json_path}")

    # Friction profile table
    gtxt_path = os.path.join(OUTDIR, "friction_three_methods.txt")
    np.savetxt(gtxt_path,
               np.column_stack([win_x_orig, win_g_eff, win_g_pos, win_g_sol,
                                win_m_eff]),
               header=("x_orig[nm]   gamma_eff   gamma_pos   gamma_sol   m_eff[amu]\n"
                       "All gammas in u/ps (= kJ ps / (mol nm^2), numerically identical)"),
               fmt="%.5f  %.6e  %.6e  %.6e  %.3f")
    print(f"  Friction table: {gtxt_path}")

    # ── CSV exports for later friction comparison ────────────────────────
    # Two machine-readable CSVs (comma-separated, pandas/Excel-friendly):
    #   (a) the per-window estimates from all three methods, and
    #   (b) the continuous sigmoid-fit profiles on the dense x-grid.
    # x is the original reaction coordinate [nm], i.e. the same axis used in
    # the S7 figure; all gammas are in u/ps (= kJ ps / (mol nm^2)).
    import csv as _csv

    _wo = np.argsort(win_x_orig)
    win_csv = os.path.join(OUTDIR, "friction_three_methods_windows.csv")
    with open(win_csv, "w", newline="") as _fh:
        _w = _csv.writer(_fh)
        _w.writerow(["x_nm", "gamma_eff_ups", "gamma_pos_ups",
                     "gamma_sol_ups", "m_eff_amu"])
        for i in _wo:
            _row = [f"{win_x_orig[i]:.5f}"]
            for v in (win_g_eff[i], win_g_pos[i], win_g_sol[i], win_m_eff[i]):
                _row.append(f"{v:.6e}" if np.isfinite(v) else "")
            _w.writerow(_row)
    print(f"  Friction CSV (per window):     {win_csv}")

    # continuous sigmoid fits (same fits drawn in S7 / used for the MFPTs)
    _xdo = ((pmf_x_orig[0] + pmf_x_orig[-1]) - x_dense) if flipped else x_dense
    _po = np.argsort(_xdo)
    prof_csv = os.path.join(OUTDIR, "friction_three_methods_profiles.csv")
    with open(prof_csv, "w", newline="") as _fh:
        _w = _csv.writer(_fh)
        _w.writerow(["x_nm", "gamma_eff_fit_ups", "gamma_pos_fit_ups",
                     "gamma_sol_fit_ups"])
        _ge, _gp, _gs = (profiles["gamma_eff"]["g_dense"],
                         profiles["gamma_pos"]["g_dense"],
                         profiles["gamma_sol"]["g_dense"])
        for i in _po:
            _row = [f"{_xdo[i]:.5f}"]
            for arr in (_ge, _gp, _gs):
                _row.append(f"{arr[i]:.6e}" if np.isfinite(arr[i]) else "")
            _w.writerow(_row)
    print(f"  Friction CSV (fitted profile): {prof_csv}")

    if pmf_err_orig is not None:
        pmf_csv = os.path.join(OUTDIR, "pmf_with_bootstrap_error.csv")
        _scale = args.pmf_error_scale
        np.savetxt(
            pmf_csv,
            np.column_stack([
                pmf_x_orig, pmf_U_orig, pmf_err_orig,
                pmf_U_orig - _scale * pmf_err_orig,
                pmf_U_orig + _scale * pmf_err_orig,
            ]),
            delimiter=",",
            header=("x_nm,pmf_mean_kJ_mol,pmf_stddev_kJ_mol,"
                    "pmf_lower_kJ_mol,pmf_upper_kJ_mol"),
            comments="", fmt="%.8e")
        print(f"  PMF uncertainty CSV:           {pmf_csv}")

        mfpt_err_csv = os.path.join(OUTDIR, "mfpt_with_pmf_error_profiles.csv")
        _cols = [_xdo]
        _hdr = ["x_nm"]
        for _label in ("gamma_eff", "gamma_pos", "gamma_sol"):
            _m = mfpt_summary[_label]
            _cols.extend([
                _m.get("tau_s_profile", np.full_like(x_dense, np.nan)),
                _m.get("tau_s_low_profile", np.full_like(x_dense, np.nan)),
                _m.get("tau_s_high_profile", np.full_like(x_dense, np.nan)),
            ])
            _hdr.extend([f"{_label}_tau_mean_s", f"{_label}_tau_low_s",
                         f"{_label}_tau_high_s"])
        _arr = np.column_stack(_cols)[_po]
        np.savetxt(mfpt_err_csv, _arr, delimiter=",",
                   header=",".join(_hdr), comments="", fmt="%.8e")
        print(f"  MFPT uncertainty CSV:          {mfpt_err_csv}")

    # ── Optional robustness/convergence diagnostics ──────────────────────
    s17_nexp_data = None
    if args.nexp_scan:
        nexp_values = parse_nexp_values(args.nexp_values)
        _, _, _, s17_nexp_data = run_nexp_scan(
                      cxx_store, win_x_orig, KBT, OUTDIR, FMT,
                      nexp_values=nexp_values,
                      x_dense=x_dense, U_dense=U_dense,
                      xs_idx=xs_idx, barrier_idx=barrier_idx,
                      clamp=args.clamp)
    if args.conv_scan:
        # Shortest trajectory governs 'auto' so the sweep is valid for all windows.
        _sim_lens = [s for s in sim_lengths_ns if np.isfinite(s) and s > 0]
        traj_len_ns = min(_sim_lens) if _sim_lens else np.nan
        fractions = resolve_conv_fractions(args.conv_fractions, traj_len_ns)
        if str(args.conv_fractions).strip().lower() == "auto":
            print(f"  --conv-fractions auto -> {len(fractions)} fractions "
                  f"(shortest traj = {traj_len_ns:.0f} ns): {fractions}")
        run_convergence_scan(pullx_files, fractions, END, DT,
                             STRIDE * max(1, args.conv_stride),
                             TRUNC, win_x_orig, OUTDIR, FMT,
                             traj_len_ns=traj_len_ns)
    if args.latex_tables:
        dump_latex_tables(pullx_files, win_x_orig, win_g_eff, win_g_pos,
                          win_g_sol, win_m_eff, K_UMB, OUTDIR)

    if args.no_plots:
        print(f"\nDone. Numerical outputs in: {OUTDIR}/")
        return

    # ── Step 5: figures ──────────────────────────────────────────────────
    print(f"\nStep 5 - Plots (format: .{FMT})")

    # Everything still needed from the per-window dicts has been copied into
    # win_* arrays, cxx_store (with capped t_conv), gsol_diag_lst and
    # sim_lengths_ns. results_par still pins the full-length autocorrelation
    # arrays for every window, so release it before the figure stage where
    # memory peaks (this is what was triggering the OOM kill on the final
    # combined figure).
    del results_par
    gc.collect()

    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'Liberation Sans', 'Helvetica',
                            'DejaVu Sans'],
        'font.size': 11,
        'axes.linewidth': 1.2,
        'axes.labelsize': 13,
        'axes.titlesize': 13,
        'xtick.labelsize': 11,
        'ytick.labelsize': 11,
        'legend.fontsize': 10,
        'xtick.major.width': 1.0, 'ytick.major.width': 1.0,
        'xtick.minor.width': 0.7, 'ytick.minor.width': 0.7,
        'xtick.direction': 'in', 'ytick.direction': 'in',
        'legend.framealpha': 0.85, 'legend.edgecolor': '0.7',
        'figure.dpi': 150,
    })

    if flipped:
        x_dense_orig = (pmf_x_orig[0] + pmf_x_orig[-1]) - x_dense
        win_x_for_plot = (pmf_x_orig[0] + pmf_x_orig[-1]) - win_x_plot
    else:
        x_dense_orig = x_dense
        win_x_for_plot = win_x_plot
    order_plot = np.argsort(win_x_for_plot)
    x_plot_sorted = win_x_for_plot[order_plot]

    if pmf_err_orig is not None:
        fig_p, ax_p = plt.subplots(figsize=(8.2, 5.4), constrained_layout=True)
        _scale = args.pmf_error_scale
        _lo = (pmf_U_orig - _scale * pmf_err_orig) / KBT
        _hi = (pmf_U_orig + _scale * pmf_err_orig) / KBT
        ax_p.fill_between(pmf_x_orig, _lo, _hi, alpha=0.22,
                          label=rf"PMF $\pm$ {_scale:g}$\sigma$")
        ax_p.plot(pmf_x_orig, pmf_U_orig / KBT, 'k-', lw=1.8,
                  label="Mean PMF")
        ax_p.axvline(xs_val_orig, color='gray', ls=':', lw=1.0,
                     label=f'$x_s$ = {xs_val_orig:.3f} nm')
        ax_p.axvline(xf_val_orig, color='black', ls=':', lw=1.0,
                     label=f'$x_f$ = {xf_val_orig:.3f} nm')
        ax_p.set_xlabel(LBL_X_NM, fontsize=13)
        ax_p.set_ylabel(r'$U(x)/k_\mathrm{B}T$', fontsize=13)
        ax_p.set_title('Bootstrap PMF uncertainty', fontsize=14)
        ax_p.legend(fontsize=10, loc='best')
        ax_p.tick_params(which='both', direction='in', labelsize=11)
        ax_p.minorticks_on()
        savefig(fig_p, OUTDIR, "pmf_with_bootstrap_error", FMT)

    # ── Figure 1: three friction profiles overlaid ───────────────────────
    fig_g, axes_g = plt.subplots(1, 1, figsize=(8, 5.5),
                                 constrained_layout=True)
    method_styles = {
        "gamma_eff": {"color": PUB_GEFF_COLOR, "marker": "o",
                      "label": r"$\gamma_\mathrm{eff}(x)$"},
        "gamma_pos": {"color": PUB_GPOS_COLOR, "marker": "p",
                      "label": r"$\gamma_\mathrm{pos}(x)$"},
        "gamma_sol": {"color": PUB_GSOL_COLOR, "marker": "v",
                      "label": r"$\gamma_\mathrm{sol}(x)$"},
    }
    # Each estimator: faint windows (scatter) + a 3-point running mean (solid,
    # the "average") + its sigmoid fit (dashed). Everything for one estimator
    # shares a colour, and the two line styles are explained once via grey
    # proxy handles, so the panel stays readable instead of crowded.
    for label, gvals in (("gamma_eff", win_g_eff),
                         ("gamma_pos", win_g_pos),
                         ("gamma_sol", win_g_sol)):
        st = method_styles[label]
        g_plot = gvals[order_plot]
        finite = np.isfinite(g_plot)
        xf_pts = x_plot_sorted[finite]
        gf_pts = g_plot[finite]
        # faint window scatter (recedes behind the summary lines)
        axes_g.semilogy(xf_pts, gf_pts,
                        st["marker"], color=st["color"], ms=5,
                        mfc=st["color"], mec=st["color"], mew=0.6,
                        alpha=0.40, ls='none', label=st["label"], zorder=2)
        # 3-point running mean in log space — the per-estimator "average"
        xm, gm = log_running_mean(xf_pts, gf_pts, k=3)
        if xm.size:
            axes_g.semilogy(xm, gm, '-', color=st["color"], lw=1.7,
                            alpha=0.95, zorder=4)
        # sigmoid fit (the same fit used as input to the MFPT profiles)
        g_dense = profiles[label]["g_dense"]
        if np.any(np.isfinite(g_dense)):
            axes_g.semilogy(x_dense_orig, g_dense, '--', color=st["color"],
                            lw=1.2, alpha=0.85, zorder=3)
    # one-off style proxies so the legend stays compact
    axes_g.plot([], [], '-',  color='0.35', lw=1.7, label='3-pt running mean')
    axes_g.plot([], [], '--', color='0.35', lw=1.2, label='sigmoid fit')
    axes_g.axvline(xs_val_orig, color='gray',  ls=':', lw=1.0,
                   label=f'$x_s$ = {xs_val_orig:.3f} nm')
    axes_g.axvline(xf_val_orig, color='black', ls=':', lw=1.0,
                   label=f'$x_f$ = {xf_val_orig:.3f} nm')
    axes_g.set_xlabel(LBL_X_NM, fontsize=12)
    axes_g.set_ylabel(LBL_GAMMA_UPS, fontsize=12)
    axes_g.legend(fontsize=8, loc='best', ncol=2)
    axes_g.tick_params(which='both', direction='in', labelsize=10)
    axes_g.minorticks_on()
    savefig(fig_g, OUTDIR, "S7_friction_three_methods", FMT)

    # ── Figure 2: three MFPT curves overlaid (S8) ────────────────────────
    fig_m, ax_m = plt.subplots(figsize=(8.6, 6.0), constrained_layout=True)
    mask = x_dense >= xs_dense
    x_mfpt_orig = ((pmf_x_orig[0] + pmf_x_orig[-1]) - x_dense[mask]
                   if flipped else x_dense[mask])
    for label in ("gamma_eff", "gamma_pos", "gamma_sol"):
        st = method_styles[label]
        m  = mfpt_summary[label]
        if "tau_s_profile" not in m:
            continue
        tau_ms = np.abs(m["tau_s_profile"][mask]) * 1e3
        valid = tau_ms > 0
        if "tau_s_low_profile" in m:
            tau_lo_ms = np.abs(m["tau_s_low_profile"][mask]) * 1e3
            tau_hi_ms = np.abs(m["tau_s_high_profile"][mask]) * 1e3
            band_ok = valid & np.isfinite(tau_lo_ms) & np.isfinite(tau_hi_ms)
            band_ok &= tau_hi_ms > 0
            positive = tau_lo_ms[band_ok & (tau_lo_ms > 0)]
            floor = positive.min() * 0.5 if positive.size else 1e-300
            ax_m.fill_between(
                x_mfpt_orig[band_ok],
                np.maximum(tau_lo_ms[band_ok], floor),
                np.maximum(tau_hi_ms[band_ok], floor),
                color=st["color"], alpha=0.14, linewidth=0, zorder=1)
            tau_label = format_tau_uncertainty(
                m["tau_s"], m["tau_s_low"], m["tau_s_high"])
        else:
            tau_label = format_tau(m["tau_s"])
        ax_m.semilogy(x_mfpt_orig[valid], tau_ms[valid], '-',
                      color=st["color"], lw=2.6, solid_capstyle='round',
                      label=f"{st['label']}:  $\\tau$ = {tau_label}")
    # Reference time scales: light dashed guides, labelled at the right edge
    # (kept out of the legend so the estimator legend stays clean).
    ax_m.set_xlim(x_mfpt_orig.min(), x_mfpt_orig.max())
    x_txt = ax_m.get_xlim()[1]
    for t_ref, lbl in [(1e-3, '1 µs'), (1e0, '1 ms'), (1e3, '1 s')]:
        ax_m.axhline(t_ref, color='0.6', ls=(0, (4, 4)), lw=0.9, zorder=1)
        ax_m.text(x_txt, t_ref, f' {lbl}', va='center', ha='right',
                  fontsize=10, color='0.35',
                  bbox=dict(boxstyle='round,pad=0.12', fc='white',
                            ec='none', alpha=0.85))
    ax_m.set_xlabel(r'$x_f$  (nm)', fontsize=14)
    ax_m.set_ylabel(r'$\tau^{\rm MFP}$  (ms)', fontsize=14)
    ax_m.set_title('MFPT — three friction estimators', fontsize=15, pad=10)
    leg = ax_m.legend(fontsize=12, loc='lower left', frameon=True,
                      title='Estimator: residence time', title_fontsize=11,
                      handlelength=2.2, borderaxespad=0.6)
    leg.get_frame().set_alpha(0.9)
    ax_m.grid(True, which='major', axis='y', color='0.9', lw=0.8, zorder=0)
    ax_m.tick_params(which='both', direction='in', labelsize=12, length=5)
    ax_m.tick_params(which='minor', length=3)
    ax_m.minorticks_on()
    savefig(fig_m, OUTDIR, "S8_mfpt_three_methods", FMT)

    if not args.skip_gamma_sol:
        # ── Figure 3: m_eff per window ───────────────────────────────────────
        fig_me, ax_me = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
        finite_m = np.isfinite(win_m_eff)
        ax_me.plot(win_x_orig[finite_m], win_m_eff[finite_m],
                   'o-', color='#444', ms=5)
        ax_me.axhline(6.0, color='crimson', ls='--', lw=1.0,
                      label='C$_\\alpha$–C$_\\alpha$ reduced mass = 6 amu')
        ax_me.set_xlabel(r'$x$ (nm)', fontsize=12)
        ax_me.set_ylabel(r'$m_{\rm eff}$ (amu)', fontsize=12)
        ax_me.set_title(r'Effective mass per window (equipartition: $m=k_BT/\langle v^2\rangle$)',
                        fontsize=12)
        ax_me.legend(fontsize=10)
        ax_me.tick_params(which='both', direction='in', labelsize=10)
        ax_me.minorticks_on()
        savefig(fig_me, OUTDIR, "m_eff_per_window", FMT)

        # ── Figure 4: gamma_sol running integral per window
        n_win = len(pullx_files)
        ncols_l = 4
        nrows_l = int(np.ceil(n_win / ncols_l))
        fig_s, axs_s = plt.subplots(nrows_l, ncols_l,
                                    figsize=(2.8*ncols_l, 2.0*nrows_l),
                                    constrained_layout=True)
        axs_s = np.atleast_1d(axs_s).flatten()
        cmap = plt.get_cmap('viridis')
        for k, d in enumerate(gsol_diag_lst):
            ax = axs_s[k]
            if d is None:
                ax.set_title(f"$x_0$ = {win_x_orig[k]:.3g} nm (FAILED)",
                             fontsize=10, color='crimson')
                ax.tick_params(labelsize=9)
                continue
            t_lag = d["t_lag_ps"]
            run_int = d["run_int"]
            ax.plot(t_lag, run_int, '-', color=cmap(0.3),
                    lw=1.0, label=r'$\int C_{FF}$')
            if np.isfinite(d.get("plateau_lo_ps", np.nan)) and np.isfinite(d.get("plateau_hi_ps", np.nan)):
                ax.axvspan(d["plateau_lo_ps"], d["plateau_hi_ps"],
                           color='gold', alpha=0.15)
            if np.isfinite(d.get("fit_integral", np.nan)):
                ax.axhline(d["fit_integral"], color='crimson', lw=0.8, ls='--')
            ax.set_xscale('log')
            ax.set_title(f"$x_0$ = {win_x_orig[k]:.3g} nm\n"
                         f"$\\gamma_{{\\rm sol}}$ = {win_g_sol[k]:.2e}",
                         fontsize=9, pad=2)
            ax.tick_params(labelsize=9, which='both', direction='in')
            ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
            ax.minorticks_on()
        for k in range(n_win):
            ax = axs_s[k]
            col_idx = k % ncols_l
            row_idx = k // ncols_l
            if row_idx == nrows_l - 1 or k >= n_win - ncols_l:
                ax.set_xlabel("$t$ [ps]", fontsize=10)
            if col_idx == 0:
                ax.set_ylabel(r"$\int_0^t \langle\delta F(0)\delta F(s)\rangle\,ds$",
                              fontsize=9)
        for ax in axs_s[n_win:]:
            ax.set_visible(False)
        savefig(fig_s, OUTDIR, "gamma_sol_running_integral", FMT)

    # ── Figure 5: bar chart of the three MFPTs ───────────────────────────
    fig_b, ax_b = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    labels = ["gamma_eff", "gamma_pos", "gamma_sol"]
    taus   = [mfpt_summary[l]["tau_s"] for l in labels]
    colors = [method_styles[l]["color"] for l in labels]
    pretty = [r"$\gamma_{\rm eff}$ (Netz)",
              r"$\gamma_{\rm pos}$",
              r"$\gamma_{\rm sol}$"]
    finite_bar = [(p, abs(t), c) for p, t, c in zip(pretty, taus, colors)
                  if np.isfinite(t) and t > 0]
    if finite_bar:
        ps, ts, cs = zip(*finite_bar)
        bars = ax_b.bar(ps, ts, color=cs, edgecolor='k', lw=0.8, alpha=0.85)
        ax_b.set_yscale('log')
        ax_b.set_ylabel(r'$\tau^{\rm MFP}$ (s)', fontsize=12)
        ax_b.set_title('MFPT comparison — three friction methods', fontsize=12)
        ax_b.tick_params(which='both', direction='in', labelsize=11)
        for bar, t in zip(bars, ts):
            ax_b.text(bar.get_x() + bar.get_width()/2, t*1.3,
                      format_tau(t),
                      ha='center', va='bottom', fontsize=10)
    savefig(fig_b, OUTDIR, "mfpt_bar_three_methods", FMT)

    if args.quick_plots:
        print(f"\nDone. Compact numerical and figure outputs in: {OUTDIR}/")
        return

    # ════════════════════════════════════════════════════════════════════
    # Supplementary diagnostic figure suite
    #
    # Always produced (S1, S3, S4, S5, S5b, S7, S8). S9 (F_sol convergence)
    # only when --conv-scan is set, since it's expensive.
    # ════════════════════════════════════════════════════════════════════
    n_win = len(pullx_files)
    cmap_w = plt.get_cmap('rainbow')
    win_colors = [cmap_w(k / max(1, n_win - 1)) for k in range(n_win)]

    ncols_l = 4
    nrows_l = int(np.ceil(n_win / ncols_l))

    # Helper: histogram of a window's positions
    def _hist_win(fname, bin_edges, density=True):
        try:
            raw = parse_xvg(fname)
            n_use_w = len(raw) if END is None else min(END, len(raw))
            pos_w = raw[:n_use_w, 1]
            counts, _ = np.histogram(pos_w, bins=bin_edges, density=density)
            return counts, pos_w
        except Exception:
            return None, None

    # ── S1-style: cumulative P(x) over all windows, log-y ─────────────
    fig_s1, ax_s1 = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
    bin_edges_full = np.linspace(pmf_x_orig[0], pmf_x_orig[-1], 200)
    bin_centers_full = 0.5 * (bin_edges_full[:-1] + bin_edges_full[1:])
    P_sum = np.zeros_like(bin_centers_full)
    for fname in pullx_files:
        counts, _ = _hist_win(fname, bin_edges_full, density=True)
        if counts is not None:
            P_sum += counts
    ax_s1.semilogy(bin_centers_full, np.maximum(P_sum, 1e-6),
                   '-', color=PUB_MD_COLOR, lw=1.2)
    ax_s1.set_xlabel(LBL_X_NM, fontsize=12)
    ax_s1.set_ylabel(LBL_PX, fontsize=12)
    ax_s1.tick_params(which='both', direction='in', labelsize=10)
    ax_s1.minorticks_on()
    ax_s1.set_ylim(1e-5, ax_s1.get_ylim()[1])
    savefig(fig_s1, OUTDIR, "px_cumulative", FMT)

    # ── S17: combined A4 figure (friction + n_exp robustness + P(x)) ─────
    make_s17_combined(
        OUTDIR, FMT,
        x_win_sorted=x_plot_sorted,
        gvals_sorted={"gamma_eff": win_g_eff[order_plot],
                      "gamma_pos": win_g_pos[order_plot],
                      "gamma_sol": win_g_sol[order_plot]},
        method_styles=method_styles,
        x_dense_orig=x_dense_orig, profiles=profiles,
        log_mean_fn=log_running_mean,
        xs_val=xs_val_orig, xf_val=xf_val_orig,
        lbl_x=LBL_X_NM, lbl_gamma=LBL_GAMMA_UPS,
        px_centers=bin_centers_full, px_vals=P_sum,
        px_color=PUB_MD_COLOR, lbl_px=LBL_PX,
        s17_data=s17_nexp_data,
    )

    # ── S3-style: per-window P(x) vs harmonic Gaussian ──────────────────
    fig_s3, axs_s3 = plt.subplots(nrows_l, ncols_l,
                                  figsize=(2.8 * ncols_l, 1.9 * nrows_l),
                                  constrained_layout=True)
    axs_s3 = np.atleast_1d(axs_s3).flatten()
    for k, fname in enumerate(pullx_files):
        ax = axs_s3[k]
        try:
            raw = parse_xvg(fname)
            n_use_w = len(raw) if END is None else min(END, len(raw))
            pos_w = raw[:n_use_w, 1]
        except Exception:
            ax.set_visible(False)
            continue
        x_lo = float(np.min(pos_w))
        x_hi = float(np.max(pos_w))
        margin = 0.1 * (x_hi - x_lo + 1e-9)
        edges_k = np.linspace(x_lo - margin, x_hi + margin, 60)
        centers_k = 0.5 * (edges_k[:-1] + edges_k[1:])
        counts_k, _ = np.histogram(pos_w, bins=edges_k, density=True)
        mu = float(np.mean(pos_w))
        var = float(np.var(pos_w))
        if var > 0:
            P_harm = (np.exp(-(centers_k - mu)**2 / (2 * var))
                      / np.sqrt(2 * np.pi * var))
        else:
            P_harm = np.zeros_like(centers_k)
        ax.plot(centers_k, counts_k, '-', color=PUB_MD_COLOR, lw=1.0, label='MD')
        ax.plot(centers_k, P_harm, '--', color=PUB_FIT_COLOR, lw=1.0,
                label=r'$P_\mathrm{harm}$')
        publication_panel_title(ax, win_x_orig[k])
        ax.tick_params(labelsize=9, which='both', direction='in')
        ax.minorticks_on()
        if k == 0:
            ax.legend(fontsize=8, frameon=False)
    for k in range(n_win):
        ax = axs_s3[k]
        if k % ncols_l == 0:
            ax.set_ylabel(LBL_PX, fontsize=10)
        if k // ncols_l == nrows_l - 1 or k >= n_win - ncols_l:
            ax.set_xlabel(LBL_X_NM, fontsize=10)
    for ax in axs_s3[n_win:]:
        ax.set_visible(False)
    unify_grid_axes(axs_s3, n_win, logy=False, logx=False)
    savefig(fig_s3, OUTDIR, "S1_px_per_window_harmonic", FMT)

    # ── C^xx(t) MD vs fit (linear y, log x) ─────
    fig_s4, axs_s4 = plt.subplots(nrows_l, ncols_l,
                                  figsize=(2.8 * ncols_l, 2.0 * nrows_l),
                                  constrained_layout=True)
    axs_s4 = np.atleast_1d(axs_s4).flatten()
    for k, (t_f, c_f, res_k, Cxx0_k, ok_k, _, _) in enumerate(cxx_store):
        ax = axs_s4[k]
        ax.plot(t_f, c_f, '-', color='#1f77b4', lw=0.9, label='MD',
                rasterized=True)
        if ok_k and res_k is not None:
            t_dense = np.geomspace(max(t_f[0], 1e-2), t_f[-1], 2000)
            ax.plot(t_dense, cxx_model(t_dense, *res_k), '-',
                    color='#ff7f0e', lw=1.2, label='Fit')
        ax.axhline(0, color='#aaaaaa', ls='--', lw=0.6, zorder=0)
        ax.set_xscale('log')
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        publication_panel_title(ax, win_x_orig[k])
        ax.tick_params(labelsize=9, which='both', direction='in')
        ax.minorticks_on()
    for k in range(n_win):
        ax = axs_s4[k]
        if k % ncols_l == 0:
            ax.set_ylabel(LBL_CXX, fontsize=9)
        if k // ncols_l == nrows_l - 1 or k >= n_win - ncols_l:
            ax.set_xlabel(LBL_T_PS, fontsize=10)
    for ax in axs_s4[n_win:]:
        ax.set_visible(False)
    # Use one common y-axis across all panels. C^xx(0) is similar
    # across windows so a shared linear y is faithful and aids comparison.
    unify_grid_axes(axs_s4, n_win, logy=False, logx=True)
    from matplotlib.lines import Line2D
    handles_s4 = [Line2D([0], [0], color='#1f77b4', lw=1.5, label='MD'),
                  Line2D([0], [0], color='#ff7f0e', lw=1.5, label='Fit')]
    fig_s4.legend(handles=handles_s4, loc='upper center', ncol=2, fontsize=10,
                  frameon=False, bbox_to_anchor=(0.5, 1.06))
    savefig(fig_s4, OUTDIR, "S2_cxx_fits_grid", FMT)

    # Per-window decomposition of C^xx(t) into individual exponential
    # components. The spread of fitted time scales provides a direct visual
    # diagnostic of the multi-timescale relaxation that separates the
    # squared-ACF and linear-ACF friction constructions.
    fig_se, axs_se = plt.subplots(nrows_l, ncols_l,
                                  figsize=(2.8 * ncols_l, 2.0 * nrows_l),
                                  constrained_layout=True)
    axs_se = np.atleast_1d(axs_se).flatten()
    _comp_cmap = plt.get_cmap("viridis")
    for k, (t_f, c_f, res_k, Cxx0_k, ok_k, _, _) in enumerate(cxx_store):
        ax = axs_se[k]
        ax.plot(t_f, c_f, "-", color="#bbbbbb", lw=0.8, label="MD",
                rasterized=True, zorder=1)
        if ok_k and res_k is not None:
            A_fit = np.asarray(res_k[::2], dtype=float)
            tau_fit = np.abs(np.asarray(res_k[1::2], dtype=float))
            t_dense = np.geomspace(max(t_f[0], 1e-2), t_f[-1], 2000)
            ax.plot(t_dense, cxx_model(t_dense, *res_k), "-",
                    color="#d62728", lw=1.4, label="Fit (sum)", zorder=3)
            order = np.argsort(tau_fit)            # plot components fast -> slow
            ncomp = len(A_fit)
            for rank, i in enumerate(order):
                comp = (A_fit[i] / tau_fit[i]) * np.exp(-t_dense / tau_fit[i])
                col = _comp_cmap(rank / max(ncomp - 1, 1))
                ax.plot(t_dense, comp, "--", color=col, lw=1.0, zorder=2,
                        label=r"$\tau_{%d}$ = %.2g ps" % (rank + 1, tau_fit[i]))
        ax.axhline(0, color="#aaaaaa", ls="--", lw=0.6, zorder=0)
        ax.set_xscale("log")
        ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
        publication_panel_title(ax, win_x_orig[k])
        ax.tick_params(labelsize=9, which="both", direction="in")
        ax.minorticks_on()
        ax.legend(fontsize=5, frameon=False, loc="upper right")
    for k in range(n_win):
        ax = axs_se[k]
        if k % ncols_l == 0:
            ax.set_ylabel(LBL_CXX, fontsize=9)
        if k // ncols_l == nrows_l - 1 or k >= n_win - ncols_l:
            ax.set_xlabel(LBL_T_PS, fontsize=10)
    for ax in axs_se[n_win:]:
        ax.set_visible(False)
    unify_grid_axes(axs_se, n_win, logy=False, logx=True)
    savefig(fig_se, OUTDIR, "cxx_exponential_components_grid", FMT)
    # ============================================================
    # ============================================================

    # ── S5-style: running integral ∫₀^t C^xx ds, MD vs fit ─────────────
    # This is the convergence diagnostic for γ_pos (Hummer). For γ_eff
    # convergence see the cxx_squared_running_integral_grid figure below.
    fig_s5, axs_s5 = plt.subplots(nrows_l, ncols_l,
                                  figsize=(2.8 * ncols_l, 2.0 * nrows_l),
                                  constrained_layout=True)
    axs_s5 = np.atleast_1d(axs_s5).flatten()
    for k, (t_f, c_f, res_k, Cxx0_k, ok_k, _, _) in enumerate(cxx_store):
        ax = axs_s5[k]
        # Trapezoidal cumulative integral of MD C^xx
        run_md = np.zeros_like(c_f)
        if len(t_f) > 1:
            dt_arr = np.diff(t_f)
            run_md[1:] = np.cumsum(0.5 * (c_f[1:] + c_f[:-1]) * dt_arr)
        ax.plot(t_f, run_md, '-', color='#1f77b4', lw=0.9, label='MD',
                rasterized=True)
        if ok_k and res_k is not None:
            A_fit = res_k[::2]
            tau_fit = np.abs(res_k[1::2])
            t_dense = np.geomspace(max(t_f[0], 1e-2), t_f[-1], 2000)
            run_fit = np.zeros_like(t_dense)
            for i in range(len(A_fit)):
                run_fit += A_fit[i] * (1.0 - np.exp(-t_dense / tau_fit[i]))
            ax.plot(t_dense, run_fit, '-', color='#ff7f0e', lw=1.2, label='Fit')
        # No truncation marker in this diagnostic.
        ax.axhline(0, color='#aaaaaa', ls='--', lw=0.6, zorder=0)
        ax.set_xscale('log')
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        publication_panel_title(ax, win_x_orig[k])
        ax.tick_params(labelsize=9, which='both', direction='in')
        ax.minorticks_on()
    for k in range(n_win):
        ax = axs_s5[k]
        if k % ncols_l == 0:
            ax.set_ylabel(LBL_CXX_RUNINT, fontsize=9)
        if k // ncols_l == nrows_l - 1 or k >= n_win - ncols_l:
            ax.set_xlabel(LBL_T_PS, fontsize=10)
    for ax in axs_s5[n_win:]:
        ax.set_visible(False)
    fig_s5.legend(handles=handles_s4, loc='upper center', ncol=2, fontsize=10,
                  frameon=False, bbox_to_anchor=(0.5, 1.06))
    savefig(fig_s5, OUTDIR, "S3_cxx_running_integral_grid", FMT)

    # ── S5b-style: running integral ∫₀^t [C^xx(s)]² ds — γ_eff conv. ──
    # Convergence diagnostic for gamma_eff:
    #     γ_eff = 2 k_B T / C^xx(0)^3 · ∫₀^∞ [C^xx(s)]² ds
    # With C^xx(t) = Σᵢ (Aᵢ/τᵢ) e^{-t/τᵢ}, the analytic running integral is
    #     ∫₀^t [C^xx]² ds = Σᵢⱼ Aᵢ Aⱼ / (τᵢ+τⱼ) · (1 − e^{−(1/τᵢ+1/τⱼ) t})
    # The squared integrand suppresses long-lag noise → plateau at ~10²–10³ ps.
    fig_s5b, axs_s5b = plt.subplots(nrows_l, ncols_l,
                                    figsize=(2.8 * ncols_l, 2.0 * nrows_l),
                                    constrained_layout=True)
    axs_s5b = np.atleast_1d(axs_s5b).flatten()
    for k, (t_f, c_f, res_k, Cxx0_k, ok_k, _, _) in enumerate(cxx_store):
        ax = axs_s5b[k]
        # MD: trapezoidal running integral of [C^xx(s)]²
        c_sq = c_f**2
        run_md_sq = np.zeros_like(c_sq)
        if len(t_f) > 1:
            dt_arr = np.diff(t_f)
            run_md_sq[1:] = np.cumsum(0.5 * (c_sq[1:] + c_sq[:-1]) * dt_arr)
        # Integrate and display only the resolved signal range of C^xx(t),
        # i.e. up to its first zero crossing. This is the same noise-floor
        # criterion used in compute_coverage() (the source of the 0.94-1.00
        # convergence values). Beyond the first zero crossing C^xx is pure
        # noise that oscillates about zero; squaring it rectifies that noise
        # so the *numerical* integral keeps climbing, which is not physical.
        # gamma_eff itself is unaffected: it is taken from the analytic fit
        # integral, not from this numerical curve.
        sign_changes = np.where(np.diff(np.sign(c_f)))[0]
        t_cut = t_f[sign_changes[0]] if len(sign_changes) else t_f[-1]
        run_fit_sq = None
        if ok_k and res_k is not None:
            A_fit = res_k[::2]
            tau_fit = np.abs(res_k[1::2])
            t_dense = np.geomspace(max(t_f[0], 1e-2), t_cut, 2000)
            run_fit_sq = np.zeros_like(t_dense)
            for i in range(len(A_fit)):
                for j in range(len(A_fit)):
                    k_ij = 1.0/tau_fit[i] + 1.0/tau_fit[j]
                    run_fit_sq += (A_fit[i]*A_fit[j] / (tau_fit[i]+tau_fit[j])
                                   * (1.0 - np.exp(-k_ij * t_dense)))
        m_md = t_f <= t_cut
        ax.plot(t_f[m_md], run_md_sq[m_md], '-', color='#1f77b4', lw=0.9,
                label='MD', rasterized=True)
        if run_fit_sq is not None:
            m_fit = t_dense <= t_cut
            ax.plot(t_dense[m_fit], run_fit_sq[m_fit], '-', color='#ff7f0e',
                    lw=1.2, label='Fit')
        ax.axhline(0, color='#aaaaaa', ls='--', lw=0.6, zorder=0)
        ax.set_xscale('log')
        ax.set_xlim(max(t_f[0], 1e-2), t_cut)
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        publication_panel_title(ax, win_x_orig[k])
        ax.tick_params(labelsize=9, which='both', direction='in')
        ax.minorticks_on()
    for k in range(n_win):
        ax = axs_s5b[k]
        if k % ncols_l == 0:
            ax.set_ylabel(r'$\int_0^t [C^{xx}(s)]^2\,ds$ (nm$^4$ ps)',
                          fontsize=9)
        if k // ncols_l == nrows_l - 1 or k >= n_win - ncols_l:
            ax.set_xlabel(LBL_T_PS, fontsize=10)
    for ax in axs_s5b[n_win:]:
        ax.set_visible(False)
    fig_s5b.legend(handles=handles_s4, loc='upper center', ncol=2,
                   fontsize=10, frameon=False, bbox_to_anchor=(0.5, 1.06))
    savefig(fig_s5b, OUTDIR, "cxx_squared_running_integral_grid", FMT)

    # ── S7-style: ⟨F^sol(0) F^sol(t)⟩ MD vs fit ────────────────────────
    fig_s7, axs_s7 = plt.subplots(nrows_l, ncols_l,
                                  figsize=(2.8 * ncols_l, 2.0 * nrows_l),
                                  constrained_layout=True)
    axs_s7 = np.atleast_1d(axs_s7).flatten()
    for k, d in enumerate(gsol_diag_lst):
        ax = axs_s7[k]
        if d is None:
            ax.set_title(f"$x_0$ = {win_x_orig[k]:.3g} nm (failed)",
                         fontsize=9, color='crimson')
            ax.tick_params(labelsize=9)
            continue
        t_lag = d["t_lag_ps"]
        C_FF = d["C_FF"]
        ax.plot(t_lag, C_FF, '-', color=PUB_MD_COLOR, lw=0.9, label='MD',
                rasterized=True)
        if d.get("fit_params") is not None:
            t_dense = np.geomspace(max(t_lag[1], 1e-3), t_lag[-1], 1500)
            ax.plot(t_dense, cxx_model(t_dense, *d["fit_params"]),
                    '-', color=PUB_FIT_COLOR, lw=1.2, label='Fit')
        ax.axhline(0, color='#aaaaaa', ls='--', lw=0.6, zorder=0)
        ax.set_xscale('log')
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        publication_panel_title(ax, win_x_orig[k])
        ax.tick_params(labelsize=9, which='both', direction='in')
        ax.minorticks_on()
    for k in range(n_win):
        ax = axs_s7[k]
        if k % ncols_l == 0:
            ax.set_ylabel(LBL_FSOL,
                          fontsize=9)
        if k // ncols_l == nrows_l - 1 or k >= n_win - ncols_l:
            ax.set_xlabel(LBL_T_PS, fontsize=10)
    for ax in axs_s7[n_win:]:
        ax.set_visible(False)
    fig_s7.legend(handles=handles_s4, loc='upper center', ncol=2, fontsize=10,
                  frameon=False, bbox_to_anchor=(0.5, 1.06))
    savefig(fig_s7, OUTDIR, "S5_fsol_autocorr_grid", FMT)

    # ── S8-style: running integral ∫₀^t ⟨F^sol F^sol⟩ ds, MD vs fit ───
    fig_s8, axs_s8 = plt.subplots(nrows_l, ncols_l,
                                  figsize=(2.8 * ncols_l, 2.0 * nrows_l),
                                  constrained_layout=True)
    axs_s8 = np.atleast_1d(axs_s8).flatten()
    for k, d in enumerate(gsol_diag_lst):
        ax = axs_s8[k]
        if d is None:
            ax.set_title(f"$x_0$ = {win_x_orig[k]:.3g} nm (failed)",
                         fontsize=9, color='crimson')
            ax.tick_params(labelsize=9)
            continue
        t_lag = d["t_lag_ps"]
        run_md = d["run_int"]
        ax.plot(t_lag, run_md, '-', color=PUB_MD_COLOR, lw=0.9, label='MD',
                rasterized=True)
        if d.get("fit_params") is not None:
            A_fit = d["fit_params"][::2]
            tau_fit = np.abs(d["fit_params"][1::2])
            t_dense = np.geomspace(max(t_lag[1], 1e-3), t_lag[-1], 1500)
            run_fit = np.zeros_like(t_dense)
            for i in range(len(A_fit)):
                run_fit += A_fit[i] * (1.0 - np.exp(-t_dense / tau_fit[i]))
            ax.plot(t_dense, run_fit, '-', color=PUB_FIT_COLOR, lw=1.2, label='Fit')
        ax.axhline(0, color=PUB_ZERO_COLOR, ls='--', lw=0.6, zorder=0)
        ax.set_xscale('log')
        ax.ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
        publication_panel_title(ax, win_x_orig[k])
        ax.tick_params(labelsize=9, which='both', direction='in')
        ax.minorticks_on()
    for k in range(n_win):
        ax = axs_s8[k]
        if k % ncols_l == 0:
            ax.set_ylabel(LBL_FSOL_RUNINT,
                          fontsize=9)
        if k // ncols_l == nrows_l - 1 or k >= n_win - ncols_l:
            ax.set_xlabel(LBL_T_PS, fontsize=10)
    for ax in axs_s8[n_win:]:
        ax.set_visible(False)
    fig_s8.legend(handles=handles_s4, loc='upper center', ncol=2, fontsize=10,
                  frameon=False, bbox_to_anchor=(0.5, 1.06))
    savefig(fig_s8, OUTDIR, "fsol_running_integral_grid", FMT)

    # gsol_diag_lst is not used past this point (the combined figure does not
    # reference it); release it before the final, memory-heaviest figure.
    del gsol_diag_lst
    gc.collect()

    # ── S9-style: F^sol autocorrelation at increasing trajectory fractions
    if args.conv_scan:
        _sim_lens9 = [s for s in sim_lengths_ns if np.isfinite(s) and s > 0]
        traj_len_ns9 = min(_sim_lens9) if _sim_lens9 else np.nan
        fractions_s9 = resolve_conv_fractions(args.conv_fractions, traj_len_ns9)
        print(f"  S9-style F^sol convergence scan: "
              f"fractions = {fractions_s9} ...")

        fig_s9, axs_s9 = plt.subplots(nrows_l, ncols_l,
                                      figsize=(2.8 * ncols_l, 2.0 * nrows_l),
                                      constrained_layout=True)
        axs_s9 = np.atleast_1d(axs_s9).flatten()
        cmap_f = plt.get_cmap(PUB_TSIM_CMAP)

        # Show the F^sol-ACF lag out to the full trajectory
        # length. Setting S9_LAG_CAP_PS = None lets the lag run to the full
        # half-trajectory inside compute_gamma_sol (plotting only; the
        # gamma_sol VALUE is computed in the main per-window pass). Set a finite
        # number of ps to re-impose a hard ceiling if memory is a concern.
        S9_LAG_CAP_PS = None
        s9_stride = max(1, args.conv_stride)
        dt_s9 = DT * s9_stride
        for k, fname in enumerate(pullx_files):
            ax = axs_s9[k]
            try:
                raw = parse_xvg(fname)
                n_avail = len(raw)
                n_full = n_avail if END is None else min(END, n_avail)
                pos_full = raw[:n_full, 1].copy()
                del raw
            except Exception:
                ax.set_visible(False)
                continue
            if s9_stride > 1:
                pos_full = pos_full[::s9_stride]
            panel_peak = 0.0
            for fi, frac in enumerate(fractions_s9):
                n_use = max(int(frac * len(pos_full)), 2000)
                n_use = min(n_use, len(pos_full))
                sub = pos_full[:n_use]
                _, _, diag_f = compute_gamma_sol(
                    sub, dt_s9, K_UMB, KBT,
                    sg_window=SG_WINDOW, sg_polyorder=SG_POLY,
                    trunc_ps=S9_LAG_CAP_PS, fit_cff=False)
                if diag_f is None:
                    continue
                col = cmap_f(fi / max(1, len(fractions_s9) - 1))
                C_FF_plot = np.where(diag_f["C_FF"] > 0,
                                     diag_f["C_FF"], np.nan)
                finite = C_FF_plot[np.isfinite(C_FF_plot)]
                if finite.size:
                    panel_peak = max(panel_peak, float(finite.max()))
                ax.loglog(diag_f["t_lag_ps"], C_FF_plot,
                          '-', color=col, lw=0.9, alpha=0.85)
                del diag_f, C_FF_plot
            del pos_full
            ax.set_title(f"$x_0$ = {win_x_orig[k]:.3g} nm",
                         fontsize=9, pad=2)
            if panel_peak > 0:
                # Use ~4 visible decades, floored above the noisy
                # near-zero tail so zero-crossing spikes drop below the axis.
                ax.set_ylim(bottom=panel_peak / CONV_FSOL_DECADES_FLOOR)
            ax.tick_params(labelsize=9, which='both', direction='in')
            ax.minorticks_on()

        for k in range(n_win):
            ax = axs_s9[k]
            if k % ncols_l == 0:
                ax.set_ylabel(LBL_FSOL,
                              fontsize=9)
            if k // ncols_l == nrows_l - 1 or k >= n_win - ncols_l:
                ax.set_xlabel(LBL_T_PS, fontsize=10)
        for ax in axs_s9[n_win:]:
            ax.set_visible(False)
        if np.isfinite(traj_len_ns9):
            labels_s9 = [f'{frac * traj_len_ns9 / 1000.0:.1f}'
                         for frac in fractions_s9]
            leg_title_s9 = r'$t_{\mathrm{sim}}$ [$\mu$s]'
        else:
            labels_s9 = [f'{frac:.2g}' for frac in fractions_s9]
            leg_title_s9 = 'trajectory fraction'
        handles_s9 = [Line2D([0], [0],
                             color=cmap_f(fi / max(1, len(fractions_s9) - 1)),
                             lw=1.5, label=labels_s9[fi])
                      for fi, frac in enumerate(fractions_s9)]
        fig_s9.legend(handles=handles_s9, loc='upper center',
                      ncol=min(len(fractions_s9), 10), fontsize=8, frameon=False,
                      title=leg_title_s9, title_fontsize=9,
                      bbox_to_anchor=(0.5, 1.04))
        unify_grid_axes(axs_s9, n_win, logy=True,
                        ydecades=np.log10(CONV_FSOL_DECADES_FLOOR))
        savefig(fig_s9, OUTDIR, "S6_fsol_convergence_scan", FMT)

    # ════════════════════════════════════════════════════════════════════
    # SUPPLEMENTARY COMBINED FIGURE — A4 landscape, 7 panels (a–g)
    # ════════════════════════════════════════════════════════════════════
    print("\n  Building combined supplementary figure (panels a–g) ...")
    gc.collect()

    g_dense_eff = profiles["gamma_eff"]["g_dense"]
    D_dense_eff = KBT / np.where(g_dense_eff > 0, g_dense_eff, np.nan)  # nm²/ps
    use_sig_eff = profiles["gamma_eff"]["use_sigmoid"]
    sig_label = 'Fit'

    x_gamma_orig_for_eff = (
        (pmf_x_orig[0] + pmf_x_orig[-1]) - profiles["gamma_eff"]["x_windows"]
        if flipped else profiles["gamma_eff"]["x_windows"]
    )
    g_eff_windows = profiles["gamma_eff"]["g_windows"]
    finite_eff = np.isfinite(g_eff_windows)
    x_g_sort = x_gamma_orig_for_eff[finite_eff]
    y_g_sort = g_eff_windows[finite_eff]
    order_eff = np.argsort(x_g_sort)
    x_g_sort = x_g_sort[order_eff]
    y_g_sort = y_g_sort[order_eff]
    D_g_sort = (KBT / y_g_sort) * 1e3   # nm² / ns

    def _log_smooth(y_arr):
        y_arr = np.asarray(y_arr)
        if len(y_arr) < 3:
            return y_arr.copy()
        log_y = np.log10(np.maximum(y_arr, 1e-30))
        kern = np.ones(3) / 3.0
        out = np.convolve(log_y, kern, mode='same')
        out[0] = np.mean(log_y[:2])
        out[-1] = np.mean(log_y[-2:])
        return 10 ** out

    mask = x_dense >= xs_dense
    tau_s_eff = mfpt_summary["gamma_eff"].get("tau_s_profile",
                                              np.zeros_like(x_dense))
    tau_ms_eff = np.abs(tau_s_eff[mask]) * 1e3
    valid_ms = tau_ms_eff > 0
    tau_eff = mfpt_summary["gamma_eff"]["tau_s"]

    fig_combo = plt.figure(figsize=(11.0, 7.6), constrained_layout=False)
    gs_outer = fig_combo.add_gridspec(
        2, 1, height_ratios=[1.0, 1.6],
        hspace=0.45, left=0.07, right=0.99, top=0.92, bottom=0.08)

    gs_top = gs_outer[0].subgridspec(1, 3, wspace=0.45)
    ax_a = fig_combo.add_subplot(gs_top[0, 0])
    ax_b = fig_combo.add_subplot(gs_top[0, 1])
    ax_d = fig_combo.add_subplot(gs_top[0, 2])

    gs_bot = gs_outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.30)
    ax_e = fig_combo.add_subplot(gs_bot[0, 0])
    gs_fg = gs_bot[0, 1].subgridspec(2, 1, height_ratios=[1.0, 1.0],
                                     hspace=0.18)
    ax_f = fig_combo.add_subplot(gs_fg[0, 0])
    ax_g = fig_combo.add_subplot(gs_fg[1, 0], sharex=ax_f)

    LBL = 10
    TIT = 11
    TCK = 9
    LEG = 9
    PANEL_LBL = 13
    ANNOT = 9

    def _panel_label(ax, letter, x=-0.18, y=1.05):
        ax.text(x, y, letter, transform=ax.transAxes,
                fontsize=PANEL_LBL, fontweight='bold',
                va='top', ha='left')

    _x_pad = 0.02 * (pmf_x_orig[-1] - pmf_x_orig[0])
    xlo_c, xhi_c = pmf_x_orig[0] - _x_pad, pmf_x_orig[-1] + _x_pad

    # ── Panel a: PMF ────────────────────────────────────────────────────
    if pmf_err_orig is not None:
        _scale = args.pmf_error_scale
        ax_a.fill_between(
            pmf_x_orig,
            (pmf_U_orig - _scale * pmf_err_orig) / KBT,
            (pmf_U_orig + _scale * pmf_err_orig) / KBT,
            alpha=0.20, color='0.45', label=rf'$\pm${_scale:g}$\sigma$')
    ax_a.plot(pmf_x_orig, pmf_U_orig / KBT, 'k-', lw=1.6)
    ax_a.fill_between(pmf_x_orig, 0, pmf_U_orig / KBT,
                      where=(pmf_U_orig / KBT > 0), alpha=0.08,
                      color='crimson')
    ax_a.axvline(xs_val_orig, color='steelblue', ls='--', lw=1.0,
                 label=f'$x_s$ = {xs_val_orig:.3f} nm')
    ax_a.axvline(xf_val_orig, color='crimson', ls='--', lw=1.0,
                 label=f'$x_f$ = {xf_val_orig:.3f} nm')
    ax_a.set_xlabel('$x$ (nm)', fontsize=LBL)
    ax_a.set_ylabel('$U(x) / k_BT$', fontsize=LBL)
    ax_a.set_title('Free energy', fontsize=TIT)
    ax_a.set_xlim(xlo_c, xhi_c)
    ax_a.legend(fontsize=LEG, loc='best')
    ax_a.tick_params(which='both', direction='in', labelsize=TCK)
    ax_a.minorticks_on()
    _panel_label(ax_a, 'a')

    # ── Panel b: gamma_eff(x) (smooth style) ────────────────────────────
    ax_b.semilogy(x_dense_orig, g_dense_eff, '-', color='tomato',
                  lw=0.9, alpha=0.30, label=sig_label)
    ax_b.semilogy(x_g_sort, y_g_sort, 'o', color='tomato',
                  ms=4.0, alpha=0.55, label='windows')
    ax_b.semilogy(x_g_sort, _log_smooth(y_g_sort), '-', color='tomato',
                  lw=1.8, alpha=0.95, label='3-pt mean')
    ax_b.set_xlabel('$x$ (nm)', fontsize=LBL)
    ax_b.set_ylabel(r'$\gamma_{\rm eff}$ [u/ps]',
                    fontsize=LBL)
    ax_b.set_title('Friction', fontsize=TIT)
    ax_b.set_xlim(xlo_c, xhi_c)
    ax_b.legend(fontsize=LEG, loc='best')
    ax_b.tick_params(which='both', direction='in', labelsize=TCK)
    ax_b.minorticks_on()
    _panel_label(ax_b, 'b')

    # ── (Diffusion panel removed; D_eff is still computed above) ─────────

    # ── Panel c: MFPT ───────────────────────────────────────────────────
    x_mfpt_orig_d = ((pmf_x_orig[0] + pmf_x_orig[-1]) - x_dense[mask]
                     if flipped else x_dense[mask])
    _m_eff = mfpt_summary["gamma_eff"]
    if "tau_s_low_profile" in _m_eff:
        _lo_ms = np.abs(_m_eff["tau_s_low_profile"][mask]) * 1e3
        _hi_ms = np.abs(_m_eff["tau_s_high_profile"][mask]) * 1e3
        _band = valid_ms & np.isfinite(_lo_ms) & np.isfinite(_hi_ms) & (_hi_ms > 0)
        _positive = _lo_ms[_band & (_lo_ms > 0)]
        _floor = _positive.min() * 0.5 if _positive.size else 1e-300
        ax_d.fill_between(x_mfpt_orig_d[_band],
                          np.maximum(_lo_ms[_band], _floor),
                          np.maximum(_hi_ms[_band], _floor),
                          color='darkgreen', alpha=0.18, linewidth=0,
                          label=rf'PMF $\pm${args.pmf_error_scale:g}$\sigma$')
    ax_d.semilogy(x_mfpt_orig_d[valid_ms], tau_ms_eff[valid_ms],
                  '-', color='darkgreen', lw=1.8)
    ax_d.axvline(xs_val_orig, color='steelblue', ls='--', lw=1.0, alpha=0.8)
    ax_d.axvline(xf_val_orig, color='crimson',   ls='--', lw=1.0, alpha=0.8)
    for t_ref, lbl_t, ls_t in [(1e-3, '1 µs', ':'),
                               (1e0, '1 ms', '--'),
                               (1e3, '1 s',  '-.')]:
        ax_d.axhline(t_ref, color='#999', ls=ls_t, lw=0.7, label=lbl_t)
    xf_for_arrow = ((pmf_x_orig[0] + pmf_x_orig[-1]) - xf_dense
                    if flipped else xf_dense)
    if np.isfinite(tau_eff) and tau_eff > 0:
        _tau_eff_text = (format_tau_uncertainty(
            tau_eff, _m_eff["tau_s_low"], _m_eff["tau_s_high"])
            if "tau_s_low" in _m_eff else format_tau(tau_eff))
        ax_d.annotate(f'$\\tau$ = {_tau_eff_text}',
                      xy=(xf_for_arrow, tau_eff * 1e3),
                      xytext=(xf_for_arrow + 0.1, tau_eff * 1e3 / 100),
                      fontsize=ANNOT, color='darkgreen',
                      arrowprops=dict(arrowstyle='->', color='darkgreen',
                                      lw=0.8))
    ax_d.set_xlabel('$x_f$ (nm)', fontsize=LBL)
    ax_d.set_ylabel(r'$\tau^{\rm MFP}$ (ms)', fontsize=LBL)
    ax_d.set_title('MFPT', fontsize=TIT)
    ax_d.set_xlim(xlo_c, xhi_c)
    ax_d.legend(fontsize=LEG, loc='upper left')
    ax_d.tick_params(which='both', direction='in', labelsize=TCK)
    ax_d.minorticks_on()
    _panel_label(ax_d, 'c')

    # ── Panel e: normalised C^xx(t) per window ─────────────────────────
    cmap_e = plt.get_cmap('rainbow')
    n_w = max(1, len(cxx_store))
    for k, (t_f, c_f, res_k, Cxx0_k, ok_k, conv_int, t_conv) in enumerate(cxx_store):
        if not ok_k or Cxx0_k <= 0 or res_k is None:
            continue
        col = cmap_e(k / max(1, n_w - 1))
        A_k = res_k[::2]
        tau_k = np.abs(res_k[1::2])
        t_plot_ps = t_conv * 1000.0
        cxx_recon = np.zeros_like(t_plot_ps)
        for ii in range(len(A_k)):
            cxx_recon += A_k[ii] / tau_k[ii] * np.exp(-t_plot_ps / tau_k[ii])
        ax_e.plot(t_conv, cxx_recon / Cxx0_k, '-',
                  color=col, lw=0.8, alpha=0.85)
    ax_e.axhline(0, color='k', ls='--', lw=0.5)
    ax_e.axhline(1.0/np.e, color='#888', ls='-.', lw=0.5, label='1/e level')
    ax_e.set_xlabel('$t$ (ns)', fontsize=LBL)
    ax_e.set_ylabel('$C^{xx}(t) / C^{xx}(0)$', fontsize=LBL)
    ax_e.set_title('Position autocorrelation per window', fontsize=TIT)
    try:
        max_t_in_data = max((t_conv[-1] for *_, t_conv in cxx_store), default=30)
    except Exception:
        max_t_in_data = 30
    ax_e.set_xlim(0, min(40, float(max_t_in_data)))
    ax_e.set_ylim(-0.1, 1.05)
    ax_e.legend(fontsize=LEG, loc='upper right')
    ax_e.tick_params(which='both', direction='in', labelsize=TCK)
    ax_e.minorticks_on()
    _panel_label(ax_e, 'd')

    # ── Panel f: PMF + umbrella potentials ──────────────────────────────
    ax_f.plot(pmf_x_orig, pmf_U_orig / KBT, 'k-', lw=1.6, zorder=5)
    ax_f.axvline(xs_val_orig, color='steelblue', ls='--', lw=0.8, alpha=0.7)
    ax_f.axvline(xf_val_orig, color='crimson',   ls='--', lw=0.8, alpha=0.7)
    x_plot_range = np.linspace(pmf_x_orig[0], pmf_x_orig[-1], 1500)
    win_pos_for_f = win_x_orig
    sigma_umb = np.sqrt(KBT / K_UMB)
    for k_w, xmean in enumerate(win_pos_for_f):
        col = cmap_e(k_w / max(1, len(win_pos_for_f) - 1))
        u_umb = 0.5 * K_UMB * (x_plot_range - xmean)**2 / KBT
        mask_umb = np.abs(x_plot_range - xmean) < 3 * sigma_umb
        ax_f.plot(x_plot_range[mask_umb], u_umb[mask_umb],
                  '-', color=col, lw=0.7, alpha=0.55)
    ax_f.set_ylabel('$U / k_BT$', fontsize=LBL)
    ax_f.set_title('Umbrella potentials', fontsize=TIT)
    ax_f.set_ylim(-0.5, min(15, pmf_U_orig.max()/KBT + 2))
    ax_f.set_xlim(xlo_c, xhi_c)
    ax_f.tick_params(which='both', direction='in', labelsize=TCK,
                     labelbottom=False)
    ax_f.minorticks_on()
    _panel_label(ax_f, 'e')

    # ── Panel g: sampled-position histograms per window ────────────────
    bin_edges_c = np.linspace(pmf_x_orig[0], pmf_x_orig[-1], 120)
    bin_centers_c = 0.5 * (bin_edges_c[:-1] + bin_edges_c[1:])
    total_counts_c = np.zeros(len(bin_centers_c))
    for k_w, fname in enumerate(pullx_files):
        col = cmap_e(k_w / max(1, len(pullx_files) - 1))
        try:
            raw_w = parse_xvg(fname)
            n_use_w = len(raw_w) if END is None else min(END, len(raw_w))
            pos_w = np.array(raw_w[:n_use_w, 1])   # detach the small slice we need
            del raw_w                              # drop the full file array now
            counts_n, _ = np.histogram(pos_w, bins=bin_edges_c, density=True)
            ax_g.plot(bin_centers_c, counts_n, '-', color=col, lw=0.8, alpha=0.7)
            counts_a, _ = np.histogram(pos_w, bins=bin_edges_c, density=False)
            total_counts_c += counts_a
            del pos_w
            gc.collect()
        except Exception:
            continue
    covered_bins = total_counts_c > 0
    ymax_g = ax_g.get_ylim()[1] if ax_g.get_ylim()[1] > 0 else 1
    ax_g.fill_between(bin_centers_c, 0, ymax_g,
                      where=covered_bins, alpha=0.06, color='steelblue',
                      label='sampled region')
    ax_g.axvline(xs_val_orig, color='steelblue', ls='--', lw=0.8, alpha=0.7)
    ax_g.axvline(xf_val_orig, color='crimson',   ls='--', lw=0.8, alpha=0.7)
    ax_g.set_xlabel('$x$ (nm)', fontsize=LBL)
    ax_g.set_ylabel('Probability density', fontsize=LBL)
    ax_g.set_title('Sampled position distributions', fontsize=TIT)
    ax_g.set_xlim(xlo_c, xhi_c)
    ax_g.legend(fontsize=LEG, loc='best')
    ax_g.tick_params(which='both', direction='in', labelsize=TCK)
    ax_g.minorticks_on()
    _panel_label(ax_g, 'f')

    fig_combo.suptitle(
        f'MemEngine-MD ligand-dissociation analysis '
        f'($\\Delta U$ = {delta_U/KBT:.1f} $k_BT$, '
        f'$\\tau$ = {_tau_eff_text if np.isfinite(tau_eff) and tau_eff > 0 else format_tau(tau_eff)})',
        fontsize=12, y=0.98)

    savefig(fig_combo, OUTDIR, "supplementary_combined", FMT)

    print(f"\nDone. Outputs in: {OUTDIR}/")


if __name__ == "__main__":
    main()
