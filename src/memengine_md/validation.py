from __future__ import annotations

import glob
from pathlib import Path
from typing import Any

import numpy as np

from .config import expand_path, get_kbt


def _read_first_two_columns(path: str, max_rows: int = 10_000) -> np.ndarray:
    p = Path(path)
    if p.suffix.lower() == ".npy":
        arr = np.load(p, mmap_mode="r", allow_pickle=False)
        arr = np.asarray(arr[: min(len(arr), max_rows), :2], dtype=float)
        return arr
    rows = []
    with p.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            s = line.strip()
            if not s or s[0] in "#@":
                continue
            cols = s.split()
            try:
                rows.append((float(cols[0]), float(cols[1])))
            except (ValueError, IndexError):
                continue
            if len(rows) >= max_rows:
                break
    return np.asarray(rows, dtype=float)


def validate_config(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    base = config_path.parent
    inp = config.get("input", {})
    physics = config.get("physics", {})
    friction = config.get("friction", {})
    report: dict[str, Any] = {"config": str(config_path), "errors": [], "warnings": []}

    try:
        report["kbt_kj_mol"] = get_kbt(config)
    except Exception as exc:
        report["errors"].append(str(exc))

    pmf_value = inp.get("pmf_bootstrap") or inp.get("pmf")
    if not pmf_value:
        report["errors"].append("Missing input.pmf_bootstrap or input.pmf")
    else:
        pmf_path = Path(expand_path(pmf_value, base))
        report["pmf"] = str(pmf_path)
        if not pmf_path.exists():
            report["errors"].append(f"PMF file does not exist: {pmf_path}")

    pullx_pattern = inp.get("pullx")
    if not pullx_pattern:
        report["errors"].append("Missing input.pullx")
        return report
    pattern = expand_path(pullx_pattern, base)
    files = sorted(glob.glob(pattern))
    report["pullx_pattern"] = pattern
    report["window_count"] = len(files)
    if not files:
        report["errors"].append(f"No trajectories match: {pattern}")
        return report

    intervals = []
    durations = []
    for path in files[: min(len(files), 8)]:
        arr = _read_first_two_columns(path)
        if arr.ndim != 2 or arr.shape[1] < 2 or len(arr) < 3:
            report["errors"].append(f"Invalid trajectory structure: {path}")
            continue
        dt = np.diff(arr[:, 0])
        if np.any(~np.isfinite(arr)):
            report["errors"].append(f"Non-finite values in trajectory: {path}")
        if np.any(dt <= 0):
            report["errors"].append(f"Time is not strictly increasing: {path}")
        else:
            intervals.append(float(np.median(dt)))
        # For npy, use mmap to inspect final timestamp without reading the full file.
        if Path(path).suffix.lower() == ".npy":
            full = np.load(path, mmap_mode="r", allow_pickle=False)
            durations.append(float(full[-1, 0] - full[0, 0]))

    if intervals:
        detected = float(np.median(intervals))
        report["detected_dt_ps"] = detected
        configured = float(physics.get("dt_ps", detected))
        report["configured_dt_ps"] = configured
        if not np.isclose(detected, configured, rtol=1e-6, atol=1e-9):
            report["errors"].append(
                f"Configured dt_ps={configured:g} does not match detected sampling interval {detected:g} ps"
            )
        if detected > 0.2 and not friction.get("skip_solvent_force", False):
            report["errors"].append(
                "Sampling interval is too coarse for solvent-force friction. "
                "Set friction.skip_solvent_force: true or supply original high-frequency trajectories."
            )
        elif detected > 0.2:
            report["warnings"].append(
                "Coarse-sampled data: gamma_eff and gamma_pos are enabled; gamma_sol is deliberately skipped."
            )
    if durations:
        report["trajectory_duration_ns"] = float(np.median(durations) / 1000.0)
    return report
