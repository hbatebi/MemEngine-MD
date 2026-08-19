from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

R_KJ_MOL_K = 8.31446261815324e-3


def load_yaml(path: str | Path) -> tuple[dict[str, Any], Path]:
    config_path = Path(path).expanduser().resolve()
    with config_path.open(encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Configuration root must be a mapping: {config_path}")
    return data, config_path


def expand_path(value: str | Path, base: Path) -> str:
    text = os.path.expandvars(os.path.expanduser(str(value)))
    path = Path(text)
    if not path.is_absolute():
        path = base / path
    return str(path.resolve())


def get_kbt(config: dict[str, Any]) -> float:
    physics = config.get("physics", {})
    if "kbt_kj_mol" in physics:
        return float(physics["kbt_kj_mol"])
    if "temperature_K" in physics:
        return R_KJ_MOL_K * float(physics["temperature_K"])
    raise ValueError(
        "physics.temperature_K or physics.kbt_kj_mol is required. "
        "MemEngine-MD does not silently assume a temperature."
    )


def engine_argv(config: dict[str, Any], config_path: Path) -> list[str]:
    base = config_path.parent
    inp = config.get("input", {})
    physics = config.get("physics", {})
    friction = config.get("friction", {})
    analysis = config.get("analysis", {})
    mfpt = config.get("mfpt", {})
    output = config.get("output", {})

    args: list[str] = []
    if inp.get("pmf_bootstrap"):
        args += ["--pmf-bs", expand_path(inp["pmf_bootstrap"], base)]
    elif inp.get("pmf"):
        args += ["--pmf", expand_path(inp["pmf"], base)]
    else:
        raise ValueError("input.pmf_bootstrap or input.pmf is required")

    if not inp.get("pullx"):
        raise ValueError("input.pullx is required")
    args += ["--pullx", expand_path(inp["pullx"], base)]
    args += ["--kbt", str(get_kbt(config))]
    args += ["--dt", str(float(physics.get("dt_ps", 0.02)))]
    args += ["--k-umbrella", str(float(physics.get("umbrella_force_constant", 1000.0)))]

    scalar_map = {
        "stride": (friction, "position_stride"),
        "nexp": (friction, "exponential_components"),
        "nsub": (friction, "fit_points"),
        "sg-window": (friction, "savgol_window"),
        "sg-poly": (friction, "savgol_polynomial"),
        "gsol-frames": (friction, "solvent_force_frames"),
        "trunc-ns": (analysis, "truncation_ns"),
        "end-ns": (analysis, "end_ns"),
        "njobs": (analysis, "workers"),
        "pmf-error-scale": (analysis, "pmf_error_scale"),
        "xs-user": (mfpt, "bound_state_nm"),
        "xf-user": (mfpt, "absorbing_boundary_nm"),
    }
    defaults = {
        "position_stride": 1,
        "exponential_components": 4,
        "fit_points": 10000,
        "savgol_window": 11,
        "savgol_polynomial": 3,
        "workers": 1,
        "pmf_error_scale": 1.0,
    }
    for flag, (section, key) in scalar_map.items():
        value = section.get(key, defaults.get(key))
        if value is None or value == "auto" or value == "all":
            continue
        args += [f"--{flag}", str(value)]

    if friction.get("skip_solvent_force", False):
        args.append("--skip-gamma-sol")
    if analysis.get("adaptive", False):
        args.append("--adaptive")
    if analysis.get("convergence_scan", False):
        args.append("--conv-scan")
    if analysis.get("exponential_component_scan", False):
        args.append("--nexp-scan")
    values = analysis.get("exponential_component_values")
    if values:
        args += ["--nexp-values", ",".join(str(v) for v in values)]
    if analysis.get("latex_tables", False):
        args.append("--latex-tables")
    if analysis.get("no_plots", False):
        args.append("--no-plots")
    if analysis.get("quick_plots", False):
        args.append("--quick-plots")
    if mfpt.get("clamp_outside_sampling", False):
        args.append("--clamp")

    out_dir = output.get("directory", "memengine_results")
    args += ["--out", expand_path(out_dir, base)]
    formats = output.get("formats", ["svg"])
    if isinstance(formats, list):
        normalized = [str(x).strip().lower() for x in formats if str(x).strip()]
        allowed = {"svg", "png", "pdf"}
        invalid = [x for x in normalized if x not in allowed]
        if invalid:
            raise ValueError(f"Unsupported output format(s): {', '.join(invalid)}")
        unique = []
        for item in normalized:
            if item not in unique:
                unique.append(item)
        if set(unique) == {"svg", "png", "pdf"}:
            fmt = "all"
        elif set(unique) == {"svg", "png"}:
            fmt = "both"
        elif len(unique) == 1:
            fmt = unique[0]
        else:
            fmt = ",".join(unique)
    else:
        fmt = str(formats)
    args += ["--fmt", fmt]
    return args
