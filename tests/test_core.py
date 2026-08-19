from pathlib import Path
import numpy as np

from memengine_md.engine import (
    compute_mfpt_profile,
    gamma_eff_from_fit,
    gamma_pos_from_fit,
    parse_xvg,
)


def test_single_exponential_limit():
    # C(t) = (A/tau) exp(-t/tau); C(0) = A/tau.
    A = np.array([2.5])
    tau = np.array([4.0])
    c0 = A[0] / tau[0]
    kbt = 2.478
    k_eff = kbt / c0
    geff = gamma_eff_from_fit(A, tau, c0, kbt)
    gpos = gamma_pos_from_fit(A, tau, k_eff, kbt)
    assert np.isclose(geff, gpos, rtol=1e-12)


def test_flat_pmf_mfpt_is_monotonic():
    x = np.linspace(0.0, 1.0, 1000)
    U = np.zeros_like(x)
    gamma = np.ones_like(x) * 2.0
    tau_s, _ = compute_mfpt_profile(U, gamma, x, 2.478)
    assert np.all(np.diff(tau_s) >= -1e-20)
    assert tau_s[-1] > tau_s[0]


def test_npy_reader(tmp_path: Path):
    arr = np.column_stack([np.arange(10.0), np.linspace(0.1, 0.2, 10)])
    path = tmp_path / "test.npy"
    np.save(path, arr)
    got = parse_xvg(str(path))
    assert np.allclose(got, arr)


def test_format_list_normalizes_to_both(tmp_path):
    from memengine_md.config import engine_argv
    pmf = tmp_path / "pmf.xvg"
    pmf.write_text("0 0\n1 1\n")
    traj = tmp_path / "umb0.npy"
    np.save(traj, np.column_stack([np.arange(10.0), np.linspace(0, 1, 10)]))
    cfg = {
        "input": {"pmf": "pmf.xvg", "pullx": "umb*.npy"},
        "physics": {"temperature_K": 298.15, "dt_ps": 1.0},
        "friction": {"skip_solvent_force": True},
        "output": {"formats": ["svg", "png"]},
    }
    argv = engine_argv(cfg, tmp_path / "config.yaml")
    idx = argv.index("--fmt")
    assert argv[idx + 1] == "both"


def test_quick_plots_flag_is_forwarded(tmp_path):
    from memengine_md.config import engine_argv
    (tmp_path / "pmf.xvg").write_text("0 0\n1 1\n")
    np.save(tmp_path / "umb0.npy", np.column_stack([np.arange(10.0), np.linspace(0, 1, 10)]))
    cfg = {
        "input": {"pmf": "pmf.xvg", "pullx": "umb*.npy"},
        "physics": {"temperature_K": 298.15, "dt_ps": 1.0},
        "friction": {"skip_solvent_force": True},
        "analysis": {"quick_plots": True},
    }
    assert "--quick-plots" in engine_argv(cfg, tmp_path / "config.yaml")


def test_compare_disambiguates_duplicate_directory_names(tmp_path):
    import json
    from memengine_md.compare import compare_results

    payload = {
        "pmf": {"delta_U_kJ": 10.0},
        "mfpt": {
            "gamma_eff": {"tau_s": 1.0},
            "gamma_pos": {"tau_s": 2.0},
            "gamma_sol": {"tau_s": 3.0},
        },
    }
    dirs = []
    for parent in ("WT", "HSP90"):
        d = tmp_path / parent / "mfpt_pub5"
        d.mkdir(parents=True)
        (d / "mfpt_3m_results.json").write_text(json.dumps(payload))
        dirs.append(str(d))

    csv_path, _ = compare_results(dirs, str(tmp_path / "comparison"))
    text = csv_path.read_text()
    assert "WT/mfpt_pub5" in text
    assert "HSP90/mfpt_pub5" in text
