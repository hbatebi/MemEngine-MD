from pathlib import Path
import numpy as np
import yaml

from memengine_md.validation import validate_config


def test_coarse_sampling_requires_solvent_skip(tmp_path: Path):
    t = np.arange(1000) * 2.0
    x = np.sin(np.arange(1000) / 100) * 0.01 + 0.5
    np.save(tmp_path / "umb0.npy", np.column_stack([t, x]))
    (tmp_path / "pmf.xvg").write_text("0 0\n1 10\n")
    cfg = {
        "input": {"pmf": "pmf.xvg", "pullx": "umb*.npy"},
        "physics": {"temperature_K": 298.15, "dt_ps": 2.0},
        "friction": {"skip_solvent_force": False},
    }
    report = validate_config(cfg, tmp_path / "config.yaml")
    assert any("too coarse" in e for e in report["errors"])
