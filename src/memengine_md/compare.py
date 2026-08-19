from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def compare_results(result_dirs: list[str], output: str) -> tuple[Path, Path]:
    rows = []
    paths = [Path(item).expanduser().resolve() for item in result_dirs]
    base_labels = [p.parent.name if p.suffix == ".json" else p.name for p in paths]
    duplicate_labels = {label for label in base_labels if base_labels.count(label) > 1}

    for p, base_label in zip(paths, base_labels):
        json_path = p if p.suffix == ".json" else p / "mfpt_3m_results.json"
        if not json_path.exists():
            alt = p / "memengine_results.json"
            if alt.exists():
                json_path = alt
        with json_path.open(encoding="utf-8") as handle:
            data = json.load(handle)
        if base_label in duplicate_labels and not p.suffix:
            label = f"{p.parent.name}/{p.name}"
        else:
            label = base_label
        row = {
            "system": label,
            "barrier_kJ_mol": data["pmf"]["delta_U_kJ"],
            "tau_eff_s": data["mfpt"]["gamma_eff"]["tau_s"],
            "tau_pos_s": data["mfpt"]["gamma_pos"]["tau_s"],
            "tau_sol_s": data["mfpt"]["gamma_sol"]["tau_s"],
        }
        rows.append(row)

    out = Path(output).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / "comparison_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)

    fig_path = out / "comparison_mfpt.png"
    systems = [r["system"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for key, label, marker in [
        ("tau_eff_s", "Effective", "o"),
        ("tau_pos_s", "Position", "s"),
        ("tau_sol_s", "Solvent force", "^"),
    ]:
        vals = [r[key] for r in rows]
        ax.plot(systems, vals, marker=marker, linewidth=1.8, label=label)
    ax.set_yscale("log")
    ax.set_ylabel("MFPT or residence time (s)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    return csv_path, fig_path
