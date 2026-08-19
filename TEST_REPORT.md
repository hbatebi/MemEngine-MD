# MemEngine-MD 0.1.1 release-candidate test report

Tested on 19 August 2026 with Python 3.13.5 on Linux.

## Automated tests

- `pytest`: **7 passed**.
- Single-exponential limit: `gamma_eff == gamma_pos`.
- Flat-PMF MFPT monotonicity.
- `.npy` trajectory reader.
- Coarse-sampling validation for `gamma_sol`.
- YAML output-format normalization.
- Quick-plot flag forwarding.
- Duplicate result-directory names are disambiguated by `memengine-md compare`.

## Package and installed-wheel checks

- Source compiled successfully with `python -m compileall -q src tests`.
- Wheel built successfully from `pyproject.toml`.
- Wheel SHA-256: `d83661feb679708b5b87c175a5cfb85b4d2e981e11367c1203e9f0210cc31e6d`.
- Installed wheel reported `MemEngine-MD 0.1.1` and exposed the documented CLI.
- `memengine-md example run minimal` completed from the installed wheel in a writable work directory.
- The minimal smoke test exercised `gamma_eff`, `gamma_pos` and `gamma_sol` and wrote the expected JSON/CSV numerical outputs.
- `memengine-md validate` accepted the bundled minimal example with no errors or warnings and detected six windows, 0.02-ps sampling and 0.39998-ns trajectory duration.

## Archived publication-result readback

The `compare` command was tested against the archived output directories supplied for all six publication calculations. The stored effective-friction MFPTs were read back as:

| System | `tau_eff` (s) |
|---|---:|
| A2A WT | 274.737730441169 |
| A2A T256A | 14.085921556126722 |
| A2A E169Q | 2.7519486299428793 |
| A2A E169A | 0.33781609083480274 |
| N-HSP90 / compound 18 | 2169.4839016790247 |
| RNase S / S15 | 2258.5217811198795 |

These values reproduce the archived analysis outputs used for the manuscript tables and figures.

## External quick dataset

The companion stride-100 `100.zip` dataset is intentionally not bundled in the source archive. The repository records its expected SHA-256 and tutorial reference values in `RELEASE_MANIFEST.json` and the dataset registry. It was not re-run during this release-candidate audit because the companion archive was not part of the uploaded source package.

## Publication-scale reproduction

The GitHub/software release intentionally excludes the full-resolution production trajectory arrays. Reproducing the publication solvent-force analysis requires the separately deposited 0.02-ps trajectory data described in `DATASET_LAYOUT.md` and `REPRODUCIBILITY.md`.
