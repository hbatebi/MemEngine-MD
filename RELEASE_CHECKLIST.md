# Release checklist

- [x] Version metadata agrees across `pyproject.toml`, `memengine_md.__version__`, `CITATION.cff` and `.zenodo.json`.
- [x] BSD-3-Clause license included.
- [x] GitHub/Zenodo citation metadata included.
- [x] Large production trajectories excluded from Git history and wheel.
- [x] Bundled minimal example included in wheel.
- [x] Unit tests and installed-wheel smoke test completed for the deposit candidate.
- [x] Publication-result comparison tested on A2A WT/T256A/E169Q/E169A, HSP90 and RNase S archived outputs.
- [ ] Add the Zenodo software DOI to `CITATION.cff` after the first archived release.
- [ ] Add companion dataset DOI(s) to `resources/datasets/registry.yaml` after data deposition.
