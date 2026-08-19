# Reproducibility

MemEngine-MD separates software verification from publication-scale data reproduction.

## 1. Verify the installation

```bash
python -m pip install .
memengine-md --version
memengine-md example run minimal
```

The bundled `minimal` example is synthetic. It exercises PMF input, all three friction estimators, MFPT integration and numerical-output generation without requiring external data.

## 2. Run the automated tests

```bash
python -m pip install -e '.[dev]'
pytest
```

The test suite checks the single-exponential limit, MFPT monotonicity for a flat PMF, NumPy trajectory input, YAML option normalization, quick-plot forwarding, coarse-sampling safeguards for solvent-force friction, and result-comparison labelling.

## 3. Quick A2A tutorial

The companion stride-100 `100.zip` archive is installed with:

```bash
memengine-md data install-local 100.zip --dataset-name a2a-wt-quick
memengine-md example run a2a_zm241385_quick --workdir ./a2a_wt_quick
```

This reduced dataset supports `gamma_eff` and `gamma_pos`. It deliberately disables `gamma_sol` because 2-ps sampling does not retain the high-frequency information needed for solvent-force reconstruction.

## 4. Reproduce publication analyses

Full reproduction requires the separately deposited original-resolution trajectory arrays. In particular, the solvent-force estimator requires the 0.02-ps coordinate sampling used in the publication analysis. See `DATASET_LAYOUT.md` for the expected directory structure.

Compact publication reference outputs for the A2A series and the two transfer systems are included under `examples/` for numerical provenance. Publication result directories can be compared with:

```bash
memengine-md compare RESULTS_DIR_1 RESULTS_DIR_2 --output comparison
```

## Numerical provenance

Each run writes JSON and CSV files containing the PMF, per-window friction estimates, continuous friction profiles, MFPT profiles and deterministic PMF-sensitivity propagation. These machine-readable outputs should be archived alongside publication figures.
