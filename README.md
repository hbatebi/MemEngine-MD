# MemEngine-MD

**Predicting ligand residence times from restrained molecular dynamics.**

<p align="center">
  <img src="memengine-md-workflow.png" alt="MemEngine-MD workflow: restrained molecular dynamics, free-energy and friction profiles, and residence-time benchmarks" width="720">
</p>

*Workflow overview and residence-time benchmarks (Batebi, Tepper and Netz, manuscript Figure 1).*

MemEngine-MD is an installable command-line workflow for converting an
umbrella-sampling PMF and restrained coordinate trajectories into three
position-dependent friction descriptions and mean first-passage-time estimates:

- memory-renormalized effective friction, `gamma_eff`;
- position-autocorrelation friction, `gamma_pos`;
- solvent-force Green–Kubo friction, `gamma_sol`.

All three profiles are propagated through the same MFPT equation, so energetic
and dynamical assumptions can be compared on a common footing.

## Install

```bash
python -m pip install .
memengine-md --help
```

To build a wheel for redistribution:

```bash
python -m pip wheel --no-deps . -w dist
python -m pip install dist/memengine_md-0.1.1-py3-none-any.whl
```

## Five-minute check

```bash
memengine-md example run minimal
```

The bundled example is synthetic and intended only to verify installation.
It is copied to a writable directory in the current working directory before it runs; the installed package is never modified.

## YAML workflow

```bash
memengine-md validate config.yaml
memengine-md run config.yaml
```

The configuration must state either `physics.temperature_K` or
`physics.kbt_kj_mol`. The software never silently assumes a temperature.

## WT quick tutorial from the companion stride-100 archive

```bash
memengine-md data install-local 100.zip --dataset-name a2a-wt-quick
memengine-md example run a2a_zm241385_quick --workdir ./a2a_wt_quick
```

The separately deposited archive contains 26 windows spanning 800 ns, sampled every 2 ps after a
100-fold stride. It supports `gamma_eff`, `gamma_pos` and MFPT demonstration.
It does not retain the high-frequency information required for `gamma_sol`, so
the example disables solvent-force friction deliberately. Compact plotting mode
produces the PMF, friction, MFPT and summary-bar figures and skips the large
per-window supplementary grids.

The v0.1.1 wheel was tested end to end with this archive. The tutorial produced
`tau_eff = 260.254 s` and `tau_pos = 1141.771 s`; these reduced-data tutorial
values are not substitutes for the full-resolution publication results.

## Full paper-reproduction data

Do not commit full-resolution `*pullx*.npy` files to GitHub or package them in
the wheel. Deposit them separately and use this layout:

```text
~/.cache/memengine-md/datasets/a2a-zm241385-full/
  WT/pullx/*.npy
  T256A/pullx/*.npy
  E169Q/pullx/*.npy
  E169A/pullx/*.npy
```

The original 0.02-ps trajectories are required to reproduce all three friction
estimators, especially `gamma_sol`.

## Low-level command

Every original analysis option remains available:

```bash
memengine-md engine --pmf-bs bsResult.xvg --pullx 'umb*_pullx.npy' \
  --kbt 2.478 --dt 0.02 --k-umbrella 1000 --out results
```

## Outputs

A full run writes JSON and CSV summaries, spatial friction profiles, MFPT
profiles, PMF sensitivity envelopes, fit diagnostics and publication figures.
The PMF `mean ± standard deviation` propagation is labelled as a deterministic
sensitivity envelope rather than an independent confidence interval.

## Development

```bash
python -m pip install -e '.[dev]'
pytest
```

## Citation and data

The repository includes `CITATION.cff` and `.zenodo.json` metadata for GitHub/Zenodo archiving. After Zenodo assigns the release DOI, add that DOI to `CITATION.cff` and add the companion dataset DOI(s) to the dataset registry.

## Reproducibility scope

The installable software contains a synthetic end-to-end example. Publication-scale trajectory arrays are intentionally deposited separately because the solvent-force estimator requires the original high-frequency coordinate sampling. The repository therefore separates **software verification** (bundled example and unit tests) from **paper reproduction** (external full-resolution datasets). See `REPRODUCIBILITY.md` and `DATASET_LAYOUT.md`.
