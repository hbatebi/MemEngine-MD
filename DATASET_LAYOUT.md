# Dataset layout

Large trajectory arrays are deliberately separate from the installable package.

## Quick WT tutorial

Use the separately deposited `100.zip` companion archive:

```bash
memengine-md data install-local 100.zip --dataset-name a2a-wt-quick
```

It is installed at:

```text
~/.cache/memengine-md/datasets/a2a-wt-quick/
```

## Full paper-reproduction dataset

Place the original-resolution arrays in a separate Zenodo dataset using:

```text
A2A_ZM241385_full/
├── WT/
│   ├── pmf/profile.xvg
│   ├── pmf/bsResult.xvg
│   └── pullx/*pullx*.npy
├── T256A/
│   ├── pmf/
│   └── pullx/*pullx*.npy
├── E169Q/
│   ├── pmf/
│   └── pullx/*pullx*.npy
└── E169A/
    ├── pmf/
    └── pullx/*pullx*.npy
```

Do not place these arrays inside `src/`, the Python wheel or the GitHub history.
The full 0.02-ps sampling is required for the solvent-force estimator.
