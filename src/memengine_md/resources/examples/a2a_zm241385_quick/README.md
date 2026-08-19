# A2A-ZM241385 WT quick example

The configuration uses the full 26-window, 800-ns WT time span sampled every
2 ps. It supports PMF reconstruction input, gamma_eff, gamma_pos and MFPT.
The already-strided trajectories do not retain the high-frequency information
needed for gamma_sol, so the software disables that estimator deliberately.

Install the local data archive supplied with the project:

```bash
memengine-md data install-local 100.zip --dataset-name a2a-wt-quick
memengine-md validate config.yaml
memengine-md run config.yaml
```

For the full paper-reproduction analysis, use the original 0.02-ps trajectories
from the separate archived research dataset.

The tutorial uses compact plotting mode, which produces the PMF, friction, MFPT and summary-bar figures while skipping the large per-window supplementary grids.

The packaged tutorial uses a single worker for maximum portability. Increase `analysis.workers` for local performance testing.
