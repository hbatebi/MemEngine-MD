# A2A-ZM241385 publication reference outputs

`reference_outputs/` contains compact machine-readable outputs from the four A2A publication calculations (WT, T256A, E169Q and E169A). These files are included for numerical provenance and result-comparison tests; they are not substitutes for the full-resolution trajectory datasets.

`project.yaml` is a batch template. The listed `WT.yaml`, `T256A.yaml`, `E169Q.yaml` and `E169A.yaml` files are intentionally not bundled because publication-scale runs require the separately deposited full-resolution trajectories and system-specific paths. Create those YAML files locally after installing the companion dataset, then run:

```bash
memengine-md batch project.yaml
```
