# External data

Large `*_pullx.npy` files are not versioned in this repository or installed in
the Python wheel. Store full datasets in an external archive such as Zenodo.

Local A2A layout for manual use:

```
data/a2a_zm241385/
  WT/pullx/*.npy
  T256A/pullx/*.npy
  E169Q/pullx/*.npy
  E169A/pullx/*.npy
```

The default MemEngine-MD cache is `~/.cache/memengine-md/datasets/`.
