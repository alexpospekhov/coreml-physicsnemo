# DLWP on a cubed sphere

The six faces use shared weights within the equatorial and polar groups. The reference padding rotates neighbors at the equator-to-pole boundaries and extends edge strips into corners. The sixth face is flipped horizontally before its polar convolution and flipped back afterwards. The halo fixture uses a distinct integer for every source pixel, so each expected address is observable.

## Reproducing the reference

With PhysicsNeMo 2.1.1, torch 2.10.0 and the pinned source checkout:

```sh
"$PY" Tools/dlwp_reference.py reference "$WORK/controls"
cmp Fixtures/DLWP/manifest.json "$WORK/controls/manifest.json"
"$PY" Tools/dlwp_ngc.py "$WORK/ngc" "$WORK/original.json"
```

The first command checks four FP32 configurations and generates six exact halo maps. The second reference workflow obtains the NVIDIA NGC v0.2 package, checks its archive digest and verifies the converted state against all original tensors. The trained model has 2,678,940 parameters. Its input contains two seven-channel weather states, solar forcing and two static fields on six 64 × 64 faces. The solar times reproduce the supplied batch-one inference wrapper. Its two output times are evaluated separately.

The published initial condition ends at 2018-01-02 00:00 UTC. The final 2 m temperature input matched the independent NCAR ERA5 analysis exactly on the evaluated 720 × 1,440 grid. At +6 h the original model's area-weighted MAE was 1.710 K and persistence was 1.263 K. At +12 h the corresponding values were 1.646 K and 1.810 K. Passing the unchanged initial field through both remaps introduced 0.531 K MAE. These figures concern one forecast initialization. The PyTorch-only reference report contains the exact input, statistics and checkpoint identifiers. [NGC package](https://catalog.ngc.nvidia.com/orgs/nvidia/modulus/models/modulus_dlwp_cubesphere)
