# Fengwu whole-network controls

The six source groups are surface, geopotential, relative humidity, zonal wind, meridional wind and temperature. The controls execute the six separate encoders, shared three-dimensional fuser and six independent decoders. The fixtures preserve encoder skips, pre-fusion features and both the final tensors and their VJPs.

The aligned case uses a 16 × 32 grid, three pressure levels and one batch member. The padded case uses a 17 × 29 grid, five pressure levels and two batch members. Both use initialized weights and embedding dimension eight. Each reference includes gradients for all 1,392 named parameter tensors. The packed-input and six original field gradients are checked for exact channel agreement.

```sh
"$PY" Tools/fengwu_reference.py "$WORK/fengwu"
cmp Fixtures/Fengwu/manifest.json "$WORK/fengwu/manifest.json"
"$PY" Tools/check_pangu_client.py "$CLIENT" "$WORK/fengwu" "$WORK/fengwu-result.json" --family fengwu
"$PY" Tools/pangu_published_baseline.py "$UPSTREAM" "$WORK/published.json" --family fengwu
```

The final command reconstructs the original seed-zero 192-channel PyTorch test and compares all six outputs against NVIDIA’s stored 37-level, 32 × 32 tensors. [Published baseline comparison](published-baseline.json)
