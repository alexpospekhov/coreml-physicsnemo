# Upstream Issue / PR #3 — `NVIDIA/physicsnemo`: `GroupNorm` Uses Biased Variance (`ddof=0`) in `.train()` vs. Unbiased Bessel Variance (`ddof=1`) in `.eval()`

- **Affected versions (verified locally):** `v2.1.1` (`7e08f49f0af9af547f5834abbdcb7c486e2a4f32`) and `v2.2.0` (`a078229716ce39d9d9273b23d54b073d3adb925e`)
- **File & lines:** `physicsnemo/nn/module/group_norm.py:241-258`
- **Severity:** Silent train/eval numerical discrepancy (~`0.1%–0.5%` on small spatial feature maps in `SongUNet`, `DhariwalUNet`, `CorrDiffRegressionUNet`, `StormCastUNet`, `TopoDiff`).

---

## GitHub Issue / PR Title
`fix(nn): use unbiased=False in GroupNorm eval branch to match torch.nn.functional.group_norm`

## Description

### Bug Summary
In `physicsnemo/nn/module/group_norm.py` (lines 241–258):
```python
if self.training:
    x = torch.nn.functional.group_norm(
        x, num_groups=self.num_groups, weight=weight, bias=bias, eps=self.eps
    )
else:
    x = rearrange(x, "b (g c) h w -> b g c h w", g=self.num_groups)
    mean = x.mean(dim=[2, 3, 4], keepdim=True)
    var = x.var(dim=[2, 3, 4], keepdim=True)  # <-- defaults to correction=1 (unbiased / Bessel)!
    x = (x - mean) * (var + self.eps).rsqrt()
```
`torch.nn.functional.group_norm` normalizes using the **biased** population variance (`ddof = 0`, dividing by `N = C_per_group * H * W`), whereas `Tensor.var(...)` in PyTorch defaults to `unbiased=True` (`correction=1`, dividing by `N - 1`). Consequently, switching a `GroupNorm` module between `.train()` and `.eval()` silently alters the normalized outputs on identical inputs—especially at deeper U-Net resolutions (e.g., `4×4` or `8×8` spatial maps).

### Minimal Reproducer (`repro_03_groupnorm.py`)
```python
import torch
from physicsnemo.nn.module.group_norm import GroupNorm

torch.manual_seed(0)
gn = GroupNorm(num_channels=32, num_groups=8, eps=1e-5)
x = torch.randn(1, 32, 4, 4)

gn.train()
y_train = gn(x)

gn.eval()
y_eval = gn(x)

print("max |y_train - y_eval| =", (y_train - y_eval).abs().max().item())
# Non-zero (~0.02–0.05) even though GroupNorm has no running statistics or dropout!
```

### Proposed Fix (`patch`)
```diff
--- a/physicsnemo/nn/module/group_norm.py
+++ b/physicsnemo/nn/module/group_norm.py
@@ -254,7 +254,7 @@ class GroupNorm(torch.nn.Module):
             x = rearrange(x, "b (g c) h w -> b g c h w", g=self.num_groups)
 
             mean = x.mean(dim=[2, 3, 4], keepdim=True)
-            var = x.var(dim=[2, 3, 4], keepdim=True)
+            var = x.var(dim=[2, 3, 4], unbiased=False, keepdim=True)
 
             x = (x - mean) * (var + self.eps).rsqrt()
             x = rearrange(x, "b g c h w -> b (g c) h w")
```
