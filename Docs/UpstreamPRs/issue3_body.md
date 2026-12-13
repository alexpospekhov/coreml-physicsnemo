### Bug Summary

In `physicsnemo/nn/module/group_norm.py` (`main`, `v2.2.0`, `v2.1.1`), `GroupNorm.forward` uses `torch.nn.functional.group_norm` (biased population variance, `ddof=0`) when `self.training` is `True`, but falls back to `x.var(..., keepdim=True)` (which defaults to Bessel's unbiased correction `correction=1` / `ddof=1`) in the `else` (`.eval()`) branch—affecting both the 3D (line 146 on `main`) and 2D (line 341 on `main`, line 257 on `v2.1.1`/`v2.2.0`) eval paths:

```python
if self.training:
    x = torch.nn.functional.group_norm(
        x, num_groups=self.num_groups, weight=weight, bias=bias, eps=self.eps
    )
else:
    x = rearrange(x, "b (g c) h w -> b g c h w", g=self.num_groups)
    mean = x.mean(dim=[2, 3, 4], keepdim=True)
    var = x.var(dim=[2, 3, 4], keepdim=True)  # defaults to unbiased=True (ddof=1)!
```

Because `GroupNorm` has no running statistics or dropout, `.train()` and `.eval()` should produce identical outputs on identical inputs. Currently, switching modes causes a silent numerical shift (e.g. `max |y_train - y_eval| = 0.0264` on a `4×4` spatial map in `SongUNet` / `DhariwalUNet` / `StormCastUNet`).

### Minimal Reproducer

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

print("max |y_train - y_eval| =", (y_train - y_eval).abs().max().item())  # ~0.026388
```

### Proposed Fix

Pass `unbiased=False` (or `correction=0`) to `x.var(...)` in both the 2D and 3D `.eval()` branches of `physicsnemo/nn/module/group_norm.py`. Happy to open a DCO-signed PR with a train/eval equivalence unit test!
