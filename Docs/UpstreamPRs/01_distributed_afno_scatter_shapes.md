# Upstream Issue / PR #1 — `NVIDIA/physicsnemo`: `UnboundLocalError` on `scatter_shapes` in `DistributedBlock.forward` (`DistributedAFNO`)

- **Affected versions (verified locally):** `v2.1.1` (`7e08f49f0af9af547f5834abbdcb7c486e2a4f32`) and `v2.2.0` (`a078229716ce39d9d9273b23d54b073d3adb925e`)
- **File & lines:** `physicsnemo/models/afno/distributed/afno.py:178-203`
- **Severity:** Unconditional runtime crash (`UnboundLocalError`) whenever a `DistributedBlock` has `input_is_matmul_parallel=True` and `output_is_matmul_parallel=False` (the final block of every multi-block `DistributedAFNONet`).

---

## GitHub Issue / PR Title
`fix(distributed_afno): compute scatter_shapes before gather_from_parallel_region when input_is_matmul_parallel=True`

## Description

### Bug Summary
In `physicsnemo/models/afno/distributed/afno.py`, `DistributedBlock.forward` computes `scatter_shapes` only inside `if not self.input_is_matmul_parallel:` (lines 178–182), and later passes `shapes=scatter_shapes` to `gather_from_parallel_region` inside `if not self.output_is_matmul_parallel:` (lines 200–203):

```python
if not self.input_is_matmul_parallel:
    scatter_shapes = compute_split_shapes(
        x.shape[1], DistributedManager().group_size("model_parallel")
    )
    x = scatter_to_parallel_region(x, dim=1, group="model_parallel")
...
if not self.output_is_matmul_parallel:
    x = gather_from_parallel_region(
        x, dim=1, shapes=scatter_shapes, group="model_parallel"
    )
```

When `DistributedAFNONet` constructs a stack of `depth >= 2` blocks, intermediate blocks set `input_is_matmul_parallel=True, output_is_matmul_parallel=True`, and the **final block** sets `input_is_matmul_parallel=True, output_is_matmul_parallel=False`. Executing the final block immediately raises:
```text
UnboundLocalError: cannot access local variable 'scatter_shapes' where it is not associated with a value
```

### Minimal Reproducer (`repro_01_distributed_afno.py`)
```python
import os
import torch
import torch.distributed as dist
from physicsnemo.distributed import DistributedManager
from physicsnemo.models.afno.distributed import DistributedAFNO

os.environ.update({"MASTER_ADDR": "127.0.0.1", "MASTER_PORT": "29511", "RANK": "0", "WORLD_SIZE": "1", "LOCAL_RANK": "0"})
dist.init_process_group(backend="gloo", rank=0, world_size=1)
DistributedManager.initialize()
DistributedManager.create_process_subgroup("model_parallel", size=1)

model = DistributedAFNO(
    inp_shape=[8, 8], in_channels=4, out_channels=4,
    patch_size=2, embed_dim=8, depth=2, num_blocks=2,
    channel_parallel_inputs=False, channel_parallel_outputs=False,
)
x = torch.randn(1, 4, 8, 8)
_ = model(x)  # Raises UnboundLocalError: scatter_shapes
```

### Proposed Fix (`patch`)
```diff
--- a/physicsnemo/models/afno/distributed/afno.py
+++ b/physicsnemo/models/afno/distributed/afno.py
@@ -197,6 +197,10 @@ class DistributedBlock(torch.nn.Module):
 
         # Gather output if not model parallel
         if not self.output_is_matmul_parallel:
+            if self.input_is_matmul_parallel:
+                scatter_shapes = compute_split_shapes(
+                    self.dim, DistributedManager().group_size("model_parallel")
+                )
             x = gather_from_parallel_region(
                 x, dim=1, shapes=scatter_shapes, group="model_parallel"
             )
```
*(Note: where `self.dim` is the full unsharded channel dimension stored in `DistributedBlock.__init__`, or `x.shape[1] * group_size` when evenly divisible.)*

### Discovery Context
Discovered during full forward + VJP parity verification while porting all 32 PhysicsNeMo 2.1.1 architectures to native Swift + MLX on Apple Silicon.
