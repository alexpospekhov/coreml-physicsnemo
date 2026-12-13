### Bug Summary

In `physicsnemo/models/afno/distributed/afno.py` (`main`, `v2.2.0`, `v2.1.1`), `DistributedBlock.forward` assigns `scatter_shapes` only inside `if not self.input_is_matmul_parallel:` (lines 178–182), and later passes `shapes=scatter_shapes` to `gather_from_parallel_region` inside `if not self.output_is_matmul_parallel:` (lines 200–203):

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

When `DistributedAFNONet` constructs `depth >= 2` blocks, the final `DistributedBlock` has `input_is_matmul_parallel=True` and `output_is_matmul_parallel=False`, which unconditionally raises:

```text
UnboundLocalError: cannot access local variable 'scatter_shapes' where it is not associated with a value
```

### Minimal Reproducer

```python
import os
import torch
import torch.distributed as dist
from physicsnemo.distributed import DistributedManager
from physicsnemo.models.afno.distributed import DistributedAFNO

os.environ.update({
    "MASTER_ADDR": "127.0.0.1",
    "MASTER_PORT": "29511",
    "RANK": "0",
    "WORLD_SIZE": "1",
    "LOCAL_RANK": "0",
})
DistributedManager.initialize()
DistributedManager.create_process_subgroup("model_parallel", size=1)

model = DistributedAFNO(
    inp_shape=[8, 8],
    in_channels=4,
    out_channels=4,
    patch_size=2,
    embed_dim=8,
    depth=2,
    num_blocks=2,
    channel_parallel_inputs=False,
    channel_parallel_outputs=False,
)
_ = model(torch.randn(1, 4, 8, 8))  # Raises UnboundLocalError: scatter_shapes
```

### Proposed Fix

Store `self.dim = dim` in `DistributedBlock.__init__` and compute `scatter_shapes` before `gather_from_parallel_region` when `self.input_is_matmul_parallel` is `True`:

```diff
--- a/physicsnemo/models/afno/distributed/afno.py
+++ b/physicsnemo/models/afno/distributed/afno.py
@@ -143,6 +143,7 @@ class DistributedBlock(torch.nn.Module):
         # matmul parallelism
         self.input_is_matmul_parallel = input_is_matmul_parallel
         self.output_is_matmul_parallel = output_is_matmul_parallel
+        self.dim = dim
 
         # norm layer
         self.norm1 = norm_layer((h, w))
@@ -197,6 +198,10 @@ class DistributedBlock(torch.nn.Module):
 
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

Happy to open a DCO-signed PR with a unit test if this fix matches your preferred convention.
