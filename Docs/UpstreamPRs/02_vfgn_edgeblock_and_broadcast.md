# Upstream Issue #2 — `NVIDIA/physicsnemo`: Positional Argument Mismatch in `VFGN` (`InteractionNet` → `EdgeBlock`) Silently Drops Receiver Node Features & `(N, N, D)` Target Broadcast

- **Affected versions (verified locally):** `v2.1.1` (`7e08f49f0af9af547f5834abbdcb7c486e2a4f32`) and `v2.2.0` (`a078229716ce39d9d9273b23d54b073d3adb925e`)
- **File & lines:** `physicsnemo/models/vfgn/graph_network_modules.py:229-237, 420-422, 1154, 1188-1190`
- **Severity:** Silent architectural corruption (receiver node features dropped across all message-passing steps) + silent tensor shape broadcasting bug in training target calculation.

---

## GitHub Issue Title
`bug(vfgn): InteractionNet passes aggr positionally to EdgeBlock, binding node_dim=0 to use_receiver_nodes=False (and target broadcast in VFGNLearnedSimulator.forward)`

## Description

### Bug 1 — `InteractionNet.__init__` silently disables `use_receiver_nodes` in `EdgeBlock`
In `physicsnemo/models/vfgn/graph_network_modules.py`, `EdgeBlock.__init__` (lines 229–237) has signature:
```python
def __init__(
    self,
    mlp_hidden_size,
    mlp_num_hidden_layers,
    latent_size,
    node_dim=0,
    use_receiver_nodes=True,
    use_sender_nodes=True,
):
```
Note that `EdgeBlock.__init__` does **not** accept an `aggr` argument. However, `InteractionNet.__init__` (lines 420–422) calls `EdgeBlock` positionally with `aggr`:
```python
self._edge_block = EdgeBlock(
    mlp_hidden_size, mlp_num_hidden_layers, latent_size, aggr, node_dim
)
```
As a result:
1. `aggr` (default `"add"`) is bound to `self.node_dim` (`self.node_dim == "add"`!).
2. `node_dim` (default `0`, falsy) is bound to `self.use_receiver_nodes` (`bool(self.use_receiver_nodes) == False`!).
3. Inside `EdgeBlock.forward` (line 260), `if self.use_receiver_nodes:` evaluates to `False`, so **receiver node features are silently omitted across all message-passing layers** (`MLPNet` receives `[edge_attr, sender_nodes]` of width `2 * latent_size` instead of `3 * latent_size`).

### Bug 2 — Accidental `(N, N, D)` target broadcast in `VFGNLearnedSimulator.forward`
In `VFGNLearnedSimulator.forward` (lines 1154 and 1184–1190):
```python
if next_positions.ndim != 2:
    raise ValueError(f"Expected next_positions to be 2D (N_nodes, D), got {tuple(next_positions.shape)}")
...
most_recent_noise = torch.unsqueeze(position_sequence_noise[:, -1], axis=1)  # (N, 1, D)
most_recent_noises = torch.tile(most_recent_noise, [1, predict_length, 1])  # (N, predict_length, D)
next_position_adjusted = next_positions + most_recent_noises                # (N, D) + (N, P, D) -> (N, N, D) when P=1!
```
Because PyTorch aligns shapes right-to-left, adding `(N, D)` and `(N, 1, D)` broadcasts to **`(N, N, D)`** instead of `(N, 1, D)` (and raises a `RuntimeError` when `predict_length > 1` and `predict_length != N`).

### Minimal Reproducer (`repro_02_vfgn.py`)
```python
import torch
from physicsnemo.models.vfgn.graph_network_modules import InteractionNet

net = InteractionNet(mlp_hidden_size=128, mlp_num_hidden_layers=2, latent_size=128)
print("EdgeBlock.node_dim =", repr(net._edge_block.node_dim))                # 'add' (bug!)
print("EdgeBlock.use_receiver_nodes =", repr(net._edge_block.use_receiver_nodes))  # 0 / False (bug!)
assert net._edge_block.node_dim == "add"
assert not net._edge_block.use_receiver_nodes

# Broadcast bug demonstration:
N, D = 16, 3
next_positions = torch.zeros(N, D)
most_recent_noises = torch.zeros(N, 1, D)
print("(N, D) + (N, 1, D) shape =", tuple((next_positions + most_recent_noises).shape))  # (16, 16, 3)!
```

### Suggested Fix & Checkpoint Compatibility Note
1. Pass keyword arguments in `InteractionNet.__init__`:
   ```python
   self._edge_block = EdgeBlock(
       mlp_hidden_size=mlp_hidden_size,
       mlp_num_hidden_layers=mlp_num_hidden_layers,
       latent_size=latent_size,
       node_dim=node_dim,
   )
   ```
   *(Note for maintainers: fixing this changes the `EdgeBlock` input MLP width from `2 * latent_size` to `3 * latent_size`, which would break older checkpoints trained under the buggy signature unless guarded by a legacy flag.)*
2. Unsqueeze `next_positions` (`next_positions.unsqueeze(1)`) or squeeze `most_recent_noises` consistently before line 1190.
