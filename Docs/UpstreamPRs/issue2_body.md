### Bug 1 — `InteractionNet.__init__` silently disables `use_receiver_nodes` in `EdgeBlock`

In `physicsnemo/models/vfgn/graph_network_modules.py` (`main`, `v2.2.0`, `v2.1.1`), `EdgeBlock.__init__` (lines 229–237) has signature:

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

`EdgeBlock.__init__` does **not** take an `aggr` parameter. However, `InteractionNet.__init__` (lines 420–422) passes `aggr` positionally:

```python
self._edge_block = EdgeBlock(
    mlp_hidden_size, mlp_num_hidden_layers, latent_size, aggr, node_dim
)
```

As a result:
1. `self.node_dim` is bound to `"add"` (the `aggr` string).
2. `self.use_receiver_nodes` is bound to `0` (`False`), so inside `EdgeBlock.forward`, `if self.use_receiver_nodes:` evaluates to `False` and **receiver node features are silently omitted across all message-passing steps** (edge MLP receives `2 * latent_size` instead of `3 * latent_size`).

### Bug 2 — Accidental `(N, N, D)` target broadcast in `VFGNLearnedSimulator.forward`

At lines 1154 and 1188–1190:
```python
if next_positions.ndim != 2:
    raise ValueError(f"Expected next_positions to be 2D (N_nodes, D), got {tuple(next_positions.shape)}")
...
most_recent_noises = torch.tile(most_recent_noise, [1, predict_length, 1])  # (N, predict_length, D)
next_position_adjusted = next_positions + most_recent_noises                # (N, D) + (N, 1, D) -> (N, N, D)!
```
Because PyTorch broadcasts right-to-left, adding `(N, D)` and `(N, 1, D)` silently broadcasts `next_position_adjusted` to `(N, N, D)` (and raises a `RuntimeError` when `predict_length > 1` and `predict_length != N`).

### Minimal Reproducer

```python
import torch
from physicsnemo.models.vfgn.graph_network_modules import InteractionNet

net = InteractionNet(mlp_hidden_size=128, mlp_num_hidden_layers=2, latent_size=128)
print("EdgeBlock.node_dim =", repr(net._edge_block.node_dim))                # 'add'
print("EdgeBlock.use_receiver_nodes =", repr(net._edge_block.use_receiver_nodes))  # 0 (False!)
assert net._edge_block.node_dim == "add"
assert not net._edge_block.use_receiver_nodes

N, D = 16, 3
print("(N, D) + (N, 1, D) ->", tuple((torch.zeros(N, D) + torch.zeros(N, 1, D)).shape))  # (16, 16, 3)
```

### Question on Checkpoint Compatibility
Fixing `InteractionNet.__init__` to pass keyword arguments (`node_dim=node_dim`) changes the `EdgeBlock` MLP input width from `2 * latent_size` to `3 * latent_size`. Would you prefer a direct fix or a compatibility flag for legacy checkpoints? Happy to submit a DCO-signed PR once you confirm!
