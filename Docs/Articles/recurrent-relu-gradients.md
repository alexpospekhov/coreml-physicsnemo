# A recurrent forecast can agree while one ReLU changes its gradient

On a three-dimensional Seq2SeqRNN control, the maximum difference between a Swift prediction and the original PyTorch FP32 prediction was under 1e-7. One parameter gradient differed by **6.55e-4**. This happened with the same weights, input sequence and scalar loss. We kept the failed FP32 comparison and traced it to one candidate activation on the sixth recurrent update.

## Start with the original computation

We ported the single-frame One2ManyRNN and sequence-input Seq2SeqRNN from NVIDIA PhysicsNeMo 2.1.1 to MLX Swift. For the latter model, three input frames produce three encoder GRU updates. The first decoder update takes the last encoded input along with the accumulated hidden state. Subsequent decoder updates feed the preceding hidden state back as input. Each candidate goes through ReLU before mixing with the old state. [Pinned Seq2SeqRNN implementation](https://github.com/NVIDIA/physicsnemo/blob/7e08f49f0af9af547f5834abbdcb7c486e2a4f32/physicsnemo/models/rnn/rnn_seq2seq.py) · [Convolutional GRU implementation](https://github.com/NVIDIA/physicsnemo/blob/7e08f49f0af9af547f5834abbdcb7c486e2a4f32/physicsnemo/nn/module/conv_layers.py)

We checked four NVIDIA regression checkpoints and five additional configurations on two devices. All 18 imported-state comparisons met our elementwise tolerances for predictions and gradients. We then initialized weights in Swift, loaded those exact tensors back into PyTorch, and compared again. On one three-dimensional configuration, the native-initialized gradient fell outside the FP32 tolerance on both CPU and GPU.

## A small reproducible example

The sum below is positive in exact arithmetic. In FP32, adding the small term to one rounds it away before the subtraction. PyTorch returns a zero derivative for ReLU at zero.

```python
import torch

def probe(dtype):
    x = torch.tensor([1.0, 2.0**-25, -1.0], dtype=dtype, requires_grad=True)
    z = (x[0] + x[1]) + x[2]
    z.relu().backward()
    return z.item(), x.grad[1].item()

assert probe(torch.float32) == (0.0, 0.0)
assert probe(torch.float64) == (2.0**-25, 1.0)
```

The model example has thousands of interacting values. We recorded the input to the candidate ReLU on each update, then repeated the untouched PyTorch model in FP64 using the same FP32 weights promoted to double. Exactly one coordinate changed sign. Its FP32 input was **−1.80546e-8** and its FP64 input was **+9.00019e-9**. The affected tensor coordinate was batch 1, channel 6, depth 2, height 1, width 0, using zero-based indices.

## Check both sides of the threshold

We held the native GPU model and the PyTorch model to the same tolerances throughout. For each bias setting in the table, both implementations received the same weights and data. The error column is the maximum absolute difference over all connected parameter gradients. Values are rounded for display.

| Change to channel 6 candidate bias | PyTorch FP32 ReLU input | Max Swift GPU vs. PyTorch FP32 gradient difference |
|---:|---:|---:|
| −1.0e-4 | −1.03128e-4 | 5.96e-8 |
| 0 | −1.80546e-8 | 6.55e-4 |
| +1.0e-4 | +1.03135e-4 | 5.96e-8 |

Both displaced cases passed the original FP32 checks. At the original bias, the native GPU gradients agreed with the unmodified FP64 PyTorch gradients to **3.35e-8** after casting the reference gradients to FP32. The original FP32-to-FP32 discrepancy remains a measured limitation of this initialization. Changing the tolerance globally would hide that difference in every other test as well.

This was an implementation experiment with initialized weights. Separately, all four published NVIDIA recurrent output tensors were reproduced on CPU and GPU, and 24 predictions on cropped Gray–Scott test sequences matched the corresponding PyTorch runs. The transportable evidence is the combination of the failing coordinate, the two precision traces, and the same gradient check on either side of the threshold. [NVIDIA regression fixtures](https://github.com/NVIDIA/physicsnemo/tree/7e08f49f0af9af547f5834abbdcb7c486e2a4f32/test/models/rnn/data) · [Gray–Scott data](https://doi.org/10.5281/zenodo.5148524)
