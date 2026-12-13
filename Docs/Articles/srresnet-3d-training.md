# Porting a 3-D super-resolution network with a restartable training state

A 3-D super-resolution model can produce a plausible volume even if its depth and width offsets are swapped. A matching forward pass can also hide a checkpoint error that appears only after training resumes. We ran three small experiments while porting NVIDIA PhysicsNeMo 2.1.1 SRResNet from PyTorch to Swift and MLX on Apple Silicon.

## Give every voxel an address

SRResNet doubles each spatial axis by producing eight features for every output channel. The shuffle reads those features as depth, height and width offsets in that order. For output channel `c`, the source channel is `8*c + 4*dz + 2*dy + dx`. An input with a single spatial site makes the mapping visible.

```python
import torch
from physicsnemo.models.srrn.super_res_net import PixelShuffle3d

x = torch.arange(8, dtype=torch.float32).reshape(1, 8, 1, 1, 1)
y = PixelShuffle3d(2)(x)
assert y.shape == (1, 1, 2, 2, 2)
assert y[0, 0, 0].tolist() == [[0, 1], [2, 3]]
assert y[0, 0, 1].tolist() == [[4, 5], [6, 7]]
```

We extended the ramp to two batches, two output channels and a noncubic input. The standalone Swift shuffle reproduced every value on CPU and GPU at factors 1, 2 and 3. The full SRResNet builds its supported factors 2, 4 and 8 by chaining doubling stages. [Pinned model and shuffle implementation](https://github.com/NVIDIA/physicsnemo/blob/7e08f49f0af9af547f5834abbdcb7c486e2a4f32/physicsnemo/models/srrn/super_res_net.py)

## Preserve shared weights and running statistics

The upstream model passes one activation instance to its input block and the first convolution of each residual block. With PReLU, these sites share a learned negative slope. PyTorch lists several paths to it in the state dictionary, while its optimizer sees one parameter. Each subpixel block creates its own PReLU. Assigning a separate slope to every path would allow the first optimization step to change the network. Our Swift model sums gradients into the canonical slope and checks that its aliases agree when loading a checkpoint.

BatchNorm3d also needs two different variance calculations. Consider one channel containing values 0 and 2. Its mean is 1. Its population variance is 1, and its unbiased sample variance is 2. PyTorch uses the population variance to normalize this batch. With momentum 0.1 and an initial running variance of 1, the saved running variance becomes **1.1**. The batch counter advances once even when the backward pass recomputes the forward expression. [PyTorch BatchNorm3d](https://github.com/pytorch/pytorch/blob/v2.10.0/torch/nn/modules/batchnorm.py)

## Restart the second step in a new process

We initialized a two-residual-block model with 2 input channels, 3 output channels, 4 latent channels and a 2× scale. Its input was a batch of two 3 × 4 × 5 volumes. Two PyTorch warm-up batches populated the running statistics before the export. Swift and PyTorch then applied SGD with a learning rate of 0.002, using the same scalar loss formed by summing the product of the output and a fixed cotangent. For the second update we changed the input and cotangent and launched a fresh Swift process from the saved checkpoint.

| Device | SGD step | Max weight difference | Max running-stat difference | Max reloaded prediction difference |
|---|---:|---:|---:|---:|
| CPU | 1 | 7.45e-09 | 7.45e-09 | 2.38e-07 |
| CPU | 2 | 1.49e-08 | 5.96e-08 | 1.49e-07 |
| GPU | 1 | 7.45e-09 | 5.59e-09 | 2.38e-07 |
| GPU | 2 | 7.45e-09 | 5.96e-08 | 1.94e-07 |

Each entry is a maximum absolute difference from the original FP32 implementation. The batch counters matched exactly. A malformed update with the wrong cotangent shape left the last valid checkpoint byte-for-byte intact.

## Try a volume with physical structure

We also used two test snapshots from The Well’s three-dimensional turbulent radiative mixing layer, simulated with Athena++. We selected trajectory 0 in the `tcool_1.00` file at steps 20 and 80. Each crop contained 16 × 14 × 12 cells along x, y and z. Averages over 2 × 2 × 2 blocks produced coarse inputs containing density, pressure and three velocity components. We used the publisher’s normalization statistics and arranged the data as `[batch, channels, z, y, x]`. [Pinned simulation data and attribution](https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/tree/26fe3aa1ce19d374f1f83f1346650d0efba5046d)

The largest difference between the Swift and PyTorch normalized outputs on those cubes was **4.18e-7 or less**. Both implementations used the same initialized weights. Trilinear interpolation had lower mean absolute error against the simulated velocity on all three components in both snapshots. The checkpoint comparison establishes numerical agreement, while the interpolation comparison measures reconstruction quality. A scientific claim about super-resolution skill would require trained weights and evaluation on additional held-out volumes.
