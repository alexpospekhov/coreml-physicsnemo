# How a 23 × 23 attention window changed a CorrDiff rollout

A Swift diffusion sampler reproduced all 8,847,360 values from a three-step Python rollout on Apple Silicon. Both programs called the same Core ML denoiser. When we ran the original NVIDIA checkpoint through PyTorch, the final residual field told a different story. The Core ML rollout had a relative L2 error of 75.74%. Restoring the model’s neighborhood attention reduced it to 3.91%.

## What the first comparison measured

CorrDiff generates fine-scale atmospheric residuals conditioned on a coarser atmospheric state. We took the 174,055,092-parameter COSMO-REA6 diffusion checkpoint and exercised the denoising stage in isolation. Our input had 45 residual channels and 59 conditioning channels on a 256 × 256 grid. We used fixed synthetic fields so both runners saw identical numbers. Three Euler steps advanced the noise level from 1 to 0.5, 0.25 and finally 0. At each step we saved every spatial value in every output channel. [NVIDIA checkpoint](https://huggingface.co/nvidia/corrdiff-cosmo-era5/blob/9e2e2388fc29e4a1aabc3d5869644c441d79af83/rea6/diffusion.mdlus)

The Swift and NVIDIA Python samplers agreed exactly when they called the same Core ML denoiser. That experiment checked how Swift transformed the denoised estimate into an update and carried the new state into the next step. An error inside the denoiser would affect both trajectories equally.

## One query at the center of the grid

A 2 × 2 patch embedding turns the input into a 128 × 128 token grid. In each of the 16 transformer blocks, a query attends to a 23 × 23 neighborhood: 529 possible keys. Near an edge, the window shifts inward to retain its full width. The Core ML export instead passed every query all 16,384 keys. Every one of the 28,311,552 query/key/value projection weights matched the checkpoint after FP16 conversion. The discrepancy lay in which projected values entered the softmax. [NATTEN neighborhood definition](https://github.com/SHI-Labs/NATTEN/blob/f99e01436e4e7e57952fd3cbc3512278ae194884/src/natten/backends/flex.py)

Here is an operator-level example you can run in plain Python. Give every query and key a value of zero, so the softmax is uniform over the allowed keys. Put a unit impulse at the top-left corner of the value grid. For the center query, the global operator leaks a small fraction of that impulse across the entire image.

```python
side, width = 128, 23
center = side // 2
start = min(max(center - width // 2, 0), side - width)
corner_is_visible = start <= 0 < start + width
print(float(corner_is_visible) / width**2)  # 0.0, local
print(1 / side**2)                         # 0.00006103515625, global
```

We replaced each global operation with masked attention over horizontal bands of queries, then concatenated the results in spatial order. Reading the masks back from the compiled model let us check every one of the 268,435,456 query/key pairs against NATTEN’s predicate. Window membership agreed for every pair.

## Putting the checkpoint back in the loop

For the second comparison, the reference ran the original weights in FP32 PyTorch on MPS. The checkpoint records PhysicsNeMo 2.2.0a0. We loaded it with the v2.2.0 release implementation. On Apple Silicon, the attention primitive used PyTorch scaled dot-product attention with the published NATTEN membership predicate. All three runners started with the same input and advanced their own state at each step. [NVIDIA model code](https://github.com/NVIDIA/physicsnemo/blob/a078229716ce39d9d9273b23d54b073d3adb925e/physicsnemo/nn/module/dit_layers.py)

| Euler step | Legacy MAE | Corrected MAE | Legacy relative L2 | Corrected relative L2 |
|---|---:|---:|---:|---:|
| 1 | 0.07807 | 0.00067 | 37.87% | 0.61% |
| 2 | 0.11863 | 0.00187 | 57.16% | 1.48% |
| 3 | 0.16242 | 0.00653 | 75.74% | 3.91% |

![Mean absolute difference from PyTorch at each Euler step for the legacy and corrected exports](corrdiff-trajectory.webp)

Each table row covers 2,949,120 values. MAE is in normalized model coordinates. Relative L2 divides the norm of the full error field by the norm of the corresponding PyTorch field. The corrected export reduced final MAE by a factor of 24.9. Its largest remaining pointwise difference was 0.4673, so the remaining discrepancy is worth examining even where the aggregate score is small.

These synthetic fields isolate conversion behavior. Assessing weather accuracy requires paired atmospheric inputs and high-resolution verification fields at the same valid time, with the channel transforms undone. The sampler comparison, neighborhood probe and independent checkpoint rollout each establish a different part of the result.
