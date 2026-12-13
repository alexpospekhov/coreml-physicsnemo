# SRResNet for three-dimensional fields

`SRResNet3D` accepts FP32 NCDHW tensors and stores convolution weights in the upstream OIDHW order. It transposes at the MLX convolution boundary. Each subpixel stage maps the three channel offsets to depth, height and width before the next convolution. `PixelShuffle3D` also exposes this operation independently.

The input block and first convolution of each residual block share the selected activation instance in NVIDIA's implementation. A PReLU slope or Stan coefficient at these sites has one trainable value and receives one summed gradient. Subpixel stages have their own PReLU slopes. Native checkpoints contain every original alias and reject inconsistent alias values on import. Batch normalization uses the population variance to normalize each training batch and the unbiased variance to update the saved running variance. A forward and its backward pass advance the running statistics once.

## Evidence

- Five models cover scale factors 2, 4 and 8, noncubic grids, varying channel counts and kernels, a shared PReLU, and models with and without residual blocks. Inference and training outputs, input gradients, parameter gradients, state updates and resumed inference were compared with original PyTorch. Ramps for standalone shuffle scales 1, 2 and 3 reproduce every voxel index exactly. [Regression results](../../Docs/Compatibility/SRRESNET_REGRESSION.json)
- Every default activation name in the pinned upstream registry is checked on CPU and GPU using points at branch boundaries. [Activation results](../../Docs/Compatibility/SRRESNET_ACTIVATIONS.json)
- The external client runs two SGD updates in separate processes on each device. It restores all parameters, shared coefficients, BatchNorm counters and running statistics, then evaluates the updated state. The checks also cover a zero-sized batch and inference with the default eight residual blocks and 8× scale. [Training and resume](../../Docs/Compatibility/SRRESNET_TRAINING.json)
- Two published Athena++ snapshots from The Well's 3-D turbulent radiative mixing layer use the test file with cooling parameter 1.0 and trajectory 0. Each high-resolution crop is 16 × 14 × 12 in x/y/z. A 2 × 2 × 2 average creates the coarse input. Density, pressure and three velocity components are standardized with the publisher’s statistics. The model produces three velocity channels. The conversion uses initialized weights, and the physical-domain MAEs include a trilinear interpolation baseline. [Source and measured results](../../Docs/Compatibility/SRRESNET_WELL.json) · [Publisher data](https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/tree/26fe3aa1ce19d374f1f83f1346650d0efba5046d)

## Reproduce

Build the arm64 SRResNetClient scheme from `Examples/SRResNetClient`. In the repository root set `PY` to the pinned PhysicsNeMo 2.1.1 and torch 2.10.0 interpreter, `CLIENT` to the resulting executable and `WORK` to a fresh directory.

```sh
mkdir -p "$WORK"
"$PY" Tools/srresnet_reference.py reference "$WORK/cases"
"$PY" Tools/check_srresnet_client.py "$CLIENT" "$WORK/cases" "$WORK/models.json"
"$PY" Tools/check_srresnet_training.py "$CLIENT" "$WORK/cases" "$WORK/training.json"
"$PY" Tools/check_srresnet_activations.py "$CLIENT" "$WORK/activations.json"
"$PY" Tools/srresnet_well.py "$WORK/well" "$CLIENT" "$WORK/volumes.json"
```

The last command reads selected ranges from the immutable test archive, records its publisher-provided LFS identity and hashes the extracted cases. The converter accepts `Tools/srresnet_reference.py convert SOURCE.mdlus SHA256 DEST.safetensors`. [Upstream attribution](NOTICE.txt)
