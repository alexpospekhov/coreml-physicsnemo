# HEALPix U-Net reference controls

The controls use the pinned PhysicsNeMo 2.1.1 reference padding, a two-stage ConvNeXt encoder, average pooling, transposed-convolution upsampling and capped GELU activations. Each face has an 8 × 8 grid. The four configurations exercise a single prediction, a two-step autoregressive trajectory, a one-frame diagnostic from two input frames, and step-indexed external coupling fields.

The source returns absolute predictions in batch, face, time, channel, height, width order. The checks compare `output_only_last` with the final output window. For each control the oracle differentiates a scalar loss through the complete rollout and records every parameter gradient, the initial-field gradient and the gradients of any supplied constants, forcing and coupled inputs. The native client accepts the corresponding ConvNeXt configuration. Custom Hydra modules, recurrent decoder state and the separate HEALPixRecUNet class require their own qualification.

```sh
"$PY" Tools/healpix_unet_reference.py "$WORK/unet-cases"
cmp Fixtures/HEALPixUNet/manifest.json "$WORK/unet-cases/manifest.json"
"$PY" Tools/check_healpix_unet.py "$CLIENT" "$WORK/unet-cases" "$WORK/unet-results.json"
```
