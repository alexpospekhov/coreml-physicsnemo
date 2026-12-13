# Pix2Pix and Pix2PixUnet on Apple Silicon

`Pix2PixNetwork` exposes the residual generator and the recursive two-dimensional U-Net. The residual configuration supports 1-D, 2-D and 3-D fields, reflection or replication at residual-block boundaries, and built-in zero padding. The first and last convolutions always use reflection padding as in the upstream implementation. Stride-two downsampling rounds odd spatial extents up. The decoder restores each downsampling stage and adds any extra upsampling stages.

U-Net skip blocks preserve the source implementation’s in-place leaky-ReLU semantics. The constructor supports batch, instance and identity normalization. Checkpoints retain affine parameters, counters, moving statistics and shared activation aliases. Deterministic training checks use a supplied binary dropout mask or repeat a native MLX seed. The external Pix2PixClient supports prediction, evaluation and training VJPs, seeded initialization and a checkpointed SGD step.

## Measured scope

Nine configurations were tested on CPU and GPU. The controls include noncubic volumes, odd image extents, no residual blocks, unequal counts of downsampling and upsampling layers, shared PReLU slopes, tracked affine instance normalization, dropout and exact checkpoint round-trips. Two SGD updates were executed in separate native processes for each generator on each device. The check compares predictions, input gradients, every named parameter gradient, moving statistics, and the output read from a saved NumPy file. [Configuration results](../../Docs/Compatibility/PIX2PIX_REGRESSION.json) · [Restart results](../../Docs/Compatibility/PIX2PIX_TRAINING.json)

For a trained case, the authors’ eight-level `facades_label2photo` generator contains 54,413,955 learned parameters. The conversion strictly loads the original generator dictionary into the pinned NVIDIA implementation. Evaluation mode is explicit. The normalized RGB input comes from the right half of each paired JPEG, with the original 256 × 256 pixel grid. The left half is the paired photograph. The report compares native and PyTorch outputs on test images 1, 53 and 101. It also reports unrounded mean absolute differences on a 0–255 RGB scale. A PyTorch control that preserves the pre-activation tensor on the skip produced the same final images for these three examples; the parent ReLU discards negative values from either skip. [Trained checkpoint, inputs and results](../../Docs/Compatibility/PIX2PIX_FACADES.json) · [Publisher test recipe](https://github.com/junyanz/pytorch-CycleGAN-and-pix2pix/blob/2a7afba2895d52556dd5dfe07e8555ef657ced6f/scripts/test_single.sh)

The residual 3-D generator was also tested on two Athena++ volumes from The Well. The test uses the published test trajectory, snapshots 20 and 80, and even coarse spatial extents for an exact 2× comparison. The four CPU/GPU predictions use initialized weights and measure conversion agreement. [Volume provenance and results](../../Docs/Compatibility/PIX2PIX_WELL.json)

## Reproduction

Set `PY` to the PhysicsNeMo 2.1.1 reference interpreter and `CLIENT` to the arm64 Pix2PixClient built from `Examples/Pix2PixClient`. Start from a fresh `WORK` directory.

```sh
mkdir -p "$WORK"
"$PY" Tools/pix2pix_reference.py reference "$WORK/controls"
"$PY" Tools/check_pix2pix_client.py "$CLIENT" "$WORK/controls" "$WORK/models.json"
"$PY" Tools/check_pix2pix_training.py "$CLIENT" "$WORK/controls" "$WORK/resume.json"
"$PY" Tools/pix2pix_facades.py "$WORK/facades" "$CLIENT" "$WORK/facades.json"
"$PY" Tools/pix2pix_well.py "$WORK/well-cubes" "$WORK/well-model" "$CLIENT" "$WORK/well.json"
```

The residual converter accepts `convert SOURCE.mdlus SHA256 DEST.safetensors`. For a bare U-Net generator state, supply `--netg-config Fixtures/Pix2Pix/facades-config.json` for the matching trained architecture. The source U-Net's Python normalization-layer class is not JSON-serializable in the generic PhysicsNeMo 2.1.1 archive writer. The bare state plus explicit configuration avoids that dependency. Distributed CUDA execution and arbitrary user-defined normalization modules have separate compatibility requirements. [Upstream notices](NOTICE.txt)
