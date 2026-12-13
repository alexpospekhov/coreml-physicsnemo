# Convolutional recurrent models

`ConvolutionalRecurrentNetwork` loads both PhysicsNeMo recurrent families. Its input is FP32 NCTHW or NCTDHW. One2ManyRNN encodes a single frame, starts the GRU from zeros and feeds its previous hidden state into each subsequent update. Seq2SeqRNN encodes every input frame, then starts the decoder recurrence with the last encoded input and the accumulated hidden state.

The residual encoder uses the original asymmetric SAME padding. The decoder crops each transposed convolution according to its input extent. For an odd latent extent the decoded size can differ from an exact spatial doubling. The final projection reads the last context grid. The earlier context projections and the final upsampling branch remain in the state dictionary, with no parameter gradient. The native pullback reports those names in `unusedParameters`. SGD leaves their tensor values unchanged. Shared activations and the final decoder-list aliases are checked before accepting a checkpoint.

## Evidence

Four NVIDIA regression checkpoints from the pinned repository and five additional configurations were exercised on CPU and GPU. All eighteen imported-state comparisons met the declared tolerances for forward output, input gradients and every connected parameter gradient. The tests also compare NPY output, exact checkpoint round-trip, zero-sized batches, new-process SGD resume and rejection of conflicting aliases. A separate check uses the four output tensors shipped with the NVIDIA tests. [Regression and resume measurements](../../Docs/Compatibility/CONVRNN_REGRESSION.json) · [Published output comparisons](../../Docs/Compatibility/CONVRNN_PUBLISHED.json)

There is a numerical qualification on the additional native-initialization test. In one 3-D Seq2SeqRNN state, a single candidate ReLU changed sign between PyTorch FP32 and FP64 at identical inputs and weights. On that state the raw FP32 parameter-gradient comparison exceeded tolerance on both Apple devices. The report retains the failing value, comparison with unmodified FP64 PyTorch, and two nearby bias settings where both strict FP32 comparisons passed. This distinction applies to the new native state and is independent of the four imported NVIDIA checkpoints.

For Gray–Scott, the public test archive supplies two eight-frame U/V crops from trajectories 0 and 1, starting at frames 5 and 17. All six model configurations were evaluated on both crops and devices. Two-dimensional cases use a stated plane of the same crop. Four configurations use the NVIDIA test checkpoints; two use initialized two-channel volumetric models. The receipt contains the simulation reference, persistence and port comparisons by channel and forecast step. This experiment measures numerical agreement and reports the forecast errors of those specific weights. [Gray–Scott results](../../Docs/Compatibility/CONVRNN_GRAYSCOTT.json) · [Publisher data](https://doi.org/10.5281/zenodo.5148524)

## Reproduction

Build the arm64 `ConvRNNClient` scheme under `Examples/ConvRNNClient`. Set `PY` to the pinned PhysicsNeMo 2.1.1 and torch 2.10.0 interpreter, `UPSTREAM` to the original checkout at `7e08f49f0af9af547f5834abbdcb7c486e2a4f32`, `CLIENT` to the executable, and `WORK` to a fresh directory.

```sh
mkdir -p "$WORK"
"$PY" Tools/convrnn_reference.py reference "$UPSTREAM" "$WORK/controls"
"$PY" Tools/check_convrnn_client.py "$CLIENT" "$WORK/controls" "$WORK/comparisons.json"
"$PY" Tools/check_convrnn_published.py "$CLIENT" "$UPSTREAM" "$WORK/published.json"
"$PY" Tools/convrnn_grayscott.py "$WORK/data" "$WORK/models" "$UPSTREAM" "$CLIENT" "$WORK/grayscott.json"
```

The converter verifies the source file SHA-256 and loads the original state strictly. The historical checkpoints contain empty device-marker tensors which the pinned upstream loader also handles. The four checkpoint files and four stored output files correspond to different upstream test cases and are checked separately.
