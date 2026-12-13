# Framework conformance references

Generate the small CPU controls with the pinned environment from v2.0 (Python 3.12, PhysicsNeMo 2.1.1, torch 2.10.0). Set `PY` to its interpreter. Both commands regenerate from source and check the committed bytes.

```sh
"$PY" Tools/fully_connected_reference.py --check
"$PY" Tools/primitive_reference.py --check
```

FullyConnected uses generated eight-row inputs, deterministic initialization and two Adam steps. Tensor objects carry shape, dtype and row-major data. PyTorch parameters keep their original names and linear weights use [output, input]. Input and parameter gradients are pre-update. The checkpoint stores both Adam moments and the counter per parameter, buffers, and generator state. Step two loads step one in a new process; its complete receipt must match uninterrupted execution exactly. Independent double-precision operations from the same initial tensors must satisfy the predeclared per-quantity comparison budgets before any Apple run. The manifest fingerprints the generator and reference payload.

Primitive controls specify dense affine output, a one-dimensional real-input FFT (complex values as real/imaginary pairs), two repeated-index reductions including edge aggregation, and the gradient of a cubic followed by another derivative. For the cubic the loss is the sum of first derivatives; for the other cases it is the sum of squared output elements. FP64 controls validate the FP32 tolerances. These are numerical engineering fixtures with synthetic inputs.
