# Swift MPI process groups

Add this directory as a Swift package dependency and import `PhysicsNeMoDistributed`. The system-library target uses the `ompi` pkg-config entry from an existing Open MPI installation. Each rank enters `ProcessGroup.withWorld` on the MPI calling thread and runs collectives in the same order. The wrapper duplicates the communicator and returns MPI status failures to Swift. It finalizes MPI only when it initialized MPI for the call.

`splitCounts` implements the PhysicsNeMo 2.1.1 split rule. `gather` concatenates variable-length FP32 buffers in rank order. `sum` all-reduces equal-length buffers. `periodicHalo` exchanges one boundary value in either direction, skipping empty partitions. All ranks validate lengths collectively before a reduction, allowing recovery from mismatched lengths.

## Measured configuration

Run `python Tools/check_process_group.py /tmp/mpi-results.json` from the repository root with PyTorch, Swift and Open MPI available. The command starts three independent local ranks for each run. Each rank computes its shard of a periodic diffusion stencil; neighboring ranks exchange halo values for the forward and adjoint operators. A parameter-gradient reduction feeds three SGD updates with momentum. A fresh MPI job reloads the optimizer and parameter after the first update.

The measured topology is three processes on one arm64 Mac. Physical multi-Mac execution and loss of a rank or network connection require additional qualification.


## Distributed real FFT

For a single FP32 field of shape H × W, each rank passes its H × localWidth slab to `rfft2`. The returned interleaved complex values are represented as `SIMD2<Float>`, laid out in localHeight × (W/2+1) row-major order. The local row and column counts follow `splitCounts`. `irfft2` reverses that distribution and accepts the original height and width. Both directions use local mixed-radix transforms and a variable-size MPI all-to-all transpose. The default normalization is orthonormal; forward and backward normalization are also available.

Run `python Tools/check_distributed_fft.py /tmp/fft.json` for the three-rank CPU comparison. The 8 × 10, 7 × 9, 2 × 5 and 5 × 2 grids cover both parities and empty slabs. The reference uses PyTorch's real FFT and inverse FFT, including an independently modified half-spectrum for each inverse.

The `rfft2Backward` and `irfft2Backward` methods accept a `FourierGradientConvention`. The default `.physicsNeMo211` follows the pinned distributed module's custom backward formulas, including its use of the forward call's normalization. Specify `.euclidean` for the pullback of PyTorch's built-in real FFT. In that convention the backward transform exchanges forward and backward normalization and the inverse FFT pullback doubles the interior half-spectrum bins. DC and the even-width Nyquist bin retain unit weight.

The same three-rank check compares both conventions. For the PhysicsNeMo oracle, the original Python backward methods operate on the complete field with an identity transpose for one reference rank. The PyTorch oracle computes both derivatives with autograd. Swift executes the distributed transpose in every gradient run.

## Restoring a failed MPI job

For replicated state, all ranks call `saveCheckpoint(_:to:)` after a completed update. Rank zero atomically replaces the file and reports completion or its I/O error to all ranks. On restart, all ranks call `loadCheckpoint(_:from:)`. Only rank zero needs the file; the communicator broadcasts its bytes. Model shards or rank-specific state must first be assembled or saved separately. The checkpoint store must survive the failed job.

The local transport check starts from the committed first update, exits rank 1 during update 2 and checks that the MPI launcher terminates with status 73. It compares the checkpoint bytes before and after failure, launches a fresh three-rank job, and compares its final result with uninterrupted execution. Add `--tcp-loopback` to exercise the same failure path with Open MPI's TCP transport on lo0. Both configurations exercise process loss on a single host. Physical host and link failure remain separate acceptance cases.
