# Pangu whole-network controls

Two CPU PyTorch controls run all sixteen transformer blocks with the same 13 upper-air levels and four surface channels as the published model. The first uses a 16 × 32 grid with static masks shared across two batch members. The second uses a 17 × 29 grid and separate masks per batch member. Both use initialized weights and an embedding width of eight.

The fixtures include the original packed input, both output tensors, input and parameter VJPs, patch embeddings, all four transformer stage outputs, the downsample and upsample outputs, and both recovery outputs. The reference asserts the exact channel order and checks how a shared mask's gradient sums across the batch. A second process reproduced all tensor-file hashes.

```sh
"$PY" Tools/pangu_reference.py "$WORK/pangu"
"$PY" Tools/check_pangu_client.py "$CLIENT" "$WORK/pangu" "$WORK/pangu-result.json"
```

The archived NVIDIA output comparison uses the original 192-channel, seed-zero setup. With the local torch 2.10.0 CPU runtime, 1,365 of 8,192 surface values and 1,502 of 133,120 upper-air values exceeded the upstream tolerances. The pinned upstream test helper skips its stored-output comparison below torch 2.12. This archive comparison is recorded separately from the matched-weight local PyTorch oracle. [Archived-output comparison](published-baseline.json)
