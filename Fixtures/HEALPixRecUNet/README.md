# HEALPix recurrent U-Net

The reference decoder attaches a ConvGRU to each resolution. The new memory is a gated mixture of the old hidden tensor and a tanh candidate. Its residual output feeds the next decoder layer. The overall model predicts an increment added to the input prognostic block. Forward calls begin with reset state.

Three initialized FP32 controls use kernel sizes one and three, zero to two history presteps, and different reset schedules. At a 6-hour step, the 12-hour reset case resets at integration indices 0 and 2. Each of its two decoder levels therefore runs six times during a four-step forecast. The manifest identifies all observed calls and hashes the hidden tensors. Forecasts, final-window selection, repeat calls from reset state, input VJPs and parameter VJPs are included.

```sh
"$PY" Tools/healpix_recunet_reference.py "$WORK/recunet"
cmp Fixtures/HEALPixRecUNet/manifest.json "$WORK/recunet/manifest.json"
"$PY" Tools/check_healpix_unet.py "$CLIENT" "$WORK/recunet" "$WORK/recunet-results.json"
```

The native path shares the existing ConvNeXt encoder and decoder with HEALPixUNet. Its recurrent configuration specifies the decoder GRU kernel size, warm-up count, step duration and reset period. The native CPU/GPU comparison requires a freshly built DLWPClient.
