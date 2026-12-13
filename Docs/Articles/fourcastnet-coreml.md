# A Fourier window behind a 46 K Core ML conversion error

A Core ML export of FourCastNet produced a global 2 m temperature field that differed from the original PyTorch forecast by **46.20 K RMSE at six hours**. All 148 trained parameter tensors matched the NVIDIA checkpoint after conversion to FP16. Restoring the frequency window used by the checkpoint reduced the same difference to **0.035 K** with the same weights and initial weather state.

## One forecast and two references

We started each implementation from ERA5 at 00:00 UTC on 1 January 2018. FourCastNet v1 takes 26 channels on a 720 × 1,440 latitude–longitude grid. Each backend produced a six-hour forecast, then used its own output to produce the twelve-hour forecast. Channel order, normalization, timestamps and the model’s latitude range were matched before running inference. The historical Core ML directory is named `FourCastNet-v2-AFNO`. Comparing its weights traced this particular package to the 75,280,128-parameter NVIDIA v1 checkpoint. [NVIDIA checkpoint and normalization](https://huggingface.co/nvidia/fourcastnet1/tree/c67a63995f6c8e0e557eb3d791f32f437e9b02d5) · [Evaluated Core ML snapshot](https://huggingface.co/alexpospekhov/coreml-physicsnemo/tree/5d8b3ad4f2af18e46a4dc46221eeb56ba2516e7b/models/climate/FourCastNet-v2-AFNO)

We compared each export with PyTorch to measure conversion error. Separately, we compared forecasts with ERA5 at the valid time to measure forecast error. The table reports 2 m air temperature in kelvin. Both metrics weight cells by the cosine of latitude.

| Forecast and reference | Metric | +6 h | +12 h |
|---|---|---:|---:|
| Preview Core ML vs. PyTorch | RMSE | 46.200 | 81.513 |
| Corrected Core ML vs. PyTorch | RMSE | 0.035 | 0.046 |
| Original PyTorch vs. ERA5 | MAE | 0.468 | 0.546 |
| Preview Core ML vs. ERA5 | MAE | 39.444 | 68.120 |
| Corrected Core ML vs. ERA5 | MAE | 0.470 | 0.548 |

## Where the forecasts diverged

We captured intermediate tensors in the first adaptive Fourier neural operator block. The real part of its first Fourier transform differed from PyTorch by about 0.00054 in relative L2 norm. At the output of the learned spectral filter, that difference reached **0.864**. Relative L2 here is the norm of the difference divided by the norm of the reference.

On the 90 × 180 patch grid, the original filter retained a window of **90 × 46** frequencies. The preview graph passed **46 × 23** to the filter. To isolate that choice, we applied the narrower window inside the original FP32 computation. Its filter output now agreed with the preview to **0.00052** relative L2. This experiment located a change in the computation even though all trained parameters had survived conversion. [PhysicsNeMo AFNO implementation](https://github.com/NVIDIA/physicsnemo/tree/7e08f49f0af9af547f5834abbdcb7c486e2a4f32/physicsnemo/models/afno)

We restored the full window across the twelve Core ML blocks, updating the slice and padding operations and their dependent tensor shapes. The weight file retained its SHA-256. We then reran both forecast steps from the original initialization and scored the corrected graph on the full model grid.

## Reproducing the score

For physical temperature fields, first put both implementations in kelvin on the same north-to-south grid. Subtract at matching cells before reducing over longitude and latitude. This NumPy calculation returns the conversion RMSE in the table.

```python
import numpy as np

def temperature_rmse(candidate, pytorch):
    a = np.asarray(candidate, dtype=np.float64)
    b = np.asarray(pytorch, dtype=np.float64)
    if a.shape != (720, 1440) or a.shape != b.shape:
        raise ValueError("Expected matching FourCastNet latitude–longitude grids")
    lat = 90.0 - 0.25 * np.arange(a.shape[0])
    row_mse = np.mean((a - b) ** 2, axis=1)
    return np.sqrt(np.average(row_mse, weights=np.cos(np.deg2rad(lat))))
```

For this initialization, restoring the window recovered close agreement with PyTorch at both forecast times. Forecast skill across seasons, extreme events and longer rollouts needs independent start dates. A conversion check can already catch this particular defect with one measured input, comparisons before and after the first spectral filter, and a forecast scored in physical units. [Earth2Studio FourCastNet input and output contract](https://github.com/NVIDIA/earth2studio/blob/f8af4030cfd43ec79bf4c0cf6c23463a87bfef97/earth2studio/models/px/fcn.py)
