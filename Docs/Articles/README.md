# Hugging Face Community Articles

Each Markdown file is a standalone article for the Hub editor. Each includes its headline, measured results, runnable Python example, limitations and public source links. Its tables remain readable when published as plain Markdown. The optional figures have English labels.

| Article | Optional figure | Suggested caption |
|---|---|---|
| `physicsnemo-apple-silicon-full-port.md` | *(tables & code)* | Capstone report covering 32/32 native Swift MLX architectures, 26/26 Core AI `.aimodel` checkpoints, 4 upstream PhysicsNeMo 2.1.1 defects, and 7-family M3 Max `xctrace` hardware traces. |
| `transolver-cfd.md` | `transolver-pressure.webp` | DrivAerML run_197. CFD gauge pressure, the Core ML prediction and their pointwise absolute difference on the same 1,024 sampled surface cells. |
| `fourcastnet-coreml.md` | `fourcastnet-temperature.webp` | Six-hour FourCastNet temperature forecasts initialized on 1 January 2018. Both maps show the absolute difference from the same PyTorch forecast, on one scale. |
| `srresnet-3d-training.md` | `srresnet-shuffle.webp` | Eight input channels at one spatial site become two 2 × 2 slices at consecutive depth offsets. |
| `recurrent-relu-gradients.md` | `recurrent-relu.webp` | Maximum parameter-gradient differences at three recurrent candidate bias settings. All comparisons use the same inputs and fixed loss cotangent. |
| `corrdiff-neighborhood.md` | `corrdiff-trajectory.webp` | Mean absolute error against the original COSMO-REA6 checkpoint at each of three Euler steps, in normalized residual coordinates. |

## Evidence

Run `python3 verify.py` from this directory to recompute all four pressure rows, the surface pressure percentile, the ten temperature scores, the four SGD checkpoint rows and the three recurrent gradient controls. The pressure CSV retains each original site ID within its case and domain. The weather CSV contains the mean absolute difference and mean squared difference across all 1,440 longitudes of each latitude. It supports recalculation of the area-weighted global scores.

- **DrivAerML** by N. Ashton and coauthors, licensed under CC BY-SA 4.0. The pressure table and vehicle figure derive from the original geometry and flow fields sampled at the recorded sites, with pressure decoded in pascals and model outputs added. Those derived materials retain CC BY-SA 4.0. [Source dataset](https://huggingface.co/datasets/neashton/drivaerml/tree/5d448b209bf654503c64ce7261c34fa125f46392) · [License](https://creativecommons.org/licenses/by-sa/4.0/)
- **FourCastNet v1** by NVIDIA. The weather measurements use ECMWF ERA5 reanalysis distributed by NSF NCAR. The weather file contains derived forecast comparisons at two lead times. [Source checkpoint](https://huggingface.co/nvidia/fourcastnet1/tree/c67a63995f6c8e0e557eb3d791f32f437e9b02d5) · [ERA5 data at NSF NCAR](https://gdex.ucar.edu/datasets/d633000/)

The SRResNet CSV contains the checkpoint, running-statistic and reloaded-output differences measured after each separately executed training step. The test-cube source and selection are identified in the article. [Pinned Athena++ dataset](https://huggingface.co/datasets/polymathic-ai/turbulent_radiative_layer_3D/tree/26fe3aa1ce19d374f1f83f1346650d0efba5046d)

The recurrent CSV contains the three FP32 gradient comparison rows from the native-initialized 3-D Seq2SeqRNN case. The fourth article includes a standalone PyTorch rounding example. Run `python3 recurrent-replay.py` with PhysicsNeMo 2.1.1 and torch 2.10.0 to replay the actual network using the bundled weights, input and cotangent. The script prints the sixth candidate preactivation in both precisions. The sign very close to zero depends on the arithmetic backend.

The CorrDiff CSV contains absolute-error sums, squared-error sums, reference energy and maximum error for each of 45 channels, three Euler steps and both exports. The manuscript uses synthetic fields.

The article owner can paste each manuscript into the Hub editor and insert its optional figure with the caption above. [Hugging Face article editor](https://huggingface.co/new-blog) · [Official article documentation](https://huggingface.co/docs/hub/en/blog-articles)
