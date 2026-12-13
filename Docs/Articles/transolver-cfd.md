# Measuring Transolver conversion error against automotive CFD

At 1,024 surface sites on the DrivAerML vehicle `run_197`, an FP16 Core ML export differed from the original FP32 PyTorch model by **1.77 Pa** in mean absolute pressure. At the same sites, the models differed from the CFD simulation by **164.15 Pa** and **164.52 Pa**, respectively. The three comparisons answer two practical questions. How closely did the port reproduce the checkpoint? How closely did either implementation reproduce the simulated pressure field?

## Keep the sample fixed all the way through inference

We evaluated NVIDIA’s separate Transolver Surface and Volume checkpoints with PhysicsNeMo 2.1.1, torch 2.10.0 and a Swift Core ML client on Apple Silicon. We used two published geometries. `run_1` is in the publisher’s training partition and NVIDIA’s benchmark training list. `run_197` is in the publisher’s test partition and NVIDIA’s benchmark validation list. NVIDIA also identifies it as held out for its surface demo. The volume checkpoint’s training membership for that case remains unknown. [NVIDIA checkpoints](https://huggingface.co/nvidia/transolver_drivaerml/tree/96477aeb86d24c26ccf0797bca1b3851268017d0) · [DrivAerML split manifest](https://huggingface.co/datasets/neashton/drivaerml/blob/5d448b209bf654503c64ce7261c34fa125f46392/splits/manifest.json) · [NVIDIA benchmark validation list](https://github.com/NVIDIA/physicsnemo-cfd/blob/43e531ac93159382d1571b509e8efd2975c3f58c/workflows/benchmarking/drivaer_ml_files/validation.csv)

Each case contributed one ordered block of 1,024 sites per domain. Both implementations received the same block because attention makes the other points in the block part of each prediction’s input. Surface sites were the original VTP polygon centers, with CFD values attached to the cells. Volume sites were original VTU nodes, with CFD values attached to the points. We retained the source IDs and checked coordinates against the publisher’s meshes before comparing field values. [DrivAerML source data](https://huggingface.co/datasets/neashton/drivaerml/tree/5d448b209bf654503c64ce7261c34fa125f46392)

The inlet speed was 38.889 m/s and the density used in both evaluations was 1 kg/m³. We multiplied the published relative kinematic pressure by density to express the CFD reference in gauge pascals. Both model outputs were decoded using their own domain’s training statistics and the same physical scales. We preserved the published pressure reference throughout. The volumes also used signed-distance and closest-point direction features from the same case geometry. [NVIDIA physical decoding workflow](https://github.com/NVIDIA/physicsnemo-serve/blob/b067063ce745c9bdb7643964039fb3ec80461b7e/native-inference/workflows/transolver/src/workflow.cpp)

## Pressure error at identical sites

Each cell in the table is the mean of pointwise absolute differences, in **Pa**. Each selected site has equal weight.

| Case | Domain | Core ML vs. CFD | PyTorch vs. CFD | Core ML vs. PyTorch |
|---|---|---:|---:|---:|
| run_1 | Surface | 151.47 | 151.40 | 1.48 |
| run_1 | Volume | 108.11 | 107.63 | 2.51 |
| run_197 | Surface | 164.15 | 164.52 | 1.77 |
| run_197 | Volume | 102.48 | 102.08 | 2.81 |

The last column must be computed from the paired predictions. Subtracting the first two aggregate scores on `run_197` would give about −0.37 Pa and would lose the pointwise differences. For the same surface block the nearest-rank 95th percentile of the absolute Core ML–PyTorch difference was **6.40 Pa**.

Here is a compact scoring function for one domain and one case. Each mapping associates an original site ID with a pressure in pascals. Check the model input order before inference, then use IDs again when joining the results.

```python
from statistics import fmean

def pressure_mae(coreml, pytorch, cfd):
    if not coreml or coreml.keys() != pytorch.keys() or coreml.keys() != cfd.keys():
        raise ValueError("The reference and both predictions need the same site IDs")
    def paired_mae(left, right):
        return fmean(abs(left[i] - right[i]) for i in cfd)
    return paired_mae(coreml, cfd), paired_mae(pytorch, cfd), paired_mae(coreml, pytorch)
```

The `run_197` surface block covers 1,024 of 9,447,968 polygons. This experiment measures pressure agreement at those sites. Whole-vehicle drag requires stress integration over the surface with areas and normals. Production acceptance would also require a physical error budget fixed before measuring more held-out geometries. The immediate result is a reproducible comparison on two named cars in which the conversion error can be read directly in pascals.
