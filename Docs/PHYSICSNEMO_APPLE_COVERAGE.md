> **Archived v0.1 Preview Audit:** This ledger documents the initial October preview baseline (8 Core ML packages). It is superseded by the v2.0 GA release documented in [README.md](../README.md): 32/32 trainable Swift + MLX architectures ([qualified.tsv](Compatibility/qualified.tsv)) and 26/26 verified Apple Core AI checkpoints ([COREAI_GA_24MODELS_VERIFICATION.json](Compatibility/COREAI_GA_24MODELS_VERIFICATION.json); weights in [alexpospekhov/PhysicsNeMo-CoreAI-Apple-Silicon](https://huggingface.co/datasets/alexpospekhov/PhysicsNeMo-CoreAI-Apple-Silicon)).

# PhysicsNeMo 2.1.1 inference coverage on Apple Silicon

Eight public Core ML packages have eight corresponding Swift prediction wrappers. The count includes four climate packages and two stages of CorrDiff. The pinned PhysicsNeMo wheel declares 32 model entry points. Several model classes live outside that registry. The audit below inventories the public preview separately from the local v2 candidates.

[Public Swift sources](https://github.com/alexpospekhov/coreml-physicsnemo/tree/b22236f989ea37289fcda26033f7d1eafed7d8f9/SwiftPackage/Sources/AppleSiliconPhysics) · [Public weights](https://huggingface.co/alexpospekhov/coreml-physicsnemo/tree/5d8b3ad4f2af18e46a4dc46221eeb56ba2516e7b/models) · [Model registry](https://github.com/NVIDIA/physicsnemo/blob/v2.1.1/pyproject.toml) · [Machine-readable inventory, hashes and signatures](PHYSICSNEMO_APPLE_COVERAGE.json)

## Published packages

All 24 Core ML payload files matched the pinned Hub file sizes and LFS SHA-256 or Git blob IDs. Input and output shapes were read from the model protobufs. The Swift column in the inventory names the checked prediction wrapper. Runtime telemetry and physical accuracy require separate evidence.

| Public package | NVIDIA reference or candidate | Evidence and outstanding check |
|---|---|---|
| DoMINO | [DoMINO.0.501.mdlus](https://huggingface.co/nvidia/domino_drivaerml/tree/35b1bf1edafdaa2600d16182825890cd51c07427) | 107/156 eligible trained tensors found in full. Public output parity on the same input remains open. |
| FIGConvUNet | [model_00999.pth](https://huggingface.co/nvidia/figconvnet_drivaerml_surface/tree/49afb15f873c31134896f2e81fa8a3bff9c54790) | 85/85 eligible trained tensors found in full. Public output parity on the same input remains open. |
| GeoTransolver | [GeoTransolver.0.501.mdlus](https://huggingface.co/nvidia/geotransolver_drivaerml/tree/626c1158e14f6994382924055aa871f863ff8a8c) | 245/245 eligible trained tensors found in full. Public output parity on the same input remains open. |
| Transolver | [Transolver.0.501.mdlus](https://huggingface.co/nvidia/transolver_drivaerml/tree/96477aeb86d24c26ccf0797bca1b3851268017d0) | 143/143 eligible trained tensors found in full. Public output parity on the same input remains open. |
| CorrDiff diffusion | [Earth2Studio loader](https://github.com/NVIDIA/earth2studio/blob/f8af4030cfd43ec79bf4c0cf6c23463a87bfef97/earth2studio/models/dx/corrdiff.py) | Identify the regional diffusion checkpoint, noise parameterization and sampler. Preview checkpoint identity remains open. |
| CorrDiff regression | [Earth2Studio loader](https://github.com/NVIDIA/earth2studio/blob/f8af4030cfd43ec79bf4c0cf6c23463a87bfef97/earth2studio/models/dx/corrdiff.py) | Identify the regional dataset, exact regression checkpoint and conditioning channels. Preview checkpoint identity remains open. |
| FourCastNet | [Earth2Studio loader](https://github.com/NVIDIA/earth2studio/blob/f8af4030cfd43ec79bf4c0cf6c23463a87bfef97/earth2studio/models/px/fcn.py) | The preview directory carries the v2 label. Compared with NVIDIA fourcastnet1, all 148 trained tensors match: 100 as contiguous tensors and 48 spectral weights/biases in separate real and imaginary planes. [Hashes and offsets](Compatibility/FOURCASTNET_WEIGHTS.json). |
| StormCast | [Earth2Studio loader](https://github.com/NVIDIA/earth2studio/blob/f8af4030cfd43ec79bf4c0cf6c23463a87bfef97/earth2studio/models/px/stormcastconus.py) | Match the specific stage and conditioning schema among the CONUS checkpoints. Preview checkpoint identity remains open. |

The weight check loaded each pinned NVIDIA surface state dictionary with PyTorch and compared contiguous tensor bytes with the public Core ML weight blob. Eligible tensors are floating point, rank ≥2, at least 64 elements, with at least 16 distinct values in the first 64. A match requires every element in storage order after FP16 or FP32 casting. Bias vectors and transformed layouts fall outside this check. Shared bytes establish weight reuse; numerical equivalence also depends on operations, preprocessing and decoding. The JSON records unmatched tensor names for DoMINO.

**Local candidates.** The new FP16 Transolver Surface and Volume packages use separate pinned checkpoints and statistics. Both were compared with original PyTorch and real DrivAerML fields on run_1 and run_197, one 1,024-site block per domain and case. The physical measurements apply to these candidates.

## Registered model classes

| Entry point | Implementation | Apple evidence in this audit |
|---|---|---|
| AFNO | [physicsnemo.models.afno.AFNO](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/afno) | Confirmed FourCastNet v1 weight identity, Swift/MLX forward/backward and global forecast. Public FP16 preview has a spectral-window defect. [Measurements and local correction](../Fixtures/AFNO/README.md). |
| DistributedAFNO | [physicsnemo.models.afno.DistributedAFNO](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/afno) | No identified package in this preview. |
| ModAFNO | [physicsnemo.models.afno.ModAFNO](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/afno) | No identified package in this preview. |
| SongUNet | [physicsnemo.models.diffusion_unets.SongUNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/diffusion_unets) | No identified package in this preview. |
| SongUNetPosEmbd | [physicsnemo.models.diffusion_unets.SongUNetPosEmbd](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/diffusion_unets) | No identified package in this preview. |
| SongUNetPosLtEmbd | [physicsnemo.models.diffusion_unets.SongUNetPosLtEmbd](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/diffusion_unets) | No identified package in this preview. |
| DhariwalUNet | [physicsnemo.models.diffusion_unets.DhariwalUNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/diffusion_unets) | No identified package in this preview. |
| CorrDiffRegressionUNet | [physicsnemo.models.diffusion_unets.CorrDiffRegressionUNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/diffusion_unets) | Related Earth-2 task; exact preview class unresolved. |
| StormCastUNet | [physicsnemo.models.diffusion_unets.StormCastUNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/diffusion_unets) | Related Earth-2 task; exact preview class unresolved. |
| DLWP | [physicsnemo.models.dlwp.DLWP](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/dlwp) | No identified package in this preview. |
| HEALPixRecUNet | [physicsnemo.models.dlwp_healpix.HEALPixRecUNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/dlwp_healpix) | No identified package in this preview. |
| HEALPixUNet | [physicsnemo.models.dlwp_healpix.HEALPixUNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/dlwp_healpix) | No identified package in this preview. |
| DPOTNet | [physicsnemo.models.dpot.DPOTNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/dpot) | No identified package in this preview. |
| Fengwu | [physicsnemo.models.fengwu.Fengwu](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/fengwu) | No identified package in this preview. |
| FIGConvUNet | [physicsnemo.models.figconvnet.FIGConvUNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/figconvnet) | Published surface package and matched upstream weights. |
| FNO | [physicsnemo.models.fno.FNO](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/fno) | No identified package in this preview. |
| GraphCastNet | [physicsnemo.models.graphcast.GraphCastNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/graphcast) | No identified package in this preview. |
| MeshGraphNet | [physicsnemo.models.meshgraphnet.MeshGraphNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/meshgraphnet) | No identified package in this preview. |
| BiStrideMeshGraphNet | [physicsnemo.models.meshgraphnet.BiStrideMeshGraphNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/meshgraphnet) | No identified package in this preview. |
| MeshGraphKAN | [physicsnemo.models.meshgraphnet.MeshGraphKAN](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/meshgraphnet) | No identified package in this preview. |
| HybridMeshGraphNet | [physicsnemo.models.meshgraphnet.HybridMeshGraphNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/meshgraphnet) | No identified package in this preview. |
| FullyConnected | [physicsnemo.models.mlp.FullyConnected](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/mlp) | No identified package in this preview. |
| Pangu | [physicsnemo.models.pangu.Pangu](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/pangu) | No identified package in this preview. |
| Pix2Pix | [physicsnemo.models.pix2pix.Pix2Pix](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/pix2pix) | No identified package in this preview. |
| Pix2PixUnet | [physicsnemo.models.pix2pix.Pix2PixUnet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/pix2pix) | No identified package in this preview. |
| One2ManyRNN | [physicsnemo.models.rnn.One2ManyRNN](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/rnn) | No identified package in this preview. |
| Seq2SeqRNN | [physicsnemo.models.rnn.Seq2SeqRNN](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/rnn) | No identified package in this preview. |
| SRResNet | [physicsnemo.models.srrn.SRResNet](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/srrn) | No identified package in this preview. |
| SwinRNN | [physicsnemo.models.swinvrnn.SwinRNN](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/swinvrnn) | No identified package in this preview. |
| TopoDiff | [physicsnemo.models.topodiff.TopoDiff](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/topodiff) | No identified package in this preview. |
| Transolver | [physicsnemo.models.transolver.Transolver](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/transolver) | Published surface package; separate local Surface and Volume CFD validation. |
| VFGN | [physicsnemo.models.vfgn.VFGNLearnedSimulator](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models/vfgn) | No identified package in this preview. |

## Outside the entry-point registry

The source tree includes 23 top-level model directories. DoMINO is in the regular models tree and has a public Apple package. Other regular modules outside the entry-point paths include DiT, mesh_reduced and unet. The mesh_reduced module defines Mesh_Reduced and Sequence_Model. UNet is also re-exported by diffusion_unets. Module directories and entry points overlap. [Regular model source](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/models)

| Experimental module | Model to track | Identified Apple preview |
|---|---|---|
| diffusion | tEDMPrecondSuperRes | Open |
| diffusion_unets | DiffusionUNet3D | Open |
| flare | FLARE | Open |
| geotransolver | GeoTransolver | Published surface package with matching trained tensors |
| globe | GLOBE | Open |
| healda | HealDA | Open |

[Experimental model source](https://github.com/NVIDIA/physicsnemo/tree/v2.1.1/physicsnemo/experimental/models)

## Work order

1. Reproduce the **public FIGConvUNet** surface output against the pinned original checkpoint, on exactly the 256 vertices required by the preview. Check the four field channels and the additional scalar output separately. Record the input transform, denormalization and physical reference before scoring.
2. Apply the same paired-output test to public GeoTransolver and DoMINO. For DoMINO, account for the remaining transformed or unmatched tensors in the conversion recipe. For public Transolver run the preview itself beside the qualified candidates to establish its own scores.
3. Trace remaining climate graphs to an immutable trained checkpoint, variable order, normalization files and time step or diffusion schedule. Test predictions on a real meteorological sample; evaluate multi-step drift for autoregressive forecasts.
4. For outstanding registry rows, select upstream task, configuration and legitimately available weights before declaring a trained port. Track architecture-only conversions separately. Each released row needs a reproducible conversion, Swift invocation, paired output receipt and clean install.
