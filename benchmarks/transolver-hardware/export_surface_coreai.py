"""Export the trained Surface checkpoint to Core AI and evaluate the pinned DrivAerML input."""
import argparse
import asyncio
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from coreai.runtime import AIModel, NDArray
from coreai_torch import TorchConverter, get_decomp_table
from cuda import prepare_inputs, fixed_graph, load_reference


async def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","case","folder"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    args.folder.mkdir(exist_ok=True)
    asset=args.folder/"Transolver-Surface.aimodel"
    case,case_sha,arrays=prepare_inputs(args.case)
    if not asset.exists():
        model=fixed_graph(load_reference(args.checkpoint,"surface"),1024).half().eval()
        with torch.no_grad():
            ep=torch.export.export(model,tuple(torch.from_numpy(a) for a in arrays)).run_decompositions(get_decomp_table())
            program=TorchConverter().add_exported_program(ep,input_names=["fx","embedding"],output_names=["surface_fields"]).to_coreai()
            program.save_asset(asset)
    with (args.folder/"inspect.json").open("w") as stream:
        subprocess.run(["xcrun","coreai-build","inspect",asset,"--ops","--json"],stdout=stream,check=True)
    model=await AIModel.load(asset)
    fn=model.load_function("main")
    output=await fn({k:NDArray(a) for k,a in zip(("fx","embedding"),arrays)})
    values=output["surface_fields"].numpy().astype(np.float32).reshape(1024,4)
    delta=values-np.array(case["referenceStandardized"]).reshape(1024,4)
    if not np.isfinite(delta).all(): raise ValueError("Nonfinite Core AI output")
    receipt=dict(case_sha256=case_sha,shape=list(values.shape),max_abs=float(np.abs(delta).max()),
                 pressure_mae_vs_pytorch_Pa=float(np.abs(delta[:,0]).mean()*0.17764701*case["airDensity"]*case["inletSpeed"]**2))
    (args.folder/"result.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__": asyncio.run(main())
