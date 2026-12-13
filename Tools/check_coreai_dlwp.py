"""Export NVIDIA's CS64 checkpoint to Core AI, run Swift inference, and score the ERA5 forecast."""
import argparse
import copy
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from dlwp_ngc import CHANNELS, MODEL, ZIP, assets, convert, digest, inputs, matrix, scores

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source","client","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    source,out = args.source,args.output
    assets(source)
    oracle=json.loads((ROOT/"Fixtures/DLWP/ngc-reference.json").read_text())
    net,_=convert(source/"dlwp.mdlus",MODEL,None)
    x,initial,mu,sd=inputs(source)
    out.mkdir()
    asset=out/"DLWP-CS64.aimodel"
    with torch.no_grad():
        gold=net(x)
        np.testing.assert_array_equal(gold.numpy(),np.load(source/"pytorch-output.npy"))
        if digest(source/"pytorch-output.npy")!=oracle["pytorchSHA256"]: raise ValueError("Unexpected source reference")
        ep=torch.export.export(copy.deepcopy(net).half().eval(),(x.half(),)).run_decompositions(get_decomp_table())
        TorchConverter().add_exported_program(ep,input_names=["weather"],output_names=["forecast"]).to_coreai().save_asset(asset)
    with (out/"inspect.json").open("w") as f:
        subprocess.run(["xcrun","coreai-build","inspect",asset,"--ops","--json"],stdout=f,check=True)
    x.numpy().astype("<f2").tofile(out/"weather.f16")
    subprocess.run([args.client.resolve(),asset,out/"weather.f16",out/"forecast.f32"],check=True)
    candidate=np.fromfile(out/"forecast.f32",dtype="<f4").reshape(2,7,6,64,64)
    if not np.isfinite(candidate).all():raise ValueError("Nonfinite Swift output")
    remap=matrix(source,"map_CS64_LL721x1440.nc",(721*1440,6*64*64))
    def temperature(cube):
        t=torch.from_numpy(cube.reshape(2,7,-1)[:,6])
        return torch.sparse.mm(remap,t.T).T.reshape(2,721,1440).numpy()[:,:720]*sd+mu
    reference=gold.numpy().reshape(candidate.shape)
    vs_source=(np.abs(candidate.astype("d")-reference).mean(axis=(2,3,4))*np.load(source/"global_stds.npy").reshape(1,7))
    t,ref=temperature(candidate),temperature(reference)
    truth_info={r["hour"]:r for r in oracle["reference"]["fields"]}
    def truth(hour):
        import hashlib
        a=np.load(source/"era5"/f"{hour:02d}-t2m.npy")
        if hashlib.sha256(a.tobytes()).hexdigest()!=truth_info[hour]["sha256"]:raise ValueError("Wrong verification analysis")
        return a
    np.testing.assert_array_equal(initial,truth(24))
    rows=[]
    for i,h in enumerate((6,12)):
        obs=truth(24+h)
        rows.append(dict(hours=h,cube_channel_mae_vs_pytorch=dict(zip(CHANNELS,vs_source[i])),
            t2m_K_vs_pytorch=scores(t[i],ref[i]),t2m_K_vs_era5=scores(t[i],obs),
            pytorch_t2m_K_vs_era5=scores(ref[i],obs)))
    result=dict(source=oracle["source"],archive_sha256=ZIP,checkpoint_sha256=MODEL,
        parameters=sum(p.numel() for p in net.parameters()),initial=oracle["utcInitial"],channels=CHANNELS,
        units=oracle["channelUnits"],asset=asset.name,asset_files={str(f.relative_to(asset)):digest(f) for f in sorted(asset.rglob("*")) if f.is_file()},
        input_sha256=digest(out/"weather.f16"),output_sha256=digest(out/"forecast.f32"),swift_client_sha256=digest(args.client),
        signature=json.loads((out/"inspect.json").read_text())["summary"]["functions"],leads=rows)
    (out/"receipt.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
