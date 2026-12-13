"""Export a trained Transolver checkpoint and compare a Swift Core AI client with NVIDIA and CFD."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from transolver_checkpoint import fixed_graph, load_reference, reference_case, PINNED

ROOT = Path(__file__).resolve().parents[1]


def sha(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(case):
    n = len(case["pointIDs"])
    xyz = np.asarray(case["pointsMetres"],np.float32).reshape(n,3)
    xyz = (xyz-np.asarray(case["stlCentreMetres"],np.float32))/np.array([12,4.5,3.25],np.float32)
    normals = np.asarray(case["normals"],np.float32).reshape(n,3)
    flow = np.broadcast_to(np.array([case["airDensity"],case["inletSpeed"]],np.float32), (n,2))
    if case["domain"] == "volume":
        sdf = np.asarray(case["signedDistanceScaled"],np.float32).reshape(n,1)
        fx, emb = flow,np.concatenate((xyz,sdf,normals),axis=1)
    else:
        fx, emb = np.concatenate((normals,flow),axis=1),xyz
    return [np.ascontiguousarray(a[None],dtype="<f2") for a in (fx,emb)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","release","client","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--domain",choices=sorted(PINNED),required=True)
    args = p.parse_args()
    out,domain = args.out,args.domain
    out.mkdir()
    torch.set_num_threads(12)  # Reproduce the published CPU reference reduction order.
    net = load_reference(args.checkpoint,domain)
    channel_names = ["pressure_Pa","shear_x_Pa","shear_y_Pa","shear_z_Pa"] if domain=="surface" else [
        "velocity_x_m_s","velocity_y_m_s","velocity_z_m_s","pressure_Pa","viscosity_m2_s"]
    release=json.loads((args.release/"manifest.json").read_text())
    entry=next(m for m in release["models"] if m["domain"]==domain and m["blockSize"]==1024)
    stats_file=args.release/entry["statistics"]["path"]
    if sha(stats_file)!=entry["statistics"]["sha256"]:raise ValueError("Changed statistics")
    stats=json.loads(stats_file.read_text())
    asset=out/f"Transolver-{domain.title()}.aimodel"
    output_name=domain+"_fields"
    results=[]
    for case_id in ["run_197","run_1"]:
        case_entry=next(c for c in release["cases"] if c["id"]==case_id)[domain]
        path=args.release/case_entry["path"]
        if sha(path)!=case_entry["sha256"]:raise ValueError("Changed prepared case")
        case=json.loads(path.read_text())
        if case["domain"]!=domain or case["blockSizes"]!=[1024]:raise ValueError("Unexpected signature")
        inputs=pack(case)
        if not results:
            import copy
            converted=fixed_graph(copy.deepcopy(net),1024).eval().half()
            with torch.no_grad():
                ep=torch.export.export(converted,tuple(torch.from_numpy(x) for x in inputs)).run_decompositions(get_decomp_table())
                TorchConverter().add_exported_program(ep,input_names=["fx","embedding"],output_names=[output_name]).to_coreai().save_asset(asset)
            with (out/"inspect.json").open("w") as f:
                subprocess.run(["xcrun","coreai-build","inspect",asset,"--ops","--json"],stdout=f,check=True)
        for name,x in zip(["fx","embedding"],inputs,strict=True):x.tofile(out/(name+".f16"))
        result=out/(case_id+".f32")
        subprocess.run([args.client.resolve(),asset,domain,out/"fx.f16",out/"embedding.f16",result],check=True)
        y=np.fromfile(result,dtype="<f4").reshape(1024,len(channel_names))
        target=reference_case(net,case,domain).reshape(y.shape)
        saved=np.asarray(case["referenceStandardized"],np.float32).reshape(y.shape)
        np.testing.assert_allclose(target,saved,atol=1e-5,rtol=1e-4)
        obs=np.asarray(case["referencePhysical"],np.float64).reshape(y.shape)
        u,rho=case["inletSpeed"],case["airDensity"]
        fields=[("pressure",rho*u*u),("shear_stress",rho*u*u)] if domain=="surface" else [
            ("velocity",u),("pressure_volume",rho*u*u),("turbulent_viscosity",u*case["volumeLengthMetres"])]
        def coefficients(k):return np.array([s*v for name,s in fields for v in stats[k][name]])
        factor,offset=coefficients("std_dev"),coefficients("mean")
        if not np.isfinite(y).all():raise ValueError("Nonfinite Swift prediction")
        results.append(dict(case=case_id,case_sha256=sha(path),output_sha256=sha(result),
            mae_vs_pytorch=dict(zip(channel_names,np.mean(np.abs((y-target)*factor),axis=0))),
            mae_vs_cfd=dict(zip(channel_names,np.mean(np.abs(y*factor+offset-obs),axis=0)))))
    report=dict(domain=domain,checkpoint_sha256=sha(args.checkpoint),model=asset.name,
        asset_files={str(f.relative_to(asset)):sha(f) for f in sorted(asset.rglob("*")) if f.is_file()},
        signature=json.loads((out/"inspect.json").read_text())["summary"]["functions"],
        swift_client_sha256=sha(args.client),cases=results)
    (out/"receipt.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__": main()
