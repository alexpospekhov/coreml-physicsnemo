"""Verify both dimensions of native earth attention including every static index and mask."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from safetensors.numpy import load_file
from check_fno_client import digest
from check_meshgraph_client import call
from check_srresnet_client import check_vjp


def verify(client,root,receipt):
    manifest=json.loads((root/"manifest.json").read_text());rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp)
        for case in manifest["cases"]:
            f=root/case["name"]
            for filename,field in [("geometry.safetensors","geometrySHA256"),("state.safetensors","stateSHA256"),
                                   ("input.json","inputSHA256"),("reference.json","referenceSHA256")]:
                if digest(f/filename)!=case[field]:raise ValueError("Changed earth-attention fixture: "+filename)
            expected=json.loads((f/"reference.json").read_text())
            geometry=load_file(f/"geometry.safetensors");cfg=w/"case.json";cfg.write_text(json.dumps(case))
            for device in ("cpu","gpu"):
                out=w/"native.safetensors";got=call(client,"earth-check",cfg,f,out,device);native=load_file(out)
                if set(native)!=set(geometry):raise ValueError("Geometry tensor set differs")
                for k in native:np.testing.assert_array_equal(native[k],geometry[k])
                rows.append(dict(case=case["name"],device=device,geometryExact=True,
                                 maxAbs=check_vjp(got,expected,manifest["atol"],manifest["rtol"])))
    with receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(client),manifestSHA256=digest(root/"manifest.json"),results=rows),f,indent=2,allow_nan=False)
        f.write("\n")
    print(len(rows),"earth-attention device comparisons passed")


def verify_blocks(client,root,receipt):
    manifest=json.loads((root/"manifest.json").read_text());rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        for case in manifest["cases"]:
            folder=root/case["name"]
            for name,key in (("state.safetensors","stateSHA256"),("input.json","inputSHA256"),("reference.json","referenceSHA256")):
                if digest(folder/name)!=case[key]:raise ValueError("Changed transformer block fixture")
            cfg=work/"config.json";cfg.write_text(json.dumps(case))
            expected=json.loads((folder/"reference.json").read_text())
            for device in ("cpu","gpu"):
                out=work/"result.npy";v=call(client,"earth-block",cfg,folder,out,device)
                err=check_vjp(v,expected,manifest["atol"],manifest["rtol"])
                y=np.load(out,allow_pickle=False);ref=expected["prediction"]
                np.testing.assert_allclose(y,np.asarray(ref["values"],dtype="f").reshape(ref["shape"]),atol=manifest["atol"],rtol=manifest["rtol"])
                rows.append(dict(case=case["name"],device=device,maxAbs=err))
    with receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(client),manifestSHA256=digest(root/"manifest.json"),results=rows),f,indent=2,allow_nan=False)
        f.write("\n")
    print(len(rows),"earth-transformer block comparisons passed")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("client","controls","receipt"):p.add_argument(n,type=Path)
    p.add_argument("--blocks",action="store_true")
    a=p.parse_args();(verify_blocks if a.blocks else verify)(a.client.resolve(),a.controls,a.receipt)
