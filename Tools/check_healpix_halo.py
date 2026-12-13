"""Check exact HEALPix halo addresses and per-pixel adjoints through the external Swift client."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from safetensors.numpy import load_file
from check_fno_client import digest


def run(client,controls,receipt):
    manifest=json.loads((controls/"manifest.json").read_text());rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp)
        for c in manifest["cases"]:
            f=controls/c["name"];inp=f/"input.safetensors";ref=f/"reference.safetensors"
            if digest(inp)!=c["inputSHA256"] or digest(ref)!=c["referenceSHA256"]:raise ValueError("Changed halo fixture")
            wanted=load_file(ref);cfg=w/"config.json";cfg.write_text(json.dumps(c));out=w/"out.safetensors"
            for device in ("cpu","gpu"):
                subprocess.run([client,"healpix-halo",cfg,inp,out,device],check=True);got=load_file(out)
                if got.keys()!=wanted.keys():raise ValueError("Different halo tensor keys")
                for key in ("low","high","output"):np.testing.assert_array_equal(got[key],wanted[key],err_msg=c["name"]+"/"+key)
                np.testing.assert_allclose(got["inputGradient"],wanted["inputGradient"],atol=2e-7,rtol=2e-5)
                rows.append(dict(case=c["name"],device=device,addressPairsExact=True,outputExact=True,
                                 maxAdjointDifference=float(np.abs(got["inputGradient"]-wanted["inputGradient"]).max())))
    with receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(client),manifestSHA256=digest(controls/"manifest.json"),results=rows),f,indent=2)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("client","controls","receipt"):p.add_argument(n,type=Path)
    a=p.parse_args();run(a.client.resolve(),a.controls,a.receipt)
