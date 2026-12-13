"""Compare both Pangu heads, input packing, all parameter VJPs and serialized state."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from safetensors.numpy import load_file
from check_fno_client import digest


def run(client,controls,receipt,family="pangu"):
    manifest=json.loads((controls/"manifest.json").read_text());rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        work=Path(tmp)
        for case in manifest["cases"]:
            folder=controls/case["name"]
            for filename,key in (("state","stateSHA256"),("input","inputSHA256"),("reference","referenceSHA256"),("intermediates","intermediateSHA256")):
                if digest(folder/(filename+".safetensors"))!=case[key]:raise ValueError("Changed fixture: "+filename)
            expected=load_file(folder/"reference.safetensors");weights=load_file(folder/"state.safetensors")
            cfg=work/"config.json";cfg.write_text(json.dumps(case["config"]))
            for dev in ("cpu","gpu"):
                out=work/"output.safetensors"
                subprocess.run([client,family+"-check",cfg,folder,out,dev],check=True)
                actual=load_file(out);state=load_file(work/"output.state.safetensors")
                if actual.keys()!=expected.keys() or state.keys()!=weights.keys():raise ValueError("Unexpected tensor keys")
                for k in weights:np.testing.assert_array_equal(state[k],weights[k],err_msg=k)
                maxima={}
                for k,v in expected.items():
                    a=actual[k]
                    if a.shape!=v.shape or a.dtype!=v.dtype:raise ValueError("Incorrect shape/dtype for "+k)
                    np.testing.assert_allclose(a,v,atol=manifest["atol"],rtol=manifest["rtol"],err_msg=k)
                    maxima[k]=float(np.max(np.abs(a-v)))
                rows.append(dict(case=case["name"],device=dev,stateSHA256=case["stateSHA256"],roundtripExact=True,maxAbs=maxima))
    with receipt.open("x") as f:
        json.dump(dict(manifestSHA256=digest(controls/"manifest.json"),clientSHA256=digest(client),results=rows),f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("client","controls","receipt"):p.add_argument(n,type=Path)
    p.add_argument("--family",choices=("pangu","fengwu"),default="pangu")
    a=p.parse_args();run(a.client.resolve(),a.controls,a.receipt,a.family)
