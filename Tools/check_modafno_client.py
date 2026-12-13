"""Check ModAFNO forward, time derivative, input and parameter adjoints plus binary interchange."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import tempfile

import torch
from safetensors.torch import load_file
from physicsnemo.models.afno import ModAFNO
from check_fno_client import compare,digest
from fno_reference import encoded


def call(client,*args):
    proc=subprocess.run([client,*args],capture_output=True,text=True)
    if proc.returncode:raise RuntimeError(f"{args[0]} failed: {proc.stderr}")
    return json.loads(proc.stdout) if proc.stdout.strip() else None


def check(client,d,tmp):
    manifest=json.loads((d/"manifest.json").read_text())
    def error(a,b,key):return compare(a,b,key,manifest["atol"],manifest["rtol"])
    results=[]
    for c in manifest["cases"]:
        name=c["name"];k=d/name
        assert digest(k/"input.json")==c["inputSHA256"] and digest(k/"ref.json")==c["referenceSHA256"]
        ref=json.loads((k/"ref.json").read_text())
        original=load_file(k/"model.safetensors")
        for dev in ("cpu","gpu"):
            roundtrip=tmp/"reload.safetensors"
            out=call(client,"gradient",k/"model.safetensors",k/"input.json",roundtrip,dev)
            state=load_file(roundtrip)
            assert set(state)==set(original) and all(torch.equal(t,state[n]) for n,t in original.items())
            if set(out)!=set(ref) or set(out["parameterGradients"])!=set(ref["parameterGradients"]):
                raise ValueError("Unexpected output or gradient keys")
            errs={n:error(out[n],ref[n],n) for n in ("prediction","loss","inputGradient","modulationGradient")}
            gradients={n:error(out["parameterGradients"][n],v,n) for n,v in ref["parameterGradients"].items()}
            results.append(dict(name=name,device=dev,maxAbs=errs,weightGradientMaxAbs=gradients,roundtripExact=True))
        config=tmp/"config.json";config.write_text(json.dumps(c["configuration"]))
        native=tmp/"init.safetensors"
        call(client,"init",config,"1493",native,"gpu")
        state=load_file(native);m=ModAFNO(**c["rawConfig"]).eval();m.load_state_dict(state,strict=True)
        request=json.loads((k/"input.json").read_text())
        def tensor(v):return torch.tensor(v["values"]).reshape(v["shape"])
        x=tensor(request["input"]).requires_grad_(True);t=tensor(request["modulation"]).requires_grad_(True)
        y=m(x,t);loss=(y*tensor(request["cotangent"])).sum();loss.backward()
        out=call(client,"gradient",native,k/"input.json",tmp/"native-copy.safetensors","gpu")
        results[-1]["nativeInitMaxAbs"]=dict(prediction=error(out["prediction"],encoded(y),"prediction"),
            inputGradient=error(out["inputGradient"],encoded(x.grad),"inputGradient"),
            modulationGradient=error(out["modulationGradient"],encoded(t.grad),"modulationGradient"),
            parameterGradients=max(error(out["parameterGradients"][n],encoded(p.grad),n) for n,p in m.named_parameters()))
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("client","cases","receipt"):p.add_argument(arg,type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as temp: rows=check(a.client.resolve(),a.cases,Path(temp))
    with a.receipt.open("x") as f:
        json.dump(dict(results=rows,clientSHA256=digest(a.client),referenceManifestSHA256=digest(a.cases/"manifest.json"),
                       os=platform.mac_ver()[0]),f,indent=2,allow_nan=False);f.write("\n")
    print(len(rows),"device/configuration comparisons passed")


if __name__=="__main__":main()
