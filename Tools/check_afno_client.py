"""Validate the external Swift AFNO client on original/seeded CPU and GPU regression paths."""
import argparse
import json
from pathlib import Path
import platform
import subprocess
import tempfile
import torch
from safetensors.torch import load_file
from check_fno_client import compare, digest
from fno_reference import encoded
from physicsnemo.models.afno import AFNO


def run(a,root):
    manifest=json.loads((a.cases/"manifest.json").read_text())
    results=[]
    for c in manifest["cases"]:
        folder=a.cases/c["name"]
        assert digest(folder/"input.json")==c["inputSHA256"] and digest(folder/"reference.json")==c["referenceSHA256"]
        ref=json.loads((folder/"reference.json").read_text())
        state=load_file(folder/"state.safetensors")
        for device in ("cpu","gpu"):
            rt=root/f"roundtrip-{c['name']}-{device}.safetensors"
            proc=subprocess.run([a.client,"gradient",folder/"state.safetensors",folder/"input.json",rt,device],capture_output=True,text=True)
            if proc.returncode:raise RuntimeError(f"{c['name']} {device}: {proc.stderr}")
            out=json.loads(proc.stdout)
            back=load_file(rt);assert set(state)==set(back) and all(torch.equal(t,back[k]) for k,t in state.items())
            def check(v,t,k):return compare(v,t,k,manifest["atol"],manifest["rtol"])
            errors={k:check(out[k],ref[k],k) for k in ("prediction","loss","inputGradient")}
            assert set(out["parameterGradients"])==set(ref["parameterGradients"])
            grads={k:check(out["parameterGradients"][k],v,k) for k,v in ref["parameterGradients"].items()}
            results.append(dict(name=c["name"],device=device,maxAbs=errors,gradientMaxAbs=grads,
                                binaryWeightsRoundTripExact=True))
        if c["configuration"]["drop_rate"]>0:
            def training(request_path,seed):
                return json.loads(subprocess.check_output([a.client,"gradient",folder/"state.safetensors",request_path,
                                  root/"dropout-state.safetensors","gpu",str(seed)]))
            base=training(folder/"input.json",19)
            assert base==training(folder/"input.json",19)
            assert base["prediction"]!=training(folder/"input.json",20)["prediction"]
            assert base["prediction"]!=ref["prediction"]
            request=json.loads((folder/"input.json").read_text())
            x=torch.tensor(request["input"]["values"])
            direction=torch.randn(x.shape,generator=torch.Generator().manual_seed(1493))
            analytic=(torch.tensor(base["inputGradient"]["values"])*direction).sum().item()
            delta=.001
            losses=[]
            for step in (-delta,delta):
                shifted=root/"perturbed.json"
                request["input"]["values"]=(x+step*direction).tolist()
                shifted.write_text(json.dumps(request))
                losses.append(training(shifted,19)["loss"]["values"][0])
            fd=(losses[1]-losses[0])/(2*delta)
            if abs(fd-analytic)>8e-4+3e-3*abs(analytic):raise ValueError("Seeded dropout derivative mismatch")
            results[-1].update(dropoutRepeatExact=True,dropoutSeedChangesOutput=True,
                               dropoutDirectionalDerivativeAbsError=abs(fd-analytic))
        cfg=root/"config.json";cfg.write_text(json.dumps(c["configuration"]))
        native=root/"init.safetensors"
        subprocess.run([a.client,"init",cfg,"1493",native,"gpu"],check=True)
        params=load_file(native)
        m=AFNO(**c["configuration"]).eval();m.load_state_dict(params,strict=True)
        request=json.loads((folder/"input.json").read_text())
        def array(v):return torch.tensor(v["values"]).reshape(v["shape"])
        x=array(request["input"]).requires_grad_(True);y=m(x)
        (y*array(request["cotangent"])).sum().backward()
        got=json.loads(subprocess.check_output([a.client,"gradient",native,folder/"input.json",root/"init-copy.safetensors","gpu"]))
        results[-1]["nativeInitPredictionMaxAbs"]=check(got["prediction"],encoded(y),"initialized prediction")
        results[-1]["nativeInitInputGradientMaxAbs"]=check(got["inputGradient"],encoded(x.grad),"initialized input gradient")
        results[-1]["nativeInitWeightGradientMaxAbs"]=max(check(got["parameterGradients"][k],encoded(t.grad),k) for k,t in m.named_parameters())
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("client","cases","receipt"):p.add_argument(k,type=Path)
    a=p.parse_args();a.client=a.client.resolve();torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:rows=run(a,Path(tmp))
    with a.receipt.open("x") as f:
        json.dump(dict(os=platform.mac_ver()[0],clientSHA256=digest(a.client),
                       referenceSHA256=digest(a.cases/"manifest.json"),results=rows),f,indent=2)
        f.write("\n")
    print(len(rows),"AFNO original/checkpoint comparisons passed")


if __name__=="__main__":main()
