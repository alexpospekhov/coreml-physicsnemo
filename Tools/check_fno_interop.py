"""Verify Python↔Swift safetensors and run freshly initialized Swift weights in upstream PyTorch."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

from safetensors import safe_open
from safetensors.torch import load_file
import torch

from check_fno_client import compare, digest
from fno_reference import ATOL, RTOL, HASHES, export_state, load_checkpoint, encoded


def check(exe,upstream,cases,temp):
    rows=[]
    for dim,sha in enumerate(HASHES,1):
        folder=cases/f"nvidia-{dim}d"
        source=upstream/f"test/models/fno/data/fno_{dim}d_checkpoint.mdlus"
        cfg,torch_model=load_checkpoint(source,sha)
        asset=temp/f"{dim}-input.safetensors"
        apple=temp/f"{dim}-output.safetensors"
        export_state(asset,cfg,torch_model)
        got=json.loads(subprocess.check_output([exe,asset,folder/"input.json",apple,"gpu"]))
        original=load_file(asset)
        reloaded=load_file(apple)
        assert set(original)==set(reloaded)
        assert all(torch.equal(t,reloaded[k]) for k,t in original.items())
        with safe_open(apple,framework="pt") as f: metadata=f.metadata()
        ref=json.loads((folder/"reference.json").read_text())
        io_error=compare(got["prediction"],ref["prediction"],"prediction",ATOL,RTOL)
        config=temp/f"{dim}-cfg.json"
        config.write_text(metadata["configuration"])
        def initialize(seed,tag):
            path=temp/f"{dim}-{tag}.safetensors"
            subprocess.run([exe,"init",config,str(seed),path],check=True)
            return path,load_file(path)
        native,new=initialize(1493,"seed")
        _,same=initialize(1493,"repeat")
        _,other=initialize(1494,"other")
        assert all(torch.equal(v,same[k]) for k,v in new.items())
        assert any(not torch.equal(v,other[k]) for k,v in new.items())
        torch_model.load_state_dict(new,strict=True)
        request=json.loads((folder/"input.json").read_text())
        def from_tensor(d):
            return torch.tensor(d["values"],dtype=torch.float32).reshape(d["shape"])
        x=from_tensor(request["input"]).requires_grad_(True)
        y=torch_model(x)
        (from_tensor(request["cotangent"])*y).sum().backward()
        out=json.loads(subprocess.check_output([exe,native,folder/"input.json",temp/f"{dim}-reload.json","gpu"]))
        pred_error=compare(out["prediction"],encoded(y),"fresh prediction",ATOL,RTOL)
        grad_error=compare(out["inputGradient"],encoded(x.grad),"fresh input gradient",ATOL,RTOL)
        expected={k:encoded(p.grad) for k,p in torch_model.named_parameters() if p.requires_grad}
        assert set(expected)==set(out["parameterGradients"])
        maxima=[compare(out["parameterGradients"][k],v,k,ATOL,RTOL) for k,v in expected.items()]
        # Reuse the same checkpoint for another batch size and a different spatial grid.
        gen=torch.Generator().manual_seed(1600+dim)
        new_grid=[3+j%2 for j in range(dim-1)]+[8]
        alt_x=torch.randn([1,1,*new_grid],generator=gen,requires_grad=True)
        torch_model.zero_grad(set_to_none=True)
        alt_y=torch_model(alt_x)
        sensitivity=torch.randn(alt_y.shape,generator=gen)/alt_y.numel()**.5
        (alt_y*sensitivity).sum().backward()
        alt_input=temp/f"{dim}-alt.json"
        alt_input.write_text(json.dumps(dict(input=encoded(alt_x),cotangent=encoded(sensitivity))))
        alt=json.loads(subprocess.check_output([exe,native,alt_input,temp/f"{dim}-alt-state.json","cpu"]))
        alt_prediction=compare(alt["prediction"],encoded(alt_y),"resized prediction",ATOL,RTOL)
        alt_gradient=compare(alt["inputGradient"],encoded(alt_x.grad),"resized gradient",ATOL,RTOL)
        alt_weights=max(compare(alt["parameterGradients"][k],encoded(p.grad),k,ATOL,RTOL)
                        for k,p in torch_model.named_parameters() if p.requires_grad)
        rows.append(dict(dimension=dim,alternateGrid=new_grid,alternatePredictionMaxError=alt_prediction,
                         alternateInputGradientMaxError=alt_gradient,alternateWeightGradientMaxError=alt_weights,sourceSHA256=sha,allBinaryWeightsExact=True,seedRepeatExact=True,
                         seedChangesWeights=True,loadedPredictionMaxError=io_error,
                         nativeInitPredictionMaxError=pred_error,nativeInitInputGradientMaxError=grad_error,
                         nativeInitWeightGradientMaxError=max(maxima)))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("client","upstream","cases","receipt"):p.add_argument(arg,type=Path)
    args=p.parse_args()
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as tmp:
        rows=check(args.client.resolve(),args.upstream,args.cases,Path(tmp))
    with args.receipt.open("x") as f:
        json.dump(dict(clientSHA256=digest(args.client),results=rows),f,indent=2,allow_nan=False)
        f.write("\n")
    print("All four binary checkpoint and native initialization comparisons passed")


if __name__=="__main__":main()
