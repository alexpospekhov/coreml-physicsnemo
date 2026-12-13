"""Convert the complete StormCast CONUS high-frequency EDM model at its native grid size."""
import argparse
import json
from pathlib import Path
import subprocess
from unittest.mock import patch
import zipfile

import numpy as np
import torch
from tensordict import TensorDict
from physicsnemo.models.dit.dit import DiT
from physicsnemo.nn.module import dit_layers
from physicsnemo.diffusion.preconditioners.preconditioners import EDMPreconditioner
from physicsnemo.diffusion.utils.model_wrappers import ConcatConditionWrapper
from coreai_torch import TorchConverter,get_decomp_table
from check_coreai_corrdiff_regression import ExportGraph,sha
from check_corrdiff_checkpoint import attention_kernel
from stormcast_modulation import separate_modulation
from coreai_local_attention import make_kernel,call_kernel

CATALOG=Path(__file__).resolve().parents[1]/"Docs/Compatibility/STORMCAST_SOURCE_CONFIGS.json"


def restore(path):
    checksum=sha(path)
    record=next((r for r in json.loads(CATALOG.read_text()) if r["sha256"]==checksum),None)
    if record is None:raise ValueError("Unknown StormCast CONUS checkpoint")
    with zipfile.ZipFile(path) as z:
        doc=json.loads(z.read("args.json"))
        cfg=doc["__physicsnemo.Module__.model.model"]["__args__"]
        if cfg!=record["architecture"]:raise ValueError("Checkpoint architecture differs from the inventory")
        if cfg["layernorm_backend"]!="apex" or cfg["attn_kwargs"]["attn_kernel"]!=31:raise ValueError("Unexpected architecture")
        cfg["layernorm_backend"]="torch"
        net=EDMPreconditioner(ConcatConditionWrapper(DiT(**cfg)),sigma_data=doc["__args__"]["sigma_data"]).eval()
        with z.open("model.pt") as f:net.load_state_dict(torch.load(f,weights_only=True,map_location="cpu"),strict=True)
    return net,cfg,record


class StormGraph(ExportGraph):
    def forward(self,state,sigma,weather,clock):
        c_in,c_noise,c_out,c_skip=self.model.compute_coefficients(sigma.reshape(1,1,1,1))
        feature=torch.cat((state*c_in,weather),dim=1)
        estimate=self.model.model.model(feature,c_noise.flatten(),condition=clock)
        return c_skip*state+c_out*estimate


class MetalStormGraph(StormGraph):
    def __init__(self,model,grid,kernel):
        torch.nn.Module.__init__(self)
        self.model=model
        self.kernel=kernel

    def local(self,q,k,v,kernel_size):
        assert kernel_size==31
        return call_kernel(self.kernel,q,k,v)


def field(path,channels,offset):
    a=np.memmap(path,mode="w+",dtype="<f4",shape=(1,channels,1024,1792))
    y,x=np.ogrid[:1024,:1792]
    for i in range(channels):a[0,i]=((5*y+3*x+7*i+offset)%257-128)/256.
    a.flush()
    return torch.from_numpy(a)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["export","check"])
    for n in ("checkpoint","natten","out"):p.add_argument(n,type=Path)
    p.add_argument("--client",type=Path)
    p.add_argument("--separate-modulation",action="store_true",help="Split adaptive-modulation projections along their trained output features")
    p.add_argument("--metal",action="store_true",help="Export the fused local-attention GPU kernel")
    a=p.parse_args();torch.set_num_threads(2)
    checksum=sha(a.checkpoint)
    record=next((r for r in json.loads(CATALOG.read_text()) if r["sha256"]==checksum),None)
    if record is None:raise ValueError("Unknown StormCast CONUS checkpoint")
    asset=a.out/(Path(record["file"]).stem.replace("StormCastCONUS","StormCast-CONUS")+".aimodel")
    high=record["file"]=="StormCastCONUS-high.mdlus"
    t=torch.tensor([8.0 if high else 0.5]);clock=torch.tensor([[0.,1.]])
    if a.mode=="export":
        net,cfg,record=restore(a.checkpoint)
        grid=tuple(n//cfg["patch_size"] for n in cfg["input_size"])
        a.out.mkdir()
        if a.separate_modulation:separate_modulation(net.model.model)
        converter=TorchConverter()
        if a.metal:
            ref=attention_kernel(a.natten,"cpu",grid=grid,kernel=31)
            op=make_kernel(*grid,cfg["num_heads"],31,ref)
            converter.register_custom_kernels([op])
            graph=MetalStormGraph(net,grid,op).eval()
        else:
            graph=StormGraph(net,a.natten,grid=grid,kernel=31,group=64).eval()
        zero=torch.zeros(1,1,1,1)
        inputs=(zero.expand(1,99,1024,1792),t,zero.expand(1,129,1024,1792),clock)
        with torch.no_grad(),patch.object(dit_layers,"_na2d_func",graph.local):
            ep=torch.export.export(graph,inputs).run_decompositions(get_decomp_table())
            converter.add_exported_program(ep,input_names=["state","sigma","weather","clock"],output_names=["denoised"]).to_coreai().save_asset(asset)
        with (a.out/"inspect.json").open("w") as f:
            subprocess.run(["xcrun","coreai-build","inspect",asset,"--ops","--json"],stdout=f,check=True)
        return
    if a.client is None:p.error("check requires --client")
    # Generate inputs and run Swift Core AI BEFORE loading PyTorch weights to avoid overlapping RAM peaks.
    field(a.out/"state.f32",99,11)
    field(a.out/"condition.f32",129,19)
    output=a.out/"output.f32"
    subprocess.run([a.client.resolve(),asset,a.out/"state.f32",a.out/"condition.f32",output,
                    "--high-sigma-control" if high else "--low-sigma-control"],check=True)
    net,cfg,record=restore(a.checkpoint)
    grid=tuple(n//cfg["patch_size"] for n in cfg["input_size"])
    state=torch.from_numpy(np.memmap(a.out/"state.f32",mode="c",dtype="<f4",shape=(1,99,1024,1792)))
    cond=torch.from_numpy(np.memmap(a.out/"condition.f32",mode="c",dtype="<f4",shape=(1,129,1024,1792)))
    with torch.inference_mode(),patch.object(dit_layers,"_na2d_func",attention_kernel(a.natten,"mps",grid=grid,kernel=31)):
        weather=TensorDict(dict(cond_concat=cond.to("mps"),cond_vec=clock.to("mps")),batch_size=[1])
        gold=net.to("mps")(state.to("mps"),t.to("mps"),condition=weather).cpu().numpy()
    np.save(a.out/"pytorch-reference.npy",gold)
    out=np.memmap(output,dtype="<f4",mode="r",shape=gold.shape)
    channels=[]
    sq=0.;en=0.
    for c in range(99):
        ref_c=gold[0,c].astype("d")
        dx=out[0,c].astype("d")-ref_c
        if not np.isfinite(dx).all():raise ValueError("Nonfinite forecast")
        channels.append(dict(mae=float(np.abs(dx).mean()),max_abs=float(np.abs(dx).max())))
        sq+=float((dx*dx).sum());en+=float((ref_c*ref_c).sum())
    report=dict(checkpoint_sha256=record["sha256"],client_sha256=sha(a.client),config=cfg,reference_sha256=sha(a.out/"pytorch-reference.npy"),parameters=sum(p.numel() for p in net.parameters()),
        asset_files={str(f.relative_to(asset)):sha(f) for f in sorted(asset.rglob("*")) if f.is_file()},
        cases=[dict(shape=list(out.shape),sigma=t.item(),clock=clock.tolist(),synthetic_normalized=True,
                    input_sha256=[sha(a.out/n) for n in ["state.f32","condition.f32"]],output_sha256=sha(output),
                    per_channel=channels,mae=float(np.mean([r["mae"] for r in channels])),
                    max_abs=max(r["max_abs"] for r in channels),relative_l2=float(np.sqrt(sq/max(en,1e-12))))])
    (a.out/"receipt.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
