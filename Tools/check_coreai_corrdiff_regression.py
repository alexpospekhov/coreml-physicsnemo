"""Convert the publisher's COSMO-REA6 regression DiT with exact local attention."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import zipfile
from unittest.mock import patch

import numpy as np
import physicsnemo
import torch
import torch.nn.functional as F
from coreai_torch import TorchConverter, get_decomp_table
from physicsnemo.nn.module import dit_layers
from check_corrdiff_checkpoint import attention_kernel
from check_corrdiff_neighborhood import source_predicate


def sha(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def checkpoint_layout(path, kind):
    digest=sha(path)
    inventory=Path(__file__).resolve().parents[1]/"Docs/Compatibility/coreai-weight-inventory.json"
    entries=[r for r in json.loads(inventory.read_text())["checkpoints"] if r["sha256"]==digest
             and r["source"]=="https://huggingface.co/nvidia/corrdiff-cosmo-era5"
             and r["file"] in (f"rea2/{kind}.mdlus", f"rea6/{kind}.mdlus")]
    if len(entries)!=1:raise ValueError("Unknown COSMO checkpoint or incorrect model kind")
    region=entries[0]["file"].split("/")[0].upper()
    with zipfile.ZipFile(path) as archive: description=json.loads(archive.read("args.json"))
    dit=description if kind=="regression" else description["__physicsnemo.Module__.model.model"]
    cfg=dit["__args__"]
    if (dit["__name__"]!="DiT" or cfg["input_size"]!=[256,256] or cfg["patch_size"]!=2
            or cfg["attention_backend"]!="natten2d_rope" or cfg["attn_kwargs"]["attn_kernel"]!=23):
        raise ValueError("Checkpoint geometry differs from the exported neighborhood layout")
    outputs=cfg["out_channels"]
    conditions=cfg["in_channels"]-(outputs if kind=="diffusion" else 0)
    return digest,region,conditions,outputs


class ExportGraph(torch.nn.Module):
    def __init__(self,model,natten,grid=(128,128),kernel=23,group=32):
        super().__init__()
        self.model=model
        self.grid=grid
        self.kernel=kernel
        self.group=group
        h,w=grid
        if h%8 or w%8 or (h*w//64)%group or kernel%2!=1:raise ValueError("Unsupported tile geometry")
        span=8+kernel-1
        if min(h,w)<span:raise ValueError("Attention tile exceeds image")
        index=torch.arange(h*w).reshape(h,w)
        fn,_=source_predicate(natten/"src/natten/backends/flex.py")
        ids,keys,masks=[],[],[]
        for row in range(0,h,8):
            for col in range(0,w,8):
                y=min(max(row-kernel//2,0),h-span)
                x=min(max(col-kernel//2,0),w-span)
                q=index[row:row+8,col:col+8].flatten()
                k=index[y:y+span,x:x+span].flatten()
                mask=fn(None,None,q[:,None],k[None,:],(torch.tensor(h),torch.tensor(w)),
                        (kernel,kernel),(1,1),(1,1),(False,False))
                assert (mask.sum(1)==kernel**2).all()
                ids.append(q)
                keys.append(k)
                masks.append(mask)
        self.register_buffer("query_ids",torch.stack(ids).int())
        self.register_buffer("key_ids",torch.stack(keys).int())
        self.register_buffer("mask",torch.stack(masks))
        self.register_buffer("restore",self.query_ids.flatten().argsort().int())

    def local(self,q,k,v,kernel_size):
        assert kernel_size==self.kernel
        heads,dim=q.shape[-2:]
        q,k,v=[a.reshape(self.grid[0]*self.grid[1],heads,dim) for a in (q,k,v)]
        blocks=[]
        for first in range(0,self.query_ids.shape[0],self.group):
            qi=self.query_ids[first:first+self.group].reshape(-1)
            ki=self.key_ids[first:first+self.group].reshape(-1)
            def gather(a,i):
                return torch.index_select(a,0,i).reshape(self.group,-1,heads,dim).transpose(1,2)
            z=F.scaled_dot_product_attention(gather(q,qi),gather(k,ki),gather(v,ki),
                                              attn_mask=self.mask[first:first+self.group,None])
            blocks.append(z.transpose(1,2).reshape(-1,heads,dim))
        return torch.index_select(torch.cat(blocks),0,self.restore).reshape(1,*self.grid,heads,dim)

    def forward(self,weather,time):
        return self.model(weather,time)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","checkpoint","natten","client","out"):p.add_argument(name,type=Path)
    p.add_argument("--legacy-coreml",type=Path,help="Optional compiled regression preview for the same-input comparison")
    a=p.parse_args()
    rev=subprocess.check_output(["git","-C",a.source,"rev-parse","HEAD"],text=True).strip()
    if rev!="a078229716ce39d9d9273b23d54b073d3adb925e" or not Path(physicsnemo.__file__).is_relative_to(a.source.resolve()):
        raise ValueError("Run with the pinned v2.2.0 source checkout on PYTHONPATH")
    checkpoint,region,channels,_=checkpoint_layout(a.checkpoint,"regression")
    a.out.mkdir()
    torch.set_num_threads(2)
    model=physicsnemo.Module.from_checkpoint(str(a.checkpoint)).eval()
    w=(torch.arange(channels*256*256).reshape(1,channels,256,256)%127-63).float()/128
    t=torch.zeros(1)
    with torch.no_grad(),patch.object(dit_layers,"_na2d_func",attention_kernel(a.natten,"mps")):
        gold=model.to("mps")(w.to("mps"),t.to("mps")).cpu().numpy()
    model.cpu()
    graph=ExportGraph(model,a.natten).eval()
    asset=a.out/f"CorrDiff-{region}-Regression.aimodel"
    with torch.no_grad(),patch.object(dit_layers,"_na2d_func",graph.local):
        ep=torch.export.export(graph,(w,t)).run_decompositions(get_decomp_table())
        print("Exported FX graph",flush=True)
        TorchConverter().add_exported_program(ep,input_names=["weather","time"],output_names=["estimate"]).to_coreai().save_asset(asset)
    w.numpy().tofile(a.out/"weather.f32")
    np.save(a.out/"reference.npy",gold)
    with (a.out/"inspect.json").open("w") as f:
        subprocess.run(["xcrun","coreai-build","inspect",asset,"--ops","--json"],check=True,stdout=f)
    subprocess.run([a.client.resolve(),asset,a.out/"weather.f32",a.out/"output.f32"],check=True)
    output=np.fromfile(a.out/"output.f32","<f4").reshape(gold.shape)
    delta=output-gold
    if not np.isfinite(delta).all():raise ValueError("Nonfinite output")
    result=dict(region=region,checkpoint_sha256=checkpoint,source_revision=rev,client_sha256=sha(a.client),
        asset_files={str(f.relative_to(asset)):sha(f) for f in sorted(asset.rglob("*")) if f.is_file()},
        cases=[dict(input_sha256=sha(a.out/"weather.f32"),output_sha256=sha(a.out/"output.f32"),
                    shape=list(output.shape),mae=float(np.abs(delta).mean()),max_abs=float(np.abs(delta).max()),
                    relative_l2=float(np.linalg.norm(delta)/np.linalg.norm(gold)))],
        input_kind="Synthetic normalized COSMO dimensions; no observation-based skill measurement")
    if a.legacy_coreml:
        import coremltools as ct
        preview=ct.models.CompiledMLModel(str(a.legacy_coreml.resolve()),compute_units=ct.ComputeUnit.CPU_AND_GPU)
        old=preview.predict({"atmospheric_sar_inputs":w.numpy(),"time_step":t.numpy()})["high_res_physical_fields"]
        old_delta=old.astype(np.float32)-gold
        result["legacy_coreml_same_input"]=dict(mae=float(np.abs(old_delta).mean()),max_abs=float(np.abs(old_delta).max()),
            relative_l2=float(np.linalg.norm(old_delta)/np.linalg.norm(gold)),compiled_mil_sha256=sha(a.legacy_coreml/"model.mil"))
    (a.out/"receipt.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
