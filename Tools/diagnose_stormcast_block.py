"""Expose selected tokens through the complete first StormCast transformer block."""
import argparse
import json
from pathlib import Path
import subprocess
from unittest.mock import patch

import numpy as np
import torch
from coreai_torch import TorchConverter,get_decomp_table
from physicsnemo.nn.module import dit_layers
from coreai_stormcast import restore,StormGraph
from stormcast_modulation import separate_modulation
from coreai_local_attention import make_kernel,call_kernel
from check_corrdiff_checkpoint import attention_kernel
from check_coreai_corrdiff_regression import sha


class Probes(StormGraph):
    def __init__(self,net,natten):
        super().__init__(net,natten,grid=(256,448),kernel=31,group=64)
        self.register_buffer("sites",torch.tensor([0,447,448,448*128+224,256*448-1],dtype=torch.int32))

    def forward(self,state,sigma,weather,clock):
        dit=self.model.model.model
        cin,noise,cout,skip=self.model.compute_coefficients(sigma.reshape(1,1,1,1))
        feature=torch.cat((cin*state,weather),dim=1)
        patches=dit.tokenizer.x_embedder(feature).flatten(2).transpose(1,2)
        tokens=dit.tokenizer(feature)
        c=dit.conditioning_embedder(noise.flatten(),condition=clock)
        block=dit.blocks[0]
        att_shift,att_scale,att_gate,mlp_shift,mlp_scale,mlp_gate=block.adaptive_modulation(c).chunk(6,dim=1)
        norm=block.pre_attention_norm(tokens)
        mod=block.modulation(norm,att_scale,att_shift)
        att=block.attention(mod,**dit.attn_kwargs_forward)
        x=(tokens+att*att_gate.unsqueeze(1) if getattr(self,"split_residual",False)
           else torch.addcmul(tokens,att_gate.unsqueeze(1),att))
        ff=block.linear(block.modulation(block.pre_mlp_norm(x),mlp_scale,mlp_shift))
        y=(x+ff*mlp_gate.unsqueeze(1) if getattr(self,"split_residual",False)
           else torch.addcmul(x,mlp_gate.unsqueeze(1),ff))
        def pick(z):return torch.index_select(z,1,self.sites).flatten()
        return torch.cat([cin.flatten(),noise.flatten(),cout.flatten(),skip.flatten(),c.flatten(),
                          *[pick(z) for z in (patches,tokens,norm,mod,att,x,ff,y)]])


class AllBlocks(torch.nn.Module):
    def __init__(self,net,sites,op):
        super().__init__()
        self.model=net
        self.register_buffer("sites",sites)
        self.register_buffer("pixels",(sites//448)*4*1792+(sites%448)*4)
        self.op=op

    def local(self,q,k,v,kernel_size):
        assert kernel_size==31
        return call_kernel(self.op,q,k,v)

    def forward(self,state,sigma,weather,clock):
        dit=self.model.model.model
        cin,noise,cout,skip=self.model.compute_coefficients(sigma.reshape(1,1,1,1))
        tokens=dit.tokenizer(torch.cat((cin*state,weather),dim=1))
        c=dit.conditioning_embedder(noise.flatten(),condition=clock)
        def pick(x):return torch.index_select(x,1,self.sites).flatten()
        probes=[pick(tokens)]
        for block in dit.blocks:
            tokens=block(tokens,c,attn_kwargs=dit.attn_kwargs_forward)
            probes.append(pick(tokens))
        y=skip*state+cout*dit.detokenizer(tokens,c)
        # Gather the upper-left physical pixel of each selected 4x4 patch.
        probes.append(y.flatten(2).index_select(2,self.pixels).flatten())
        return torch.cat(probes)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("checkpoint","natten","client","inputs","out"):p.add_argument(n,type=Path)
    p.add_argument("--broadcast-example",action="store_true",help="Trace with shared zero-stride spatial placeholders used by the original full export")
    p.add_argument("--all-blocks-metal",action="store_true")
    p.add_argument("--first-block-metal",action="store_true")
    p.add_argument("--separate-modulation",action="store_true")
    p.add_argument("--split-residual",action="store_true")
    p.add_argument("--high-noise",action="store_true")
    p.add_argument("--existing-asset",type=Path,help="Run an existing diagnostic asset of the selected architecture")
    a=p.parse_args();a.out.mkdir();torch.set_num_threads(2)
    net,_,record=restore(a.checkpoint)
    converter=TorchConverter()
    if a.all_blocks_metal or a.first_block_metal:
        kernel=make_kernel(256,448,12,31,attention_kernel(a.natten,"cpu",(256,448),31))
        converter.register_custom_kernels([kernel])
        if a.all_blocks_metal:
            graph=AllBlocks(net,torch.tensor([0,447,448,448*128+224,256*448-1],dtype=torch.int32),kernel).eval()
        else:
            graph=Probes(net,a.natten).eval()
            graph.local=lambda q,k,v,kernel_size: call_kernel(kernel,q,k,v)
    else:
        graph=Probes(net,a.natten).eval()
    def load(name,channels):
        return torch.from_numpy(np.memmap(a.inputs/name,mode="c",dtype="<f4",shape=(1,channels,1024,1792)))
    inputs=(load("state.f32",99),torch.tensor([8.] if a.high_noise else [.5]),load("condition.f32",129),torch.tensor([[0.,1.]] if a.high_noise else [[.625,-.375]]))
    with torch.inference_mode(),patch.object(dit_layers,"_na2d_func",attention_kernel(a.natten,"mps",(256,448),31)):
        gold=graph.to("mps")(*(v.to("mps") for v in inputs)).cpu().numpy()
    graph.cpu()
    graph.split_residual=a.split_residual
    if a.separate_modulation:separate_modulation(graph.model.model.model)
    np.save(a.out/"pytorch.npy",gold)
    asset=a.existing_asset
    if asset is None:
        with torch.no_grad(),patch.object(dit_layers,"_na2d_func",graph.local):
            sample=inputs
            if a.broadcast_example:
                zero=torch.zeros(1,1,1,1)
                sample=(zero.expand_as(inputs[0]),inputs[1],zero.expand_as(inputs[2]),inputs[3])
            ep=torch.export.export(graph,sample).run_decompositions(get_decomp_table())
            asset=a.out/"StormCast-first-block.aimodel"
            converter.add_exported_program(ep,input_names=["state","sigma","weather","clock"],output_names=["probes"]).to_coreai().save_asset(asset)
    subprocess.run([a.client.resolve(),asset,a.inputs/"state.f32",a.inputs/"condition.f32",a.out/"output.f32","--high-sigma-probes" if a.high_noise else "--probes"],check=True)
    y=np.fromfile(a.out/"output.f32","<f4")
    if y.shape!=gold.shape or not np.isfinite(y).all(): raise ValueError("Invalid probe result")
    offset=0;rows=[]
    fields=([("tokens_with_position",5*768)]+[(f"block_{i}",5*768) for i in range(16)]+[("prediction",5*99)]
            if a.all_blocks_metal else [("edm",4),("conditioning_embedding",768)]+[(s,5*768) for s in
            ("patch_projection","tokens_with_position","normalized_tokens","attention_input","attention_output","attention_residual","mlp_output","block_output")])
    for name,n in fields:
        ref=gold[offset:offset+n].astype("d")
        delta=y[offset:offset+n]-ref
        rows.append(dict(stage=name,count=n,max_abs=float(abs(delta).max()),mae=float(abs(delta).mean()),
                         relative_l2=float(np.linalg.norm(delta)/max(np.linalg.norm(ref),1e-12))))
        offset+=n
    assert offset==len(y)
    np.save(a.out/"pytorch.npy",gold)
    result=dict(checkpoint_sha256=record["sha256"],input_sha256=[sha(a.inputs/f) for f in ("state.f32","condition.f32")],
                sigma=float(inputs[1].item()),clock=inputs[3].tolist(),asset_main_sha256=sha(asset/"main.mlirb"),all_blocks_metal=a.all_blocks_metal,first_block_metal=a.first_block_metal,split_residual=a.split_residual,separate_modulation=a.separate_modulation,broadcast_trace_example=a.broadcast_example,probe_token_ids=graph.sites.tolist(),precision="FP32",synthetic=True,stages=rows)
    (a.out/"receipt.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
