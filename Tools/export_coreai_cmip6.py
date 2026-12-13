"""Export the full-resolution CMIP6 regression or EDM model using the publisher's weights."""
import argparse
import json
import math
from pathlib import Path
import subprocess

import torch
from coreai_torch import TorchConverter,get_decomp_table
from cmip6_checkpoint import SHA,restore


class Regression(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
    def forward(self,weather):
        return self.net(torch.zeros_like(weather[:,:75]),weather)


class Diffusion(torch.nn.Module):
    def __init__(self,net):
        super().__init__()
        self.net=net
    def forward(self,state,sigma,condition):
        return self.net(state,condition,sigma)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("kind",choices=sorted(SHA))
    a=p.parse_args();a.output.mkdir()
    torch.set_num_threads(2)
    model,cfg,delta=restore(a.checkpoint,a.kind)
    h,w=cfg["img_resolution"];cin,cout=cfg["img_in_channels"]-cfg["N_grid_channels"],cfg["img_out_channels"]
    # Shape-only samples for tracing; independent numerical evaluation uses populated inputs.
    weather=torch.zeros(1,1,1,1).expand(1,cin,h,w)
    if a.kind=="regression":
        wrapper=Regression(model);inputs=(weather,);names=["weather"]
    else:
        wrapper=Diffusion(model);inputs=(torch.zeros_like(weather[:,:cout]),torch.ones(1),weather);names=["state","sigma","condition"]
    with torch.no_grad():
        ep=torch.export.export(wrapper.eval(),inputs).run_decompositions(get_decomp_table())
        # Keep the source variance correction when lowering the centered sum of squares
        # because the Core AI converter does not lower aten.var.correction directly.
        for node in list(ep.graph.nodes):
            if node.target != torch.ops.aten.var.correction:continue
            correction=node.kwargs.get("correction",1)
            data,axes=node.args
            with ep.graph.inserting_before(node):
                mean=ep.graph.call_function(torch.ops.aten.mean.dim,(data,axes,True))
                diff=ep.graph.call_function(torch.ops.aten.sub.Tensor,(data,mean))
                square=ep.graph.call_function(torch.ops.aten.mul.Tensor,(diff,diff))
                count=math.prod(data.meta["val"].shape[i] for i in axes)
                if correction>=count: raise ValueError("Undefined corrected variance")
                total=ep.graph.call_function(torch.ops.aten.sum.dim_IntList,(square,axes,node.kwargs.get("keepdim",False)))
                variance=ep.graph.call_function(torch.ops.aten.mul.Tensor,(total,1.0/(count-correction)))
                total.meta.update(node.meta)
                for new,val in [(mean,data.meta["val"].mean(axes,keepdim=True)),(diff,data.meta["val"]),
                                (square,data.meta["val"]),(variance,node.meta["val"])]:
                    new.meta.update(node.meta);new.meta["val"]=val
            node.replace_all_uses_with(variance)
            ep.graph.erase_node(node)
        ep.graph.lint();ep.graph_module.recompile()
        print("FX graph captured",flush=True)
        asset=a.output/f"CorrDiff-CMIP6-{a.kind.title()}.aimodel"
        TorchConverter().add_exported_program(ep,input_names=names,output_names=["estimate"]).to_coreai().save_asset(asset)
    with (a.output/"inspect.json").open("w") as stream:
        subprocess.run(["xcrun","coreai-build","inspect",asset,"--ops","--json"],check=True,stdout=stream)
    report=dict(kind=a.kind,checkpoint_sha256=SHA[a.kind],config=cfg,positional_buffer_max_delta_before_restore=delta,
                parameters=sum(p.numel() for p in model.parameters()))
    # sigma_max is +infinity in the original EDM metadata.
    report["config"]={k:("Infinity" if v==float("inf") else v) for k,v in cfg.items()}
    (a.output/"export.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
