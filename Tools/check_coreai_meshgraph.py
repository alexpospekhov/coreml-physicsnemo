"""Export the trained vortex-shedding MeshGraphNet with caller-supplied connectivity."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from coreai_torch import TorchConverter, get_decomp_table
from meshgraph_reference import NGC_SHA, load_ngc
from vortex_meshgraph import Dataset, digest, setup


class TensorGraph(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self,nodes,edges,senders,receivers,incoming):
        n = self.net.node_encoder(nodes)
        e = self.net.edge_encoder(edges)
        blocks = self.net.processor.processor_layers
        for i in range(0,len(blocks),2):
            pair = torch.cat((e,torch.index_select(n,0,senders),torch.index_select(n,0,receivers)),dim=1)
            e = e + blocks[i].edge_mlp.model(pair)
            padded = torch.cat((e,torch.zeros_like(e[:1])),dim=0)
            summed = torch.index_select(padded,0,incoming.reshape(-1)).reshape(n.shape[0],incoming.shape[1],-1).sum(1)
            n = n + blocks[i+1].node_mlp.model(torch.cat((summed,n),dim=1))
        return self.net.node_decoder(n)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("root","client","out"):parser.add_argument(name,type=Path)
    args=parser.parse_args()
    args.out.mkdir()
    torch.set_num_threads(2)
    data,g,stats,types,mask=setup(args.root)
    net,_,_=load_ngc(args.root/"ngc.zip")
    model=TensorGraph(net).eval()
    src,dst=g.edge_index.int().contiguous()
    degree=dst.long().bincount(minlength=g.num_nodes)
    incoming=torch.full((g.num_nodes,int(degree.max())),len(dst),dtype=torch.int32)
    cursor=[0]*g.num_nodes
    for edge,node in enumerate(dst.tolist()):
        incoming[node,cursor[node]]=edge
        cursor[node]+=1
    assert sorted(incoming[incoming!=len(dst)].tolist())==list(range(len(dst)))
    asset=args.out/"MeshGraphNet-Cylinder.aimodel"
    rows=[]
    with torch.inference_mode():
        for frame in (0,149,299):
            velocity=torch.from_numpy(data["velocity"][frame])
            nodes=torch.cat((Dataset.normalize_node(velocity,stats["velocity_mean"],stats["velocity_std"]),types),dim=1)
            inputs=(nodes,g.edge_attr,src,dst,incoming)
            gold=net(nodes,g.edge_attr,g)
            explicit=model(*inputs)
            torch.testing.assert_close(explicit,gold,rtol=2e-4,atol=3e-5)
            if not rows:
                ep=torch.export.export(model,inputs).run_decompositions(get_decomp_table())
                TorchConverter().add_exported_program(ep,input_names=["nodes","edges","senders","receivers","incoming"],
                                                     output_names=["prediction"]).to_coreai().save_asset(asset)
                with (args.out/"inspect.json").open("w") as stream:
                    subprocess.run(["xcrun","coreai-build","inspect",asset,"--ops","--json"],stdout=stream,check=True)
            names=["nodes.f32","edges.f32","senders.i32","receivers.i32","incoming.i32"]
            for x,name in zip(inputs,names,strict=True):x.contiguous().numpy().tofile(args.out/name)
            output=args.out/f"frame-{frame}.f32"
            subprocess.run([args.client.resolve(),asset,args.out,output],check=True)
            pred=torch.from_numpy(np.fromfile(output,"<f4").reshape(gold.shape))
            torch.testing.assert_close(pred,gold,atol=3e-5,rtol=2e-4)
            def decode(y):
                v=velocity+torch.where(mask,Dataset.denormalize(y[:,:2],stats["velocity_diff_mean"],stats["velocity_diff_std"]),0)
                p=Dataset.denormalize(y[:,2:],stats["pressure_mean"],stats["pressure_std"])
                return torch.cat((v,p),1)
            actual=decode(pred)
            target=torch.cat((torch.from_numpy(data["velocity"][frame+1]),torch.from_numpy(data["pressure"][frame+1])),dim=1)
            rows.append(dict(frame=frame,next_frame=frame+1,source_adapter_max_abs=(explicit-gold).abs().max().item(),
                max_abs_vs_pytorch=(pred-gold).abs().max().item(),mae_vs_pytorch=(actual-decode(gold)).abs().mean(0).tolist(),
                mae_vs_simulation=(actual-target).abs().mean(0).tolist(),input_sha256={name:digest(args.out/name) for name in names},output_sha256=digest(output)))
    info=json.loads((args.root/"test/prefix.json").read_text())
    result=dict(atol=3e-5,rtol=2e-4,checkpoint_archive_sha256=NGC_SHA,split="test",record=info["records"][0],nodes=g.num_nodes,edges=len(src),
        max_indegree=incoming.shape[1],parameters=sum(p.numel() for p in net.parameters()),normalization="reconstructed from 400 training trajectories",
        channel_order=["velocity_x","velocity_y","pressure"],units="simulation dataset units",dt=0.01,
        stats_sha256=digest(args.root/"reconstructed-stats.json"),client_sha256=digest(args.client),
        asset_files={str(f.relative_to(asset)):digest(f) for f in sorted(asset.rglob("*")) if f.is_file()},cases=rows)
    (args.out/"receipt.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
