"""MeshGraphNet PyG oracle and verified migration of NVIDIA's 2023 vortex-shedding weights."""
import argparse
import hashlib
import inspect
import io
import json
import re
import zipfile
from pathlib import Path

import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from safetensors.torch import save_file
from physicsnemo.models.meshgraphnet import MeshGraphKAN, MeshGraphNet
from fno_reference import encoded,write

NGC_SHA="5391bb826448871608722f4e58d476a3205bcb39582a2a42e6a6ea29c5b0f710"
MAP=dict(input_dim_nodes="nodeInputs",input_dim_edges="edgeInputs",output_dim="outputs",
         processor_size="rounds",hidden_dim_processor="width",hidden_dim_node_encoder="nodeEncoderWidth",
         num_layers_node_encoder="nodeEncoderLayers",hidden_dim_edge_encoder="edgeEncoderWidth",
         num_layers_edge_encoder="edgeEncoderLayers",hidden_dim_node_decoder="decoderWidth",
         num_layers_node_decoder="decoderLayers",num_layers_node_processor="nodeUpdateLayers",
         num_layers_edge_processor="edgeUpdateLayers",mlp_activation_fn="activation",aggregation="aggregation",
         do_concat_trick="splitEdgeProjection")


def configuration(cfg, model_class=MeshGraphNet):
    bound=inspect.signature(model_class.__init__).bind(None,**cfg);bound.apply_defaults()
    result={v:bound.arguments[k] for k,v in MAP.items()}
    if model_class is MeshGraphKAN:
        result["nodeHarmonics"]=bound.arguments["num_harmonics"]
    return result


def export(cfg,model,path):
    cls=type(model)
    if cls not in (MeshGraphNet,MeshGraphKAN):
        raise ValueError(f"Unsupported graph model {cls}")
    save_file({k:t.detach().contiguous() for k,t in model.named_parameters()},str(path),
              metadata={"schema":f"PhysicsNeMo.{cls.__name__}.1","configuration":json.dumps(configuration(cfg,cls),sort_keys=True)})


def load_ngc(path):
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=NGC_SHA:raise ValueError("Unexpected NGC archive")
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        legacy=torch.load(io.BytesIO(archive.read("vortex_shedding_mgn/model.pt")),weights_only=True,map_location="cpu")["model_state_dict"]
    cfg=dict(input_dim_nodes=6,input_dim_edges=3,output_dim=3)
    model=MeshGraphNet(**cfg).eval()
    modern={}
    for name,t in legacy.items():
        if name=="device_buffer" and t.numel()==0: continue
        key=name.replace(".mlp.",".model.")
        hit=re.fullmatch(r"processor\.(edge|node)_blocks\.(\d+)\.\1_mlp\.(\d+)\.(weight|bias)",name)
        if hit:
            kind,i,layer,param=hit.groups()
            key=f"processor.processor_layers.{2*int(i)+int(kind=='node')}.{kind}_mlp.model.{layer}.{param}"
            if (kind,layer,param)==("edge","0","weight"):
                src,dst,edge=t.chunk(3,dim=1)
                t=torch.cat([edge,src,dst],dim=1)
        if key in modern:raise ValueError("Duplicate migrated parameter: "+key)
        modern[key]=t
    model.load_state_dict(modern,strict=True)
    return model,legacy,cfg


def legacy_forward(state,n,e,ij):
    """Evaluate original state/key order per NVIDIA Modulus v0.1.0 without renaming any weights."""
    def mlp(x,key,norm):
        for i in (0,2,4):
            x=F.linear(x,state[f"{key}.{i}.weight"],state[f"{key}.{i}.bias"])
            if i<4:x=F.relu(x)
        return F.layer_norm(x,(x.shape[-1],),state[key+".5.weight"],state[key+".5.bias"]) if norm else x
    n=mlp(n,"node_encoder.mlp",True);e=mlp(e,"edge_encoder.mlp",True)
    for i in range(15):
        e=e+mlp(torch.cat([n[ij[0]],n[ij[1]],e],1),f"processor.edge_blocks.{i}.edge_mlp",True)
        agg=torch.zeros_like(n).index_add(0,ij[1],e)
        n=n+mlp(torch.cat([agg,n],1),f"processor.node_blocks.{i}.node_mlp",True)
    return mlp(n,"node_decoder.mlp",False)


def case(out,tag,cfg,sources,destinations,seed,model_class=MeshGraphNet):
    torch.manual_seed(seed)
    m=model_class(**cfg).eval()
    n=torch.randn(8,cfg["input_dim_nodes"],requires_grad=True)
    e=torch.randn(len(sources),cfg["input_dim_edges"],requires_grad=True)
    ij=torch.tensor([sources,destinations],dtype=torch.long)
    graph=Data(edge_index=ij,num_nodes=len(n))
    y=m(n,e,graph);q=torch.randn_like(y)/y.numel()**.5
    loss=(y*q).sum();loss.backward()
    dn=torch.randn_like(n);de=torch.randn_like(e)
    with torch.no_grad():
        eps=1e-3
        fd=(((m(n+eps*dn,e+eps*de,graph)-m(n-eps*dn,e-eps*de,graph))*q).sum()/(2*eps)).item()
        ad=((n.grad*dn).sum()+(e.grad*de).sum()).item()
        # Smooth controls carry the independent finite-difference check.
        if cfg["mlp_activation_fn"]!="relu" and abs(ad-fd)>0.003+0.012*abs(ad):
            raise ValueError(f"Directional derivative mismatch {tag}: {ad}, {fd}")
        perm=torch.randperm(len(sources));permuted=m(n,e[perm],Data(edge_index=ij[:,perm],num_nodes=len(n)))
        torch.testing.assert_close(permuted,y,rtol=2e-4,atol=5e-6)
    folder=out/tag;folder.mkdir()
    export(cfg,m,folder/"state.safetensors")
    ref=dict(prediction=encoded(y),loss=encoded(loss),nodeGradient=encoded(n.grad),edgeGradient=encoded(e.grad),
             parameterGradients={k:encoded(t.grad) for k,t in m.named_parameters()})
    req=dict(nodes=encoded(n),edges=encoded(e),sources=sources,destinations=destinations,cotangent=encoded(q))
    return dict(name=tag,rawConfig=cfg,config=configuration(cfg,model_class),referenceSHA256=write(folder/"reference.json",ref),
                inputSHA256=write(folder/"input.json",req),directionalError=abs(fd-ad))


def main():
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="op",required=True)
    ref=sub.add_parser("reference");ref.add_argument("output",type=Path)
    ref.add_argument("--kan",action="store_true",help="Generate MeshGraphKAN Fourier encoder controls")
    conv=sub.add_parser("convert-ngc");conv.add_argument("source",type=Path);conv.add_argument("output",type=Path)
    conv=sub.add_parser("convert");conv.add_argument("source",type=Path);conv.add_argument("sha256");conv.add_argument("output",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    if a.output.exists():raise ValueError("Choose a new destination")
    if a.op=="convert-ngc":
        model,legacy,cfg=load_ngc(a.source)
        torch.manual_seed(1493)
        n=torch.randn(24,6);e=torch.randn(92,3);ij=torch.randint(24,(2,92))
        with torch.no_grad():
            old=legacy_forward(legacy,n,e,ij);new=model(n,e,Data(edge_index=ij,num_nodes=24))
            torch.testing.assert_close(new,old,rtol=2e-4,atol=2e-5)
        export(cfg,model,a.output)
        print("Strict migration, maximum legacy-v2 difference",float((old-new).abs().max()))
        return
    if a.op=="convert":
        raw=a.source.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=a.sha256:raise ValueError("Wrong checkpoint checksum")
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            args=json.loads(z.read("args.json"))
            classes={c.__name__:c for c in (MeshGraphNet,MeshGraphKAN)}
            if args["__name__"] not in classes:raise ValueError("Wrong class")
            cfg=args["__args__"];model=classes[args["__name__"]](**cfg).eval()
            model.load_state_dict(torch.load(io.BytesIO(z.read("model.pt")),weights_only=True,map_location="cpu"))
        export(cfg,model,a.output);return
    a.output.mkdir(parents=True)
    src=[0,1,1,1,2,4,5,6,6];dst=[1,0,2,2,2,5,4,6,5]
    rows=[]
    for i,(split,agg,act,edges) in enumerate([(False,"sum","relu",True),(False,"mean","silu",True),
                                               (True,"sum","tanh",True),(True,"mean","gelu",True),
                                               (False,"sum","silu",False)]):
        cfg=dict(input_dim_nodes=4,input_dim_edges=3,output_dim=2,processor_size=2,
                 hidden_dim_processor=8,hidden_dim_node_encoder=11,hidden_dim_edge_encoder=7,
                 num_layers_node_encoder=1,num_layers_edge_encoder=2,hidden_dim_node_decoder=9,
                 num_layers_node_decoder=2,num_layers_node_processor=3,num_layers_edge_processor=2,
                 aggregation=agg,mlp_activation_fn=act,do_concat_trick=split)
        tag=f"{'split' if split else 'concat'}-{agg}" if edges else "empty"
        if a.kan:
            cfg["num_harmonics"]=(1,3,5,7,4)[i]
        rows.append(case(a.output,tag,cfg,src if edges else [],dst if edges else [],1493+i,
                         MeshGraphKAN if a.kan else MeshGraphNet))
    write(a.output/"manifest.json",dict(cases=rows,atol=5e-6,rtol=8e-5))
    print(len(rows),"reference cases")


if __name__=="__main__":main()
