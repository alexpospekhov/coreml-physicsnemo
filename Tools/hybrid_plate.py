"""Paired graph conformance on three frames of the publisher's first deforming_plate test record."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file, save_file
from tfrecord import example_pb2
from physicsnemo.models.meshgraphnet import HybridMeshGraphNet
from cylinder_flow_records import read_record
from hybrid_meshgraph_reference import export

REVISION="7e08f49f0af9af547f5834abbdcb7c486e2a4f32"
URL="https://storage.googleapis.com/dm-meshgraphnets/deforming_plate/test.tfrecord?generation=1622065270971019"
META_URL="https://storage.googleapis.com/dm-meshgraphnets/deforming_plate/meta.json?generation=1622065139913840"
META_SHA="41be3cd0a9f2ac587ccaba7f4ef4d0830a0323b3dc6ecc1fd389b42d06513ab1"
RECORD_SHA="b99afffd3a87d66545fbb80b39a6616253526b47caf7b764dcb98d9098ac3ecb"


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def fetch(folder):
    folder.mkdir(parents=True,exist_ok=True)
    dest=folder/"test-first.tfrecord"
    if not dest.exists():
        hdr=subprocess.check_output(["curl","-fsSL","--range","0-11","--max-filesize","12",URL])
        size=struct.unpack("<QI",hdr)[0]+16
        if not 16<=size<100_000_000:raise ValueError("Unexpected record size")
        tmp=dest.with_suffix(".part")
        subprocess.run(["curl","-fsSL","--retry","3","--range",f"0-{size-1}","--max-filesize",str(size),"-o",tmp,URL],check=True)
        if digest(tmp)!=RECORD_SHA:raise ValueError("Source test record checksum mismatch")
        tmp.replace(dest)
    if digest(dest)!=RECORD_SHA:raise ValueError("Unexpected test record checksum")
    meta=folder/"meta.json"
    if not meta.exists():
        subprocess.run(["curl","-fsSL",META_URL,"-o",meta],check=True)
    if digest(meta)!=META_SHA:raise ValueError("Changed dataset metadata")
    with dest.open("rb") as f:
        raw=read_record(f)
        if f.read(1):raise ValueError("Multiple records")
    spec=json.loads(meta.read_text());record=example_pb2.Example.FromString(raw[12:-4]).features.feature
    required={"cells","mesh_pos","world_pos","node_type","stress"}
    if set(record)!=required or spec["trajectory_length"]!=400 or spec["simulator"]!="comsol":
        raise ValueError("Unexpected dataset schema")
    arrays={k:np.frombuffer(record[k].bytes_list.value[0],v["dtype"]).reshape(v["shape"]).copy() for k,v in spec["features"].items()}
    return spec,arrays


def prepare(upstream, folder):
    if subprocess.check_output(["git","-C",upstream,"rev-parse","HEAD"],text=True).strip()!=REVISION:
        raise ValueError("Wrong PhysicsNeMo revision")
    example_dir=upstream/"examples/structural_mechanics/deforming_plate"
    sys.path.insert(0,str(example_dir))
    from deforming_plate_dataset import DeformingPlateDataset as D
    from helpers import add_world_edges
    spec,data=fetch(folder)
    torch.manual_seed(1493)
    cfg=dict(input_dim_nodes=3,input_dim_edges=8,output_dim=4,processor_size=15,hidden_dim_processor=128)
    model=HybridMeshGraphNet(**cfg).eval()
    export(cfg,model,folder/"seeded-model.safetensors")
    g=D.create_graph(*D.cell_to_adj(data["cells"][0]))
    ref=data["mesh_pos"][0]
    g=D.add_edge_features(g,ref)
    g.x=D._one_hot_encode(torch.from_numpy(data["node_type"][0]).to(torch.uint8)).float()
    mean=torch.tensor([.01,-.02,.03,.01]);std=torch.tensor([.1,.2,.3,.05])
    g.edge_attr=(g.edge_attr-mean)/std
    stats=folder/"control-stats.json";stats.write_text(json.dumps(dict(edge_mean=mean.tolist(),edge_std=std.tolist())))
    rows=[]
    for frame in (0,199,399):
        g.world_pos=torch.from_numpy(data["world_pos"][frame])
        gg,mesh,world=add_world_edges(g,world_edge_radius=spec["collision_radius"],edge_stats_path=str(stats))
        mesh_ix=gg.edge_index[:,:len(mesh)].int().contiguous()
        world_ix=gg.edge_index[:,len(mesh):].int().contiguous()
        with torch.inference_mode():y=model(g.x,mesh,world,gg)
        inputs=dict(nodes=g.x,mesh_index=mesh_ix,world_index=world_ix,mesh_edges=mesh,world_edges=world)
        save_file(inputs,str(folder/f"packed-{frame}.safetensors"))
        save_file(dict(nodes=g.x,mesh_index=mesh_ix,reference=torch.from_numpy(ref),current=g.world_pos,
                       radius=torch.tensor(spec["collision_radius"]),mean=mean,std=std),str(folder/f"raw-{frame}.safetensors"))
        np.save(folder/f"expected-{frame}.npy",y.numpy())
        rows.append(dict(frame=frame,nodes=len(g.x),meshEdges=len(mesh),worldEdges=len(world),
                         packedSHA256=digest(folder/f"packed-{frame}.safetensors"),
                         rawSHA256=digest(folder/f"raw-{frame}.safetensors"),outputSHA256=digest(folder/f"expected-{frame}.npy")))
    info=dict(url=URL,recordSHA256=RECORD_SHA,metaSHA256=digest(folder/"meta.json"),split="test",record=0,
              tetrahedra=len(data["cells"][0]),radius=spec["collision_radius"],weights="initialized",seed=1493,
              torch=torch.__version__,configuration=cfg,modelSHA256=digest(folder/"seeded-model.safetensors"),
              statistics="fixed control values; no physical-accuracy test",atol=3e-5,rtol=2e-4,cases=rows)
    (folder/"reference.json").write_text(json.dumps(info,indent=2,allow_nan=False)+"\n")
    print([(r["frame"],r["meshEdges"],r["worldEdges"]) for r in rows],flush=True)


def radius_controls(client,model):
    # Half-unit coordinates and radii are exactly representable in FP32.
    positions=torch.tensor([[-1,0,0],[-.5,0,0],[0,0,0],[0,0,0],[.5,0,0],[2,0,0]],dtype=torch.float32)
    mesh=torch.tensor([[0,1],[1,0]],dtype=torch.int32)
    nodes=torch.eye(3).repeat(2,1)
    mesh_pairs=set(map(tuple,mesh.T.tolist()))
    tested={}
    with tempfile.TemporaryDirectory() as tmp:
        tmp=Path(tmp)
        for name,xyz,radius in [("at-radius",positions,.5),("coincident",(positions*2),.25),
                                ("empty",torch.arange(18,dtype=torch.float32).reshape(6,3),.001)]:
            expected={(i,j) for i in range(len(xyz)) for j in range(len(xyz))
                      if i!=j and (i,j) not in mesh_pairs and (xyz[i]-xyz[j]).square().sum().item()<=radius**2}
            inp=tmp/"inputs.safetensors";out=tmp/"result.safetensors"
            save_file(dict(nodes=nodes,mesh_index=mesh,reference=positions.clone(),current=xyz,radius=torch.tensor(radius),
                           mean=torch.zeros(4),std=torch.ones(4)),str(inp))
            subprocess.run([client,"hybrid-contact",model,inp,out,"cpu"],check=True)
            result=load_file(out);pairs=result["world_index"].T.tolist()
            if set(map(tuple,pairs))!=expected or len(pairs)!=len(expected):raise ValueError(f"Failed {name} contacts")
            if not torch.isfinite(result["prediction"]).all():raise ValueError("Nonfinite contact prediction")
            tested[name]=len(pairs)
    return tested


def compare(a):
    f=a.folder;doc=json.loads((f/"reference.json").read_text())
    if digest(f/"seeded-model.safetensors")!=doc["modelSHA256"]:raise ValueError("Changed state")
    for case in doc["cases"]:
        frame=case["frame"];packed=f/f"packed-{frame}.safetensors";raw=f/f"raw-{frame}.safetensors"
        expected=f/f"expected-{frame}.npy"
        for path,key in [(packed,"packedSHA256"),(raw,"rawSHA256"),(expected,"outputSHA256")]:
            if digest(path)!=case[key]:raise ValueError("Changed control")
        oracle=np.load(expected,allow_pickle=False)
        with tempfile.TemporaryDirectory(dir=f) as tmp:
            out=Path(tmp)/"pred.npy"
            subprocess.run([a.client.resolve(),"hybrid-predict",f/"seeded-model.safetensors",packed,out,"gpu"],check=True)
            native=np.load(out,allow_pickle=False)
            np.testing.assert_allclose(native,oracle,atol=doc["atol"],rtol=doc["rtol"])
            case["packedMaxAbs"]=float(np.abs(native-oracle).max())
            if a.contacts:
                out=Path(tmp)/"from-geometry.safetensors"
                subprocess.run([a.client.resolve(),"hybrid-contact",f/"seeded-model.safetensors",raw,out,"gpu"],check=True)
                got=load_file(out);ref=load_file(packed)
                def order(ix):return np.lexsort((ix[1].numpy(),ix[0].numpy()))
                i=order(ref["world_index"]);j=order(got["world_index"])
                np.testing.assert_array_equal(got["world_index"][:,j],ref["world_index"][:,i])
                for key,s,t in [("mesh_edges",got["mesh_edges"],ref["mesh_edges"]),("world_edges",got["world_edges"][j],ref["world_edges"][i])]:
                    np.testing.assert_allclose(s,t,atol=2e-6,rtol=2e-6)
                    case[key+"MaxAbs"]=float((s-t).abs().max())
                inferred=got["prediction"].numpy()
                np.testing.assert_allclose(inferred,oracle,atol=doc["atol"],rtol=doc["rtol"])
                case.update(nativeConnectivityExact=True,rawMaxAbs=float(np.abs(inferred-oracle).max()))
    if a.contacts:doc["radiusControls"]=radius_controls(a.client.resolve(),f/"seeded-model.safetensors")
    doc["clientSHA256"]=digest(a.client)
    with a.receipt.open("x") as out:json.dump(doc,out,indent=2,allow_nan=False);out.write("\n")
    print("Passed",len(doc["cases"]),"real mesh frames, native contacts:",a.contacts)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="action",required=True)
    q=sub.add_parser("prepare");q.add_argument("upstream",type=Path);q.add_argument("folder",type=Path)
    q=sub.add_parser("compare");q.add_argument("client",type=Path);q.add_argument("folder",type=Path);q.add_argument("receipt",type=Path)
    q.add_argument("--contacts",action="store_true")
    a=p.parse_args();torch.set_num_threads(2)
    if a.action=="prepare":prepare(a.upstream.resolve(),a.folder)
    else:compare(a)
