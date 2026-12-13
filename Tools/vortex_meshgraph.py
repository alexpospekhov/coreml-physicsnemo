"""Validate MeshGraphNet on the first cylinder_flow test trajectory with training-only statistics."""
import argparse
import hashlib
import json
from pathlib import Path
import csv
import subprocess
import tempfile

import numpy as np
import torch
from tfrecord import example_pb2
from safetensors.torch import save_file
from physicsnemo.datapipes.gnn.vortex_shedding_dataset import VortexSheddingDataset as Dataset
from meshgraph_reference import load_ngc
from cylinder_flow_records import read_record

STEPS=(1,4,16)
STARTS=(0,299)


def digest(file):
    with file.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def example(root,split,item,meta):
    path=root/split/f"{item['index']:04}.tfrecord"
    with path.open("rb") as f:
        raw=read_record(f)
        if f.read(1) or hashlib.sha256(raw).hexdigest()!=item["sha256"]:raise ValueError("Record changed")
    features=example_pb2.Example.FromString(raw[12:-4]).features.feature
    return {k:np.frombuffer(features[k].bytes_list.value[0],dtype=spec["dtype"]).reshape(spec["shape"]).copy()
            for k,spec in meta["features"].items()}


def graph(data):
    src,dst=Dataset.cell_to_adj(data["cells"][0])
    g=Dataset.add_edge_features(Dataset.create_graph(src,dst),data["mesh_pos"][0])
    g.num_nodes=len(data["node_type"][0])
    return g


def statistics(root,meta):
    items=json.loads((root/"train/prefix.json").read_text())["records"]
    if len(items)!=400 or [v["index"] for v in items]!=list(range(400)):raise ValueError("Unexpected training prefix")
    torch.manual_seed(1493)
    means={};squares={}
    for item in items:
        data=example(root,"train",item,meta);g=graph(data)
        vel=torch.from_numpy(data["velocity"][:300])
        old=vel[:-1].clone()
        diff=vel[1:]-vel[:-1]
        mask=torch.tensor(data["node_type"][0]==0)
        old,diff=Dataset._add_noise(old,diff,.02,mask)
        for k,v in dict(edge=g.edge_attr,velocity=old,velocity_diff=diff,pressure=torch.from_numpy(data["pressure"][1:300])).items():
            axes=tuple(range(v.ndim-1))
            means[k]=means.get(k,0)+v.mean(axes)/len(items)
            squares[k]=squares.get(k,0)+v.square().mean(axes)/len(items)
    result={}
    for k,m in means.items():
        sd=(squares[k]-m.square()).sqrt()
        if not torch.all(torch.isfinite(sd) & (sd>0)):raise ValueError("Invalid stats")
        result[k+"_mean"]=m.tolist(); result[k+"_std"]=sd.tolist()
    record=dict(statistics=result,trainingPrefixSHA256=digest(root/"train/prefix.json"),seed=1493,
                samples=400,timeSteps=300,noiseStd=.02,reduction="equal trajectory weight",
                provenance="reconstructed from published recipe; original training RNG state and exact normalizers unavailable")
    (root/"reconstructed-stats.json").write_text(json.dumps(record,indent=2)+"\n")


def setup(root):
    meta=json.loads((root/"meta.json").read_text())
    items=json.loads((root/"test/prefix.json").read_text())["records"]
    if len(items)!=1 or items[0]["index"]!=0:raise ValueError("Unexpected test record")
    data=example(root,"test",items[0],meta);g=graph(data)
    info=json.loads((root/"reconstructed-stats.json").read_text())
    if info["trainingPrefixSHA256"]!=digest(root/"train/prefix.json"):raise ValueError("Changed train split")
    s={k:torch.tensor(v) for k,v in info["statistics"].items()}
    g.edge_attr=Dataset.normalize_edge(g,s["edge_mean"],s["edge_std"])
    types=torch.from_numpy(data["node_type"][0]).to(torch.uint8)
    return data,g,s,Dataset._one_hot_encode(types),Dataset._get_rollout_mask(types)


def predict(root,backend,client):
    data,g,s,types,mask=setup(root)
    if backend=="pytorch":model,_,_=load_ngc(root/"ngc.zip")
    results={}
    with torch.inference_mode(),tempfile.TemporaryDirectory(dir=root) as tmp:
        tmp=Path(tmp)
        for start in STARTS:
            v=torch.tensor(data["velocity"][start])
            for step in range(1,max(STEPS)+1):
                x=torch.cat((Dataset.normalize_node(v,s["velocity_mean"],s["velocity_std"]),types),dim=1)
                if backend=="pytorch":pred=model(x,g.edge_attr,g)
                else:
                    f=tmp/"inputs.safetensors";out=tmp/"out.npy"
                    save_file(dict(nodes=x,edges=g.edge_attr,edge_index=g.edge_index.to(torch.int32)),str(f))
                    subprocess.run([client.resolve(),"predict",root/"model.safetensors",f,out,"gpu"],check=True)
                    pred=torch.from_numpy(np.load(out,allow_pickle=False))
                dv=Dataset.denormalize(pred[:,:2],s["velocity_diff_mean"],s["velocity_diff_std"])
                p=Dataset.denormalize(pred[:,2:],s["pressure_mean"],s["pressure_std"])
                v=v+torch.where(mask,dv,0)
                if not torch.isfinite(v).all() or not torch.isfinite(p).all():raise ValueError("Nonfinite rollout")
                if step in STEPS:results[f"s{start}_h{step}"]=torch.cat((v,p),dim=1).numpy()
        dest=root/(backend+"-rollout.npz")
        np.savez(tmp/"result.npz",**results);(tmp/"result.npz").replace(dest)
    print(backend,digest(dest),flush=True)


def score(root,out):
    data,g,_,_,updated=setup(root)
    masks={"all":np.ones(g.num_nodes,dtype=bool),"velocity_update_types_0_5":updated.numpy().ravel()}
    vals={b:np.load(root/(b+"-rollout.npz"),allow_pickle=False) for b in ("swift","pytorch")}
    rows=[]
    for start in STARTS:
        for h in STEPS:
            states={b:v[f"s{start}_h{h}"] for b,v in vals.items()}
            for name,i in (("truth",start+h),("persistence",start)):
                states[name]=np.column_stack((data["velocity"][i],data["pressure"][i]))
            for a,b in (("pytorch","truth"),("swift","truth"),("swift","pytorch"),("persistence","truth")):
                for name,mask in masks.items():
                    dif=states[a][mask].astype("d")-states[b][mask].astype("d")
                    for j,key in enumerate(("velocity_x","velocity_y","pressure")):
                        err=dif[:,j]
                        rows.append([start,h,key,name,int(mask.sum()),a+"-"+b,abs(err).mean(),err.mean(),np.sqrt(np.mean(err**2))])
    with out.open("x",newline="") as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(["initialFrame","horizonSteps","field","mask","nodes","pair","MAE","bias","RMSE"]);w.writerows(rows)
    print(len(rows),"comparisons",g.num_nodes,"nodes",g.num_edges,"directed edges",flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("action",choices=["statistics","swift","pytorch","score"])
    p.add_argument("root",type=Path);p.add_argument("--client",type=Path);p.add_argument("--output",type=Path)
    a=p.parse_args();torch.set_num_threads(1)
    if a.action=="statistics":statistics(a.root,json.loads((a.root/"meta.json").read_text()))
    elif a.action=="score":score(a.root,a.output)
    else:predict(a.root,a.action,a.client)
