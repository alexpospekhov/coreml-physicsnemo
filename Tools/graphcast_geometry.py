"""Pinned GraphCast geometry oracle. Compare mesh IDs, directed relations, static features and attention masks."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from physicsnemo.models.graphcast.utils.graph import Graph
from physicsnemo.models.graphcast.utils.icosahedral_mesh import get_hierarchy_of_triangular_meshes_for_sphere
from check_fno_client import digest

ATOL, RTOL = 6e-5, 1e-5


def decoder_ties(graph, decoder):
    """Freeze only ambiguous choices. Always read the selected triangle from the original graph."""
    from physicsnemo.models.graphcast.utils.graph_utils import get_face_centroids
    centers=np.asarray(get_face_centroids(graph.mesh_vertices,graph.mesh_faces))
    xyz=decoder["grid"].pos.numpy()
    distances,_=NearestNeighbors(n_neighbors=2).fit(centers).kneighbors(xyz)
    selected=decoder[decoder.edge_types[0]].edge_index[0].reshape(-1,3).numpy()
    faces={tuple(v):i for i,v in enumerate(graph.mesh_faces.tolist())}
    return {str(i):faces[tuple(selected[i])] for i in np.flatnonzero(distances[:,1]-distances[:,0]<=4e-6)}


def cases():
    def grid(h,w):
        return torch.stack(torch.meshgrid(torch.linspace(-90,90,h),torch.linspace(-180,180,w+1)[1:],indexing="ij"),-1)
    rng=np.random.default_rng(1493)
    cloud=torch.from_numpy(rng.uniform([-86,-179],[86,179],(11,13,2)).astype("f"))
    return [
        ("base-regular",grid(8,16),0,True,1),
        ("regular-multimesh",grid(15,24),2,True,0),
        ("regular-finest",grid(15,24),2,False,2),
        ("nonuniform",cloud,3,True,0),
        ("nonuniform-finest",cloud,3,False,0),
        ("era5-every-10-degrees",torch.stack(torch.meshgrid(torch.arange(90,-90,-10.).float(),
                   torch.arange(0,360,10.).float(),indexing="ij"),-1),4,True,0)]


def record_graph(out, name, grid, level, multimesh, hops):
    g=Graph(grid,mesh_level=level,multimesh=multimesh,khop_neighbors=hops)
    mesh,mask=g.create_mesh_graph(False); enc=g.create_g2m_graph(False);dec=g.create_m2g_graph(False)
    sphere=get_hierarchy_of_triangular_meshes_for_sphere(level)
    path=out/name;path.mkdir()
    ties=decoder_ties(g,dec)
    request=dict(gridDegrees=grid.reshape(-1,2).tolist(),refinements=level,multimesh=multimesh,maximumHops=hops,
                 decoderFaceOverrides=ties)
    (path/"input.json").write_text(json.dumps(request,separators=(",",":")))
    oracle=dict(vertices=sphere[-1].vertices,gridPositions=enc["grid"].pos.numpy(),meshNodeFeatures=mesh.x.numpy())
    for i,s in enumerate(sphere):oracle[f"faces_{i}"]=s.faces
    if mask is not None:oracle["mask"]=mask.numpy()
    for key,graph in (("mesh",mesh),("gridToMesh",enc),("meshToGrid",dec)):
        ij=graph.edge_index if key=="mesh" else graph[graph.edge_types[0]].edge_index
        oracle[key+"_index"]=ij.numpy();oracle[key+"_features"]=graph.edge_attr.numpy()
    np.savez_compressed(path/"oracle.npz",**oracle)
    return dict(name=name,inputSHA256=digest(path/"input.json"),oracleSHA256=digest(path/"oracle.npz"),
                refinements=level,multimesh=multimesh,hops=hops,pinnedAmbiguousFaces=len(ties),gridNodes=grid.shape[0]*grid.shape[1],
                meshNodes=len(oracle["vertices"]),edges={k:oracle[k+"_index"].shape[1] for k in ("mesh","gridToMesh","meshToGrid")})


def fixtures(out):
    out.mkdir();torch.set_num_threads(1)
    rows=[record_graph(out,*case) for case in cases()]
    versions={k:importlib.metadata.version(k) for k in ("nvidia-physicsnemo","torch","torch-geometric","torch-sparse","scikit-learn","scipy")}
    assert versions["nvidia-physicsnemo"]=="2.1.1"
    (out/"manifest.json").write_text(json.dumps(dict(versions=versions,atol=ATOL,rtol=RTOL,cases=rows),indent=2)+"\n")


def check(client,path,out):
    manifest=json.loads((path/"manifest.json").read_text())
    assert (manifest["atol"],manifest["rtol"])==(ATOL,RTOL)
    rows=[]
    for case in manifest["cases"]:
        folder=path/case["name"]; inp=folder/"input.json";ref=folder/"oracle.npz"
        if digest(inp)!=case["inputSHA256"] or digest(ref)!=case["oracleSHA256"]:raise ValueError("Changed fixture")
        actual=json.loads(subprocess.check_output([client,"graphcast",inp]));g=actual["geometry"]
        maxima={}
        def match(name,a,b):
            a=np.asarray(a,dtype=np.float32);b=np.asarray(b,dtype=np.float32)
            np.testing.assert_allclose(a,b,atol=ATOL,rtol=RTOL,err_msg=case["name"]+"/"+name)
            maxima[name]=float(np.max(abs(a-b)))
        with np.load(ref,allow_pickle=False) as wanted:
            match("vertices",g["sphere"]["vertices"],wanted["vertices"])
            assert len(g["sphere"]["levels"])==case["refinements"]+1
            for i,faces in enumerate(g["sphere"]["levels"]):np.testing.assert_array_equal(faces,wanted[f"faces_{i}"])
            for feat in ("gridPositions","meshNodeFeatures"):match(feat,g[feat],wanted[feat])
            if "mask" in wanted:np.testing.assert_array_equal(actual["mask"],wanted["mask"])
            else:assert actual.get("mask") is None
            for relation in ("mesh","gridToMesh","meshToGrid"):
                # COO ordering of tied nearest neighbors may differ. Compare the features of each directed pair.
                native=g[relation];ij=np.array([native["senders"],native["receivers"]])
                expected=wanted[relation+"_index"]
                pi=np.lexsort((ij[1],ij[0])); pj=np.lexsort((expected[1],expected[0]))
                np.testing.assert_array_equal(ij[:,pi],expected[:,pj],err_msg=case["name"]+"/"+relation)
                match(relation,np.array(native["features"])[pi],wanted[relation+"_features"][pj])
        request=json.loads(inp.read_text());ties=request.pop("decoderFaceOverrides",{})
        mismatches=[]
        if ties:
            with tempfile.TemporaryDirectory() as tmp:
                alternate=Path(tmp)/"canonical.json";alternate.write_text(json.dumps(request))
                canonical=json.loads(subprocess.check_output([client,"graphcast",alternate]))["geometry"]
            mismatches=np.flatnonzero(np.asarray(canonical["decoderFaces"])!=g["decoderFaces"]).tolist()
            if not set(mismatches)<=set(map(int,ties)):raise ValueError("Unpinned divergence outside ambiguous faces")
        rows.append(dict(case=case["name"],maxAbs=maxima,maskExact=True,directedPairsExact=True,
                         numericallyAmbiguous=len(ties),changedByReferenceTiePolicy=len(mismatches)))
    case=manifest["cases"][0];request=json.loads((path/case["name"]/"input.json").read_text())
    with tempfile.TemporaryDirectory() as tmp:
        request["decoderFaceOverrides"]={"0":1000000}
        bad=Path(tmp)/"invalid.json";bad.write_text(json.dumps(request))
        failed=subprocess.run([client,"graphcast",bad],capture_output=True)
        if failed.returncode<=0 or failed.stdout:raise ValueError("Invalid face ID was not cleanly rejected")
    with out.open("x") as f:
        json.dump(dict(clientSHA256=digest(client),manifestSHA256=digest(path/"manifest.json"),rows=rows),f,indent=2);f.write("\n")
    print(len(rows),"complete GraphCast geometries matched")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest="op",required=True)
    q=sub.add_parser("reference");q.add_argument("folder",type=Path)
    q=sub.add_parser("check")
    for k in ("client","folder","receipt"):q.add_argument(k,type=Path)
    a=p.parse_args()
    if a.op=="reference":fixtures(a.folder)
    else:check(a.client.resolve(),a.folder,a.receipt)
