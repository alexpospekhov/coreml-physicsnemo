"""Generate independent query, interpolation, sampling and collator references for v2.0."""
import argparse
import json
import math
from pathlib import Path

import torch
from tensordict import TensorDict
from physicsnemo.datapipes.collate import ConcatCollator, DefaultCollator
from physicsnemo.datapipes.transforms.subsample import SubsamplePoints
from physicsnemo.mesh import Mesh
from physicsnemo.mesh.geometry.interpolation import compute_barycentric_gradients
from physicsnemo.mesh.sampling.sample_data import find_nearest_cells
from physicsnemo.metrics.general.mse import mse, rmse

from mesh_reference import ROOT, tensor, values


def portable(o):
    if isinstance(o,float) and math.isnan(o):return "NaN"
    if isinstance(o,list):return [portable(x) for x in o]
    if isinstance(o,dict):return {k:portable(v) for k,v in o.items()}
    return o


def query_case(m):
    fields = ["p_scalar","c_scalar"] if "p_scalar" in m.point_data else ["affine","stress"]
    clean = Mesh(m.points,m.cells,point_data={fields[0]:m.point_data[fields[0]]},
                 cell_data={fields[1]:m.cell_data[fields[1]]})
    v = m.points[m.cells[0]]
    weights = torch.arange(1.,len(v)+1,dtype=m.points.dtype)
    interior = (v*(weights/weights.sum())[:,None]).sum(0)
    queries = [interior, m.points[m.cells[0,0]], m.points.amax(0)+2.31]
    if clean.codimension==1:queries.append(m.cell_centroids[0]+0.3*m.cell_normals[0])
    q = torch.stack(queries)
    ix,centers = find_nearest_cells(clean,q)
    expected=dict(nearestCell=ix.tolist(),distance=torch.linalg.vector_norm(q-centers,dim=1).tolist())
    for src,key in zip(("points","cells"),fields):
        for strategy,project,suffix in (("mean",False,"mean"),("nan",False,"unique"),("mean",True,"projected")):
            out=clean.sample_data_at_points(q,data_source=src,multiple_cells_strategy=strategy,
                                            project_onto_nearest_cell=project)
            expected[src+"_"+suffix]=tensor(out[key])
    # Upstream numeric averaging rejects integral categorical IDs. Each boundary facet
    # has one parent, so select that parent's categorical value without averaging.
    numeric=Mesh(m.points,m.cells,point_data=m.point_data,cell_data={
        k:v for k,v in m.cell_data.items() if v.is_floating_point()})
    boundary=numeric.get_boundary_mesh()
    boundary_data=values(boundary.cell_data)
    parents={}
    for i,cell in enumerate(m.cells.tolist()):
        for j in range(len(cell)):
            parents.setdefault(tuple(sorted(cell[:j]+cell[j+1:])),[]).append(i)
    kept=[parents[tuple(sorted(face))] for face in boundary.cells.tolist()]
    assert all(len(p)==1 for p in kept)
    for k,v in m.cell_data.items():
        if not v.is_floating_point(): boundary_data[k]=tensor(v[[p[0] for p in kept]])
    if clean.n_manifold_dims in (2,3):
        basis=compute_barycentric_gradients(clean)
        expected["pointFieldGradient"]=tensor((basis*clean.point_data[fields[0]][clean.cells][:,:,None]).sum(1))
    matrix=torch.eye(m.n_spatial_dims,dtype=m.points.dtype)
    matrix[0,-1]+=.375
    shift=torch.arange(m.n_spatial_dims,dtype=m.points.dtype)*.125
    expected.update(boundaryCells=boundary.cells.tolist(),boundaryData=boundary_data,
                    transformedPoints=m.transform(matrix).translate(shift).points.tolist())
    return dict(queries=q.tolist(),pointField=fields[0],cellField=fields[1],
                transform=matrix.tolist(),offset=shift.tolist()),portable(expected)


def pipeline(directory):
    names=("run_1","run_197")
    n,seed=7,1491
    transform=SubsamplePoints(["xyz","sourceID"],n,algorithm="uniform")
    transform._generator=torch.Generator().manual_seed(seed)
    samples,selected=[],[]
    meta=[]
    for name in names:
        m=Mesh.load(directory/(name+".pmsh"))
        d=json.loads((ROOT/f"Fixtures/Mesh/{name}.json").read_text())
        td=TensorDict(dict(xyz=m.points,sourceID=m.point_data["sourcePointID"]), batch_size=[])
        item=dict(caseID=name,split=d["publisherSplit"])
        samples.append((td,item));selected.append((transform(td.clone()),item));meta.append(item)
    stacked,metadata=DefaultCollator(collate_metadata=True)(selected)
    joined=ConcatCollator(dim=0,keys=["xyz","sourceID"])(samples)
    # Derive a separate numerical control from real fields with a known, nonuniform perturbation.
    perturb=torch.arange(stacked["xyz"].numel(),dtype=stacked["xyz"].dtype).reshape_as(stacked["xyz"])/11
    metrics={}
    for label,dim in (("all",None),("perChannel",1),("last",-1)):
        for fn in (mse,rmse):
            metrics[fn.__name__+"_"+label]=tensor(fn(stacked["xyz"]+perturb,stacked["xyz"],dim=dim))
    return dict(cases=meta,uniformCount=n,seed=seed),dict(stack=values(stacked),concat=values(joined),
                                                          metadata=metadata,metrics=metrics)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("destination",type=Path)
    a=p.parse_args()
    a.destination.mkdir(exist_ok=False,parents=True)
    for path in sorted(a.directory.glob("*.pmsh")):
        request,expected=query_case(Mesh.load(path))
        (a.destination/(path.stem+"-request.json")).write_text(json.dumps(request)+"\n")
        (a.destination/(path.stem+"-expected.json")).write_text(json.dumps(expected,allow_nan=False)+"\n")
    request,expected=pipeline(a.directory)
    (a.destination/"batch-request.json").write_text(json.dumps(request)+"\n")
    (a.destination/"batch-expected.json").write_text(json.dumps(expected,allow_nan=False)+"\n")


if __name__=="__main__":main()
