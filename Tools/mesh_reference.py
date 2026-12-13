"""Write caller-owned .pmsh cases plus independent PhysicsNeMo 2.1.1 expected outputs."""
import argparse
import importlib.metadata
import json
from pathlib import Path

import torch
from physicsnemo.mesh import Mesh
from physicsnemo.mesh.geometry.interpolation import compute_barycentric_gradients

ROOT = Path(__file__).resolve().parents[1]


def mesh(points, cells):
    x = torch.tensor(points,dtype=torch.float64)
    c = torch.tensor(cells,dtype=torch.int64)
    # A known affine scalar field and nonuniform per-cell values exercise both associations.
    scale = torch.arange(1,x.shape[1]+1,dtype=x.dtype)
    return Mesh(x,c,point_data={"affine": x @ scale + 2},
                cell_data={"stress":torch.arange(1,len(c)+1,dtype=x.dtype)},
                global_data={"time":torch.tensor(.25,dtype=x.dtype)})


def real_case(n):
    d=json.loads((ROOT/f"Fixtures/Mesh/run_{n}.json").read_text())
    m=mesh(d["pointsMetres"],d["cells"])
    m.cell_data["pressure_Pa"]=torch.tensor(d["pressurePa"],dtype=torch.float64)
    m.cell_data["wallShear_Pa"]=torch.tensor(d["wallShearPa"],dtype=torch.float64)
    # Source identity is categorical and must remain integral through disk I/O.
    m.point_data["sourcePointID"]=torch.tensor(d["pointIDs"],dtype=torch.int64)
    m.cell_data["sourcePolygonID"]=torch.tensor(d["parentCellIDs"],dtype=torch.int64)
    return m


def tensor(v):
    return {"shape":list(v.shape),"values":v.flatten().tolist(),"dtype":str(v.dtype)}


def values(td):
    return {k:tensor(v) for k,v in td.items()}


def expected(m):
    # Transfer and integration arithmetic apply only to continuous fields.
    f=Mesh(m.points,m.cells,
           point_data={k:v for k,v in m.point_data.items() if v.is_floating_point()},
           cell_data={k:v for k,v in m.cell_data.items() if v.is_floating_point()})
    result=dict(points=m.points.tolist(),cells=m.cells.tolist(),pointData=values(m.point_data),
                cellData=values(m.cell_data),globalData=values(m.global_data),
                centroids=m.cell_centroids.tolist(),measures=m.cell_areas.tolist(),
                pointCells=[sorted(r) for r in m.get_point_to_cells_adjacency().to_list()],
                pointNeighbors=[sorted(r) for r in m.get_point_to_points_adjacency().to_list()],
                facetNeighbors=[sorted(r) for r in m.get_cell_to_cells_adjacency().to_list()],
                cellMeans=values(f.point_data_to_cell_data().cell_data.select(*f.point_data.keys())),
                pointMeans=values(f.cell_data_to_point_data().point_data.select(*f.cell_data.keys())),
                pointIntegrals={k:tensor(f.integrate(k,"points")) for k in f.point_data.keys()},
                cellIntegrals={k:tensor(f.integrate(k,"cells")) for k in f.cell_data.keys()})
    if m.codimension==1:
        result.update(normals=m.cell_normals.tolist(),pointNormals=m.point_normals.tolist())
    if m.n_manifold_dims in (2,3):
        grads=compute_barycentric_gradients(m)
        result["barycentricGradients"]=grads.tolist()
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("upstream",type=Path)
    p.add_argument("output",type=Path,help="New output directory")
    p.add_argument("--analytic-only",action="store_true")
    a=p.parse_args()
    if importlib.metadata.version("nvidia-physicsnemo")!="2.1.1":raise ValueError("Expected PhysicsNeMo 2.1.1")
    cases = {
        "golden": Mesh.load(a.upstream/"test/mesh/mesh/golden_pmsh/v2.0_two_triangles.pmsh"),
        "edges":mesh([[0,0],[3,4],[2,7],[11,1]],[[0,1],[2,1]]),
        "surface":mesh([[0,0,0],[2,0,0],[0,1,0],[0,0,3],[4,8,16]],[[0,1,2],[0,3,1]]),
        "volume":mesh([[0,0,0],[2,0,0],[0,1,0],[0,0,3],[0,0,-1]],[[0,1,2,3],[0,2,1,4]]),
    }
    if not a.analytic_only:
        cases.update({f"run_{n}":real_case(n) for n in (1,197)})
    a.output.mkdir(parents=True,exist_ok=False)
    for key,m in cases.items():
        folder=a.output/(key+".pmsh")
        m.save(folder,copy_existing=True)
        result=expected(Mesh.load(folder))
        (a.output/(key+".json")).write_text(json.dumps(result,separators=(",",":"),allow_nan=False)+"\n")
        print(key,m.n_points,m.n_cells)


if __name__=="__main__":
    main()
