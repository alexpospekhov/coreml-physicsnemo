"""Read a small, deterministic patch of the original DrivAerML VTP with pvpython."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

REV = "5d448b209bf654503c64ce7261c34fa125f46392"
EXPECTED = {
    1: ("full_train", "01d388402dad7a783db9c666ddb18e6db745aac16a3193c275e0726dd108bb40"),
    197: ("full_test", "595e6f0dbb07595deda4c436d84d978d8051e8d897ef43fc870ee0cfeb9d5c1c"),
}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, help="Local directory named for the pinned publisher revision")
    p.add_argument("split", type=Path, help="Publisher splits/manifest.json from the same revision")
    p.add_argument("case", type=int, choices=EXPECTED)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    name = f"run_{a.case}"
    split, sha = EXPECTED[a.case]
    if a.root.name != REV or name not in json.loads(a.split.read_text())[split]:
        raise ValueError("Wrong revision or case split")
    relative = f"{name}/boundary_{a.case}.vtp"
    file = a.root / relative
    with file.open("rb") as src:
        digest=hashlib.file_digest(src,"sha256").hexdigest()
    if digest != sha: raise ValueError("VTP SHA-256 mismatch")
    reader = vtk.vtkXMLPolyDataReader()
    reader.SetFileName(str(file))
    reader.Update()
    mesh = reader.GetOutput()
    if reader.GetErrorCode() or mesh.GetNumberOfPolys() != mesh.GetNumberOfCells():
        raise ValueError("Expected native boundary polygons")
    offsets = vtk_to_numpy(mesh.GetPolys().GetOffsetsArray())
    connectivity = vtk_to_numpy(mesh.GetPolys().GetConnectivityArray())
    start = int(np.random.default_rng(1491).integers(0,mesh.GetNumberOfCells()-16+1))
    point_map, triangles, parents = {}, [], []
    for cell in range(start,start+16):
        verts = [int(v) for v in connectivity[offsets[cell]:offsets[cell+1]]]
        local = [point_map.setdefault(v,len(point_map)) for v in verts]
        tri = vtk.vtkIdList()
        if not mesh.GetCell(cell).TriangulateLocalIds(0,tri) or tri.GetNumberOfIds()!=3*(len(verts)-2):
            raise ValueError(f"Failed polygon triangulation at cell {cell}")
        for i in range(0,tri.GetNumberOfIds(),3):
            triangles.append([local[tri.GetId(i+j)] for j in range(3)])
            parents.append(cell)
    ids = list(point_map)
    fields = mesh.GetCellData()
    data = dict(caseID=name, publisherRevision=REV, publisherSplit=split, selectionSeed=1491,
                sourceURL=f"https://huggingface.co/datasets/neashton/drivaerml/resolve/{REV}/{relative}",
                sourceSHA256=digest, pointIDs=ids, parentCellIDs=parents, cells=triangles,
                pointsMetres=vtk_to_numpy(mesh.GetPoints().GetData())[ids].tolist(),
                pressurePa=vtk_to_numpy(fields.GetArray("pMeanTrim"))[parents].tolist(),
                wallShearPa=vtk_to_numpy(fields.GetArray("wallShearStressMeanTrim"))[parents].tolist())
    a.output.write_text(json.dumps(data,separators=(",",":"),allow_nan=False)+"\n")
    print(name,len(ids),"nodes",len(triangles),"triangles from 16 native polygons",start)


if __name__=="__main__":
    main()
