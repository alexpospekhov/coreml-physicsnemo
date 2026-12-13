"""Prepare ordered, point-sampled case JSON from local DrivAerML VTP/VTU and STL.
Run using a Python with VTK and NumPy, e.g. the pvpython supplied by ParaView.

The reference map is a JSON object keyed by the SDK's physical channel names.
Each entry sets array, component, scale and offset explicitly. These values convert
an original CFD array into the physical units used by the pinned upstream decoder.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy


CHANNELS = {
    "surface": ["pressure_Pa", "wall_shear_x_Pa", "wall_shear_y_Pa", "wall_shear_z_Pa"],
    "volume": ["velocity_x_m_s", "velocity_y_m_s", "velocity_z_m_s", "pressure_Pa", "turbulent_viscosity_m2_s"],
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1024*1024), b""):
            h.update(part)
    return h.hexdigest()


def read_vtk(reader, path):
    if not path.is_file():
        raise ValueError(f"Missing input {path}")
    reader.SetFileName(str(path))
    reader.Update()
    mesh = reader.GetOutput()
    if reader.GetErrorCode() or mesh.GetNumberOfPoints() == 0:
        raise ValueError(f"Failed to read geometry from {path}")
    return mesh


def centers(mesh):
    operation = vtk.vtkCellCenters()
    operation.SetInputData(mesh)
    operation.VertexCellsOff()
    operation.Update()
    return vtk_to_numpy(operation.GetOutput().GetPoints().GetData()).astype(np.float32)


def normalized_rows(x):
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or (lengths == 0).any():
        raise ValueError("Zero or nonfinite normal")
    return x / lengths


def surface(mesh, ids):
    if not mesh.GetCellData().GetNormals():
        op = vtk.vtkPolyDataNormals()
        op.SetInputData(mesh)
        op.ComputeCellNormalsOn()
        op.ComputePointNormalsOff()
        op.SplittingOff()
        op.ConsistencyOn()
        op.AutoOrientNormalsOff()
        op.FlipNormalsOff()
        op.NonManifoldTraversalOn()
        op.Update()
        newmesh = op.GetOutput()
        if newmesh.GetNumberOfCells() != mesh.GetNumberOfCells():
            raise ValueError("Normal generation changed cell IDs")
        mesh = newmesh
    xyz = centers(mesh)[ids]
    normal = normalized_rows(vtk_to_numpy(mesh.GetCellData().GetNormals())[ids].astype(np.float32))
    triangles = []
    for i in ids:
        cell = mesh.GetCell(int(i))
        if cell.GetNumberOfPoints() != 3:
            # Preserve the original VTK cell-center coordinates for nontriangular cells.
            return xyz, normal, {}
        triangles.extend(cell.GetPoints().GetPoint(c) for c in range(3))
    return xyz, normal, {"trianglesMetres": np.asarray(triangles).ravel().tolist()}


def volume(mesh, stl, center, length, ids):
    xyz = vtk_to_numpy(mesh.GetPoints().GetData())[ids].astype(np.float32)
    transform = vtk.vtkTransform()
    transform.Scale(1/12, 1/4.5, 1/3.25)
    transform.Translate(*(-center))
    transform_mesh = vtk.vtkTransformFilter()
    transform_mesh.SetTransform(transform)
    transform_mesh.SetInputData(stl)
    transform_mesh.Update()
    distance = vtk.vtkImplicitPolyDataDistance()
    distance.SetInput(vtk.vtkPolyData.SafeDownCast(transform_mesh.GetOutput()))
    query = (xyz - center) / np.array([12, 4.5, 3.25], dtype=np.float32)
    normals, sdf = [], []
    for point in query:
        closest = [0., 0., 0.]
        sdf.append(distance.EvaluateFunctionAndGetClosestPoint(point, closest))
        delta = point - np.array(closest, dtype=np.float32)
        if np.linalg.norm(delta) < 1e-6:
            delta = point - center  # same near-surface fallback as the NVIDIA reference workflow
        normals.append(delta / (np.linalg.norm(delta) + 1e-6))
    return xyz, np.array(normals), {"signedDistanceScaled": sdf, "volumeLengthMetres": float(length)}


def prepare(a):
    if a.count < 1 or a.block < 1 or min(a.density, a.speed) <= 0:
        raise ValueError("Sample count, block size, density and speed must be positive")
    if a.output.exists():
        raise ValueError(f"Destination already exists: {a.output}")
    stl_reader = vtk.vtkSTLReader()
    stl_reader.MergingOn()
    stl = read_vtk(stl_reader, a.stl)
    center = centers(stl).mean(axis=0)
    stl_points = vtk_to_numpy(stl.GetPoints().GetData())
    length = np.ptp(stl_points, axis=0).max()
    surface_case = a.domain == "surface"
    mesh = read_vtk(vtk.vtkXMLPolyDataReader() if surface_case else vtk.vtkXMLUnstructuredGridReader(), a.mesh)
    n = mesh.GetNumberOfCells() if surface_case else mesh.GetNumberOfPoints()
    if a.count > n:
        raise ValueError(f"Requested {a.count} samples from only {n} sites")
    ids = np.random.default_rng(a.seed).choice(n, a.count, replace=False)
    xyz, normals, extra = surface(mesh, ids) if surface_case else volume(mesh, stl, center, length, ids)
    arrays = mesh.GetCellData() if surface_case else mesh.GetPointData()
    mapping = json.loads(a.reference_map.read_text())
    fields = []
    for key in CHANNELS[a.domain]:
        spec = mapping[key]
        arr = arrays.GetArray(spec["array"])
        col = spec["component"]
        if arr is None or type(col) is not int or not 0 <= col < arr.GetNumberOfComponents() or arr.GetNumberOfTuples() != n:
            raise ValueError(f"Missing or incompatible CFD array for {key}")
        values = vtk_to_numpy(arr).reshape(n, -1)[ids, col]
        fields.append(values.astype(np.float64)*float(spec["scale"]) + float(spec["offset"]))
    blocks = [min(a.block, a.count-k) for k in range(0, a.count, a.block)]
    result = dict(caseID=a.case, sourceID=a.source, domain=a.domain, pointIDs=ids.tolist(), blockSizes=blocks,
                  pointsMetres=xyz.ravel().tolist(), normals=normals.ravel().tolist(), stlCentreMetres=center.tolist(),
                  airDensity=a.density, inletSpeed=a.speed, referencePhysical=np.stack(fields, axis=1).ravel().tolist(),
                  provenance=dict(vtk=vtk.vtkVersion.GetVTKVersion(), numpy=np.__version__, seed=a.seed,
                                  stlSHA256=digest(a.stl), meshSHA256=digest(a.mesh), cfdFields=mapping), **extra)
    if a.upstream_output:
        reference = np.fromfile(a.upstream_output, dtype="<f4")
        if reference.size != a.count*len(fields):
            raise ValueError("Upstream reference must contain one standardized FP32 row per selected ID")
        result["referenceStandardized"] = reference.tolist()
        result["provenance"]["upstreamOutputSHA256"] = digest(a.upstream_output)
    payload = json.dumps(result, allow_nan=False, separators=(",", ":")) + "\n"
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open("x") as f:
        f.write(payload)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", choices=CHANNELS, required=True)
    p.add_argument("--mesh", type=Path, required=True)
    p.add_argument("--stl", type=Path, required=True)
    p.add_argument("--source", required=True, help="Original DrivAerML case identifier")
    p.add_argument("--case", required=True, help="Display/manifest identifier")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--block", type=int, default=1024)
    p.add_argument("--density", type=float, required=True, help="kg/m3")
    p.add_argument("--speed", type=float, required=True, help="m/s")
    p.add_argument("--reference-map", type=Path, required=True)
    p.add_argument("--upstream-output", type=Path, help="Little-endian standardized FP32 from PyTorch on matching rows and blocks")
    p.add_argument("--output", type=Path, required=True)
    prepare(p.parse_args())
