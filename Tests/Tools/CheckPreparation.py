"""Offline regression of raw surface and volume preparation using VTK (pvpython)."""
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import vtk

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
import prepare_drivaer_case as prep
from stage_release import sha256, stage


def write_vtk(writer, data, path):
    writer.SetFileName(str(path))
    writer.SetInputData(data)
    if writer.Write() != 1:
        raise RuntimeError(f"Could not write {path}")


def source_array(data, name, values):
    field = vtk.vtkFloatArray()
    field.SetName(name)
    field.SetNumberOfComponents(len(values[0]))
    for value in values:
        field.InsertNextTuple(value)
    data.AddArray(field)


class PreparationTests(unittest.TestCase):
    def test_local_geometry_and_integrity(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp)
            cube = vtk.vtkCubeSource()
            cube.SetBounds(-1, 1, -1, 1, -1, 1)
            tri = vtk.vtkTriangleFilter()
            tri.SetInputConnection(cube.GetOutputPort())
            tri.Update()
            mesh = tri.GetOutput()
            stl = d / "cube.stl"
            write_vtk(vtk.vtkSTLWriter(), mesh, stl)
            sf = d / "surface.vtp"
            source_array(mesh.GetCellData(), "surface_values",
                         [(i, i+1, i+2, i+3) for i in range(mesh.GetNumberOfCells())])
            write_vtk(vtk.vtkXMLPolyDataWriter(), mesh, sf)
            vtu = d / "volume.vtu"
            grid = vtk.vtkUnstructuredGrid()
            pts = vtk.vtkPoints()
            for x in [2., 3., 4.]:
                point_id = pts.InsertNextPoint(x, 0, 0)
                cell = vtk.vtkIdList()
                cell.InsertNextId(point_id)
                grid.InsertNextCell(vtk.VTK_VERTEX, cell)
            grid.SetPoints(pts)
            source_array(grid.GetPointData(), "volume_values", [(i, i+1, i+2, i+3, i+4) for i in range(3)])
            write_vtk(vtk.vtkXMLUnstructuredGridWriter(), grid, vtu)
            cases, models = [], []
            for domain, infile in (("surface", sf), ("volume", vtu)):
                dst = d / (domain + ".json")
                ref = d / (domain + "-map.json")
                layout = prep.CHANNELS[domain]
                mapping = {name: dict(array=domain + "_values", component=j, scale=2, offset=-1)
                           for j, name in enumerate(layout)}
                ref.write_text(json.dumps(mapping))
                options = SimpleNamespace(domain=domain, mesh=infile, stl=stl, output=dst, count=3, block=3,
                                          speed=30, density=1.205, seed=13, source="toy-vtk", case="toy",
                                          reference_map=ref, upstream_output=None)
                prep.prepare(options)
                result = json.loads(dst.read_text())
                ids = np.asarray(result["pointIDs"])
                expected = (ids[:, None] + np.arange(len(layout))[None, :]) * 2 - 1
                np.testing.assert_allclose(np.reshape(result["referencePhysical"], expected.shape), expected)
                np.testing.assert_allclose(result["stlCentreMetres"], [0, 0, 0], atol=1e-6)
                if domain == "volume":
                    np.testing.assert_allclose(result["signedDistanceScaled"], (ids+1) / 12, atol=1e-6)
                    np.testing.assert_allclose(np.reshape(result["normals"], (-1, 3)),
                                               [[1, 0, 0]] * 3, atol=2e-5)
                    self.assertAlmostEqual(result["volumeLengthMetres"], 2.0)
                else:
                    self.assertEqual(len(result["trianglesMetres"]), 27)
                    np.testing.assert_allclose(np.linalg.norm(np.reshape(result["normals"], (-1, 3)), axis=1), 1)
                self.assertEqual(result["blockSizes"], [3])
                self.assertEqual(result["provenance"]["meshSHA256"], sha256(infile))
                # Only for testing the packer: these numerical arrays are prescribed.
                cases.append(dict(file=dst.name, evidence="cfdCalibration"))
                folder = d / (domain + ".mlpackage")
                folder.mkdir()
                (folder / "Manifest.json").write_text("{}")
                models.append(dict(domain=domain, variant="fp16", blockSize=3, package=folder.name, statistics=ref.name))
            plan = d / "plan.json"
            spec = dict(version="test", models=models, cases=cases)
            plan.write_text(json.dumps(spec))
            out = d / "release"
            stage(plan, out)
            manifest = json.loads((out/"manifest.json").read_text())
            self.assertEqual(len(manifest["cases"]), 1)
            for domain in ("surface", "volume"):
                file = manifest["cases"][0][domain]
                self.assertEqual(file["sha256"], sha256(out/file["path"]))
            with self.assertRaises(ValueError):
                stage(plan, out)
            spec["models"][1]["blockSize"] = 2
            plan.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):
                stage(plan, d / "invalid")
            self.assertFalse((d / "invalid").exists())


if __name__ == "__main__":
    unittest.main()
