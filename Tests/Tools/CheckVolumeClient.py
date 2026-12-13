"""Check Volume input packing, block order, SI decoding and VTK with an analytic Core ML graph."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import uuid

import numpy as np
from coremltools.models import datatypes
from coremltools.models.neural_network import NeuralNetworkBuilder
from coremltools.proto.FeatureTypes_pb2 import ArrayFeatureType


def write_graph(package):
    inputs = [(name, datatypes.Array(1, 2, width)) for name, width in (("fx", 2), ("embedding", 7))]
    builder = NeuralNetworkBuilder(inputs, [("volume_fields", datatypes.Array(1, 2, 5))],
                                   disable_rank5_shape_mapping=True)
    builder.add_concat_nd("pack", ["fx", "embedding"], "features", axis=2)
    weights = np.zeros((9, 5), np.float32)
    for column, indices in enumerate(((0, 2), (1, 3), (4, 5), (6, 7), (8,))):
        for coefficient, index in enumerate(indices, start=1):
            weights[index, column] = coefficient
    builder.add_batched_mat_mul("pairs", ["features"], "volume_fields",
                                weight_matrix_rows=9, weight_matrix_columns=5, W=weights)
    spec = builder.spec
    for feature in [*spec.description.input, *spec.description.output]:
        feature.type.multiArrayType.dataType = ArrayFeatureType.FLOAT32
    name = "com.apple.CoreML/model.mlmodel"
    model = package / "Data" / name
    model.parent.mkdir(parents=True)
    model.write_bytes(spec.SerializeToString())
    key = str(uuid.uuid4()).upper()
    entry = dict(author="com.apple.CoreML", description="Model", name="model.mlmodel", path=name)
    (package / "Manifest.json").write_text(json.dumps(dict(fileFormatVersion="1.0.0",
        rootModelIdentifier=key, itemInfoEntries={key: entry})))


def check(cli, client, root):
    write_graph(root / "analytic.mlpackage")
    k = np.arange(1, 5)
    position = np.stack([k, -k, 2*k], axis=1)
    normals = [[1, 0, 0], [0, 1, 0], [0, 0, -1], [-1, 0, 0]]
    center = [2, 1, -3]
    case = dict(caseID="analytic", sourceID="analytic-volume", domain="volume",
                pointIDs=[11, 7, 23, 5], blockSizes=[2, 2], airDensity=2, inletSpeed=3,
                volumeLengthMetres=5, stlCentreMetres=center,
                pointsMetres=(position * [12, 4.5, 3.25] + center).flatten().tolist(),
                signedDistanceScaled=(k/4).tolist(), normals=np.ravel(normals).tolist())
    stats = dict(mean=dict(velocity=[1,2,3], pressure_volume=[4], turbulent_viscosity=[5]),
                 std_dev=dict(velocity=[2,3,4], pressure_volume=[5], turbulent_viscosity=[6]))
    plan = dict(version="analytic-probe", cases=[dict(file="case.json", evidence="engineeringFixture")],
                models=[dict(domain="volume", variant="fp16", blockSize=2, package="analytic.mlpackage",
                             statistics="stats.json")])
    for name, data in (("plan", plan), ("case", case), ("stats", stats)):
        (root / (name + ".json")).write_text(json.dumps(data))
    stage = Path(__file__).resolve().parents[2] / "Tools/stage_release.py"
    subprocess.run([sys.executable, stage, "--plan", root/"plan.json", "--output", root/"release"], check=True)
    vtk = root / "output.vtk"
    subprocess.run([cli, "--manifest", root/"release/manifest.json", "--domain", "volume",
                    "--case", "analytic", "--cache", root/"cache", "--vtk", vtk, "--compute", "cpu"], check=True)
    independent = root / "external.vtk"
    subprocess.run([client, root/"release/manifest.json", "analytic", "volume", independent], check=True)
    if vtk.read_bytes() != independent.read_bytes():
        raise ValueError("External Swift client and CLI produced different VTK bytes")
    lines = vtk.read_text().splitlines()

    def scalar(declaration):
        i = lines.index(declaration) + 2
        return np.array(lines[i:i+4], dtype=float)

    np.testing.assert_array_equal(scalar("SCALARS source_id long 1"), case["pointIDs"])
    nx, ny, nz = np.array(normals).T
    standardized = np.column_stack([2+2*k, 3-2*k, 2*k+k/2, nx+2*ny, nz])
    expected = (standardized * [2,3,4,5,6] + [1,2,3,4,5]) * [3,3,3,18,15]
    fields = ["velocity_x_m_s", "velocity_y_m_s", "velocity_z_m_s", "pressure_Pa", "turbulent_viscosity_m2_s"]
    for index, name in enumerate(fields):
        np.testing.assert_array_equal(scalar(f"SCALARS predicted_{name} float 1"), expected[:, index])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cli", required=True, type=Path)
    parser.add_argument("--client", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        check(args.cli.resolve(), args.client.resolve(), Path(directory))
    print("Verified four source IDs and twenty decoded field values across two Volume blocks.")
