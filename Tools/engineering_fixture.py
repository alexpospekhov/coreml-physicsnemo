"""Generate two original engineering inputs for the existing 1024-node Surface graph.
No CFD reference or scientific qualification is assigned to these procedural geometries.
"""
import argparse
import json
import math
from pathlib import Path


def build(case_id, radii, directory):
    rx, ry, rz = radii
    points, normals, triangles = [], [], []
    rings = []
    for ring in range(1, 17):
        phi = math.pi * ring / 17
        rings.append([(rx*math.sin(phi)*math.cos(i*math.tau/32),
                       ry*math.sin(phi)*math.sin(i*math.tau/32),
                       rz*math.cos(phi)) for i in range(32)])

    def triangle(a, b, c):
        center = [(a[k]+b[k]+c[k])/3 for k in range(3)]
        u, v = [[p[k]-a[k] for k in range(3)] for p in (b,c)]
        normal = [u[1]*v[2]-u[2]*v[1], u[2]*v[0]-u[0]*v[2], u[0]*v[1]-u[1]*v[0]]
        if sum(n*x for n,x in zip(normal,center)) < 0:
            b,c = c,b
            normal = [-n for n in normal]
        length = math.hypot(*normal)
        points.extend(center)
        normals.extend(n/length for n in normal)
        triangles.extend((*a,*b,*c))

    for i in range(32):
        j = (i+1) % 32
        triangle((0,0,rz), rings[0][i], rings[0][j])
        for lower,upper in zip(rings,rings[1:]):
            triangle(lower[i],upper[i],lower[j])
            triangle(upper[i],upper[j],lower[j])
        triangle(rings[-1][i],(0,0,-rz),rings[-1][j])
    case = dict(caseID=case_id, sourceID="procedural-" + case_id, domain="surface",
                pointIDs=list(range(1024)), blockSizes=[1024], pointsMetres=points, normals=normals,
                trianglesMetres=triangles, stlCentreMetres=[0,0,0], airDensity=1.205, inletSpeed=30)
    path = directory / (case_id + ".json")
    path.write_text(json.dumps(case, separators=(",", ":"), allow_nan=False) + "\n")
    return {"evidence":"engineeringFixture", "file":path.name}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--surface-model", type=Path, required=True)
    p.add_argument("--surface-stats", type=Path, required=True)
    p.add_argument("--lut8", type=Path)
    p.add_argument("--output", type=Path, required=True)
    opts = p.parse_args()
    opts.output.mkdir(parents=True, exist_ok=False)
    models = [dict(domain="surface", variant="fp16", blockSize=1024, package=str(opts.surface_model.resolve()),
                   statistics=str(opts.surface_stats.resolve()))]
    if opts.lut8:
        models.append(dict(models[0], variant="lut8", package=str(opts.lut8.resolve())))
    cases = [build("ellipsoid-a", (2.3,.9,.7), opts.output), build("ellipsoid-b", (2.3,.75,.56), opts.output)]
    plan = dict(version="0.2.0-engineering", models=models, cases=cases)
    (opts.output / "plan.json").write_text(json.dumps(plan, indent=2) + "\n")
