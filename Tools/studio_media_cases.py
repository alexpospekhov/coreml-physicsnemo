"""Build two original 1024-cell demonstration bodies; no CFD reference is supplied."""
import argparse
import json
import math
from pathlib import Path


def section(x, profile):
    for a, b in zip(profile, profile[1:]):
        if x <= b[0]:
            t = (x - a[0]) / (b[0] - a[0])
            return [u + t*(v-u) for u, v in zip(a[1:], b[1:])]
    return profile[-1][1:]


def body(fastback):
    # Longitudinal sections in metres: width, beltline, roof height and roof half-width.
    shape = [(-2.28,.56,.52,.56,.44),(-2.12,.83,.62,.67,.68),(-1.60,.93,.68,.78,.75),
             (-.95,.94,.72,.83,.77),(-.38,.90,.76,1.31,.67),(.02,.89,.77,1.40,.65),
             (.65,.90,.77,1.39,.66),(1.05,.91,.76,1.25 if fastback else 1.40,.69),
             (1.62,.93,.73,.96 if fastback else 1.37,.70),
             (2.12,.88,.70,.78 if fastback else 1.30,.68),(2.26,.77,.65,.72 if fastback else 1.14,.62)]
    rings = []
    for j in range(20):
        x = -2.28 + (2.26+2.28)*j/19
        w, belt, h, roof = section(x,shape)
        half = [(0,h),(.7*roof,h-.012),(roof,h-.045),(.5*(roof+w),.50*(belt+h)),
                (w,belt),(w,.43),(.98*w,.26),(.78*w,.22),(0,.22)]
        perimeter = half + [(-y,z) for y,z in half[-2:0:-1]]
        rings.append([(x,y,z) for y,z in perimeter])
    tris=[]
    def add(a,b,c): tris.append((a,b,c))
    for i in range(16):
        k=(i+1)%16
        add((rings[0][0][0],0,.40),rings[0][i],rings[0][k])
        for a,b in zip(rings,rings[1:]):
            add(a[i],b[i],a[k]);add(a[k],b[i],b[k])
        add((rings[-1][0][0],0,.40),rings[-1][k],rings[-1][i])
    for ax in (-1.44,1.44):
        for side in (-1,1):
            def wheel(y,i):
                t=math.tau*i/24
                return (ax+.333*math.cos(t),side*y,.35+.333*math.sin(t))
            for i in range(24):
                j=(i+1)%24
                a,b,c,d=wheel(.75,i),wheel(.985,i),wheel(.985,j),wheel(.75,j)
                for tri in [((ax,side*.75,.35),a,d),((ax,side*.985,.35),c,b),(a,b,c),(a,c,d)]:
                    add(*(tri if side==1 else tri[::-1]))
    assert len(tris)==1024
    return tris


def case_file(directory, case_id, fastback):
    triangles=body(fastback)
    centers=[];normals=[]
    for a,b,c in triangles:
        u=[j-i for i,j in zip(a,b)];v=[j-i for i,j in zip(a,c)]
        n=(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])
        length=math.hypot(*n)
        normals.extend(k/length for k in n)
        centers.extend((x+y+z)/3 for x,y,z in zip(a,b,c))
    result=dict(caseID=case_id,sourceID="procedural-"+case_id,domain="surface",pointIDs=list(range(1024)),
                blockSizes=[1024],pointsMetres=centers,normals=normals,trianglesMetres=[c for t in triangles for v in t for c in v],
                stlCentreMetres=[sum(centers[i::3])/1024 for i in range(3)],airDensity=1.205,inletSpeed=30)
    path=directory/(case_id+'.json');path.write_text(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n')
    return dict(evidence="engineeringFixture",file=path.name)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--surface-model',type=Path,required=True)
    p.add_argument('--surface-stats',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cases=[case_file(args.output,'Fastback',True),case_file(args.output,'Squareback',False)]
    models=[dict(domain='surface',variant='fp16',blockSize=1024,package=str(args.surface_model.resolve()),statistics=str(args.surface_stats.resolve()))]
    (args.output/'plan.json').write_text(json.dumps(dict(version='0.2.0-engineering',models=models,cases=cases),indent=2)+'\n')
