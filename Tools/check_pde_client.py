"""Run the external native Poisson client against PhysicsInformer and closed-form evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import struct
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
FIXTURE=ROOT/"Fixtures/Poisson2D/reference.json"


def compare(actual, expected, atol, rtol, name):
    if not isinstance(actual,list):actual=[actual]
    if not isinstance(expected,list):expected=[expected]
    max_error=0.
    for a,e in zip(actual,expected,strict=True):
        a,e=struct.unpack("<ff",struct.pack("<ff",a,e))
        err=abs(a-e)
        if not math.isfinite(err) or err>atol+rtol*abs(e):
            raise ValueError(f"{name}: observed {a}, reference {e}")
        max_error=max(max_error,err)
    return max_error


def check(client, tmp, ref):
    def save(path,obj):
        (tmp/path).write_text(json.dumps(obj,allow_nan=False))
    def read(path):return json.loads((tmp/path).read_text())
    def invoke(op,src,dest):
        p=subprocess.run([client,op,"points",src,dest],cwd=tmp,capture_output=True,text=True)
        if p.returncode:raise ValueError(f"{op} failed, exit {p.returncode}: {p.stderr}")
        return json.loads(p.stdout)
    base=dict(version=1,model="manufactured-poisson-2d",step=0,parameters=ref["initial"],
              velocity=[0,0],learningRate=ref["lr"],momentum=ref["momentum"])
    save("initial",base)
    save("points",{k:ref[k] for k in ("interior","wall","flux")})
    save("exact",dict(base,parameters=[1,1]))
    results={}
    for name,op,start,end,i in (("exactSolution","evaluate","exact","preserved",0),
                                ("first","step","initial","updated",1),("second","step","updated","resumed",2)):
        got=invoke(op,start,end)
        checkpoint=read(end)
        assert checkpoint["step"]==i
        for k in ("version","model","learningRate","momentum"):
            assert checkpoint[k]==base[k]
        numerical=dict(**got["outputs"],loss=got["loss"],gradient=got["gradient"],
                       after=checkpoint["parameters"],momentum=checkpoint["velocity"])
        expected=ref[name]
        if set(numerical)!=set(expected):raise ValueError("Missing or extra compared quantities")
        errors={key:compare(numerical[key],expected[key],ref["atol"],ref["rtol"],key) for key in expected}
        results[name]=dict(maxAbsoluteErrors=errors,loss=got["loss"],gradient=got["gradient"],
                           parameters=checkpoint["parameters"],step=i)
    replay=invoke("step","updated","replay")
    assert read("replay")==read("resumed") and replay==got
    return results


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("client",type=Path)
    p.add_argument("receipt",type=Path)
    a=p.parse_args();ref=json.loads(FIXTURE.read_text())
    with tempfile.TemporaryDirectory() as d: result=check(a.client.resolve(),Path(d),ref)
    report=dict(results=result,repeatResumeIdentical=True,os=platform.mac_ver()[0],
                chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
                xcode=subprocess.check_output(["xcodebuild","-version"],text=True).strip(),
                referenceSHA256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
                clientSHA256=hashlib.sha256(a.client.read_bytes()).hexdigest())
    with a.receipt.open("x") as output:json.dump(report,output,indent=2,allow_nan=False);output.write("\n")
    print("Swift analytic solution, boundary conditions, physics-loss gradient and second SGD step passed")


if __name__=="__main__":main()
