"""Compare every FNO output, input gradient and trainable parameter gradient on CPU and GPU."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import struct
import subprocess
import tempfile


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def compare(actual, expected, name, atol, rtol):
    if actual["shape"] != expected["shape"] or actual["dtype"] != expected["dtype"] or actual["dtype"]!="float32":
        raise ValueError(f"{name}: tensor spec differs")
    if len(actual["values"])!=math.prod(expected["shape"]):raise ValueError(f"{name}: size mismatch")
    maximum=0.
    for i,(x,y) in enumerate(zip(actual["values"],expected["values"],strict=True)):
        x,y=struct.unpack("<ff",struct.pack("<ff",x,y))
        delta=abs(x-y)
        if not math.isfinite(delta) or delta>atol+rtol*abs(y):
            raise ValueError(f"{name}[{i}]: {x} versus {y}, delta={delta}")
        maximum=max(maximum,delta)
    return maximum


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("client",type=Path)
    p.add_argument("cases",type=Path)
    p.add_argument("receipt",type=Path)
    args=p.parse_args()
    manifest=json.loads((args.cases/"manifest.json").read_text())
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        for case in manifest["cases"]:
            folder=args.cases/case["case"]
            for k,sha in case["hashes"].items():
                if digest(folder/(k+".json"))!=sha:raise ValueError(f"Changed {case['case']}/{k}")
            ref=json.loads((folder/"reference.json").read_text())
            for device in ("cpu","gpu"):
                row=dict(case=case["case"],device=device,passed=False)
                rows.append(row)
                rt=Path(tmp)/(case["case"]+"-"+device+".json")
                proc=subprocess.run([args.client.resolve(),folder/"state.json",folder/"input.json",rt,device],capture_output=True,text=True)
                if proc.returncode:
                    row.update(exitCode=proc.returncode,diagnostic=proc.stderr[-2000:])
                    continue
                try:
                    got=json.loads(proc.stdout)
                    if set(got)!=set(ref) or set(got["parameterGradients"])!=set(ref["parameterGradients"]):
                        raise ValueError("Unexpected output/gradient keys")
                    def error(a,b,key):return compare(a,b,key,manifest["atol"],manifest["rtol"])
                    row["maxAbs"]={k:error(got[k],ref[k],k) for k in ("prediction","loss","inputGradient")}
                    row["parameterGradientMaxAbs"]={k:error(got["parameterGradients"][k],v,k) for k,v in ref["parameterGradients"].items()}
                    native=json.loads(rt.read_text()); orig=json.loads((folder/"state.json").read_text())
                    if set(native["parameters"])!=set(orig["parameters"]):raise ValueError("Round-trip names differ")
                    for k,t in orig["parameters"].items():compare(native["parameters"][k],t,k,0,0)
                    if any(native[k]!=orig[k] for k in ("schemaVersion","architecture","frozenParameters")):
                        raise ValueError("Round-trip configuration differs")
                    row["passed"]=True
                except (KeyError,ValueError) as exc:row["diagnostic"]=str(exc)
    report=dict(clientSHA256=digest(args.client),referenceManifestSHA256=digest(args.cases/"manifest.json"),
                chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
                os=platform.mac_ver()[0],results=rows)
    with args.receipt.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")
    print(sum(x["passed"] for x in rows),"/",len(rows),"passed")
    for row in rows:
        if not row["passed"]:print(row["case"],row["device"],row["diagnostic"][:250])
    return int(not all(x["passed"] for x in rows))


if __name__=="__main__":raise SystemExit(main())
