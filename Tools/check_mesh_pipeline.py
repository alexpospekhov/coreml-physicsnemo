"""Exercise native calls with the exact requests used for the upstream mesh pipeline."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

from check_mesh_client import CASES, compare


def run(client, *args):
    proc = subprocess.run([client,*args],capture_output=True,text=True)
    if proc.returncode:raise RuntimeError(f"{args}: {proc.stderr}")
    return json.loads(proc.stdout)


def read(path):
    return json.loads(path.read_text())


def check(client, meshes, references):
    cases={}
    for name in CASES:
        want=read(references/(name+"-expected.json"))
        got=run(client,"query",meshes/(name+".pmsh"),references/(name+"-request.json"))
        fields=got.pop("samples")
        got.update(fields)
        atol,rtol=(2e-6,4e-6) if name=="golden" else (2e-9,2e-8)
        errors={}
        compare(got,want,"",errors,atol,rtol)
        cases[name]=dict(nQueries=len(got["distance"]),maxErrors=errors)
    req=references/"batch-request.json"
    files=[meshes/(c["caseID"]+".pmsh") for c in read(req)["cases"]]
    batch=run(client,"batch",req,*files)
    truth=read(references/"batch-expected.json")
    metrics=truth.pop("metrics")
    errors={}
    compare(batch,truth,"",errors,0,0)
    reference=batch["stack"]["xyz"]
    predicted=dict(reference,values=[x+i/11 for i,x in enumerate(reference["values"])])
    with tempfile.TemporaryDirectory() as temp:
        request=Path(temp)/"metric.json"
        request.write_text(json.dumps(dict(predicted=predicted,reference=reference,
                                            axes={"all":None,"perChannel":1,"last":-1})))
        got_metrics=run(client,"metrics",request)
    metric_errors={}
    compare(got_metrics,metrics,"",metric_errors,2e-12,1e-12)
    return dict(cases=cases,seed=read(req)["seed"],sampleIDs=batch["stack"]["sourceID"],
                metadata=batch["metadata"],concatRows=len(batch["concat"]["batch_idx"]["values"]),
                metricErrors=metric_errors,clientSHA256=hashlib.sha256(client.read_bytes()).hexdigest())


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("client","meshes","references","receipt"):
        p.add_argument(arg,type=Path)
    a=p.parse_args()
    result=check(a.client.resolve(),a.meshes,a.references)
    with a.receipt.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print("Native queries, sampling, collators and MSE/RMSE reproduced upstream references")


if __name__=="__main__":main()
