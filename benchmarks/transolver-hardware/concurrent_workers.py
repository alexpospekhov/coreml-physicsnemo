"""Compare throughput of independently scheduled inference workers using a common measurement window."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import time


def trial(args, policies, number):
    folder = args.output/str(number)
    folder.mkdir()
    gate = folder/"start.json"
    paths = [folder/f"{i}-{p}.json" for i,p in enumerate(policies)]
    workers = []
    try:
        for policy,path in zip(policies,paths):
            workers.append(subprocess.Popen([args.worker,args.compiled,args.case,policy,"4.2",path,gate]))
        deadline = time.monotonic()+60
        while not all(Path(str(p)+".ready").exists() for p in paths):
            if any(p.poll() is not None for p in workers) or time.monotonic()>deadline:
                raise RuntimeError("Workers did not reach the warm barrier")
            time.sleep(0.01)
        start = time.time()+0.3
        temp = folder/"epoch.tmp"
        temp.write_text(json.dumps(start))
        temp.replace(gate)
        for worker in workers:
            if worker.wait(timeout=30): raise RuntimeError("Inference failed")
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
                worker.wait()
    start += 0.1
    end = start+4
    streams = []
    for p in paths:
        w = json.loads(p.read_text())
        if not w["start"] <= start < end <= w["end"]: raise ValueError("Uncovered window")
        times = [ms for stamp,ms in zip(w["completionTimes"],w["milliseconds"],strict=True) if start <= stamp < end]
        streams.append(dict(policy=w["policy"],completed=len(times),median_ms=statistics.median(times),
                            reference_max_abs=w["referenceMaxAbs"]))
    return dict(start=start,end=end,streams=streams,per_second=sum(w["completed"] for w in streams)/4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("worker","compiled","case","output"):
        parser.add_argument(name,type=Path)
    parser.add_argument("--gpu-streams",type=int,choices=[1,2],default=1,
                        help="Base GPU worker count; compare with one additional GPU or ANE worker")
    args = parser.parse_args()
    args.output.mkdir()
    with (args.output/"power.jsonl").open("w") as f:
        sampler = subprocess.Popen(["macmon","pipe","-i","200"],stdout=f)
        try:
            base = ("gpu",)*args.gpu_streams
            orders = [base,base+("gpu",),base+("ane",)]
            rows = [trial(args,orders[(i//3+i%3)%3],i) for i in range(9)]
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
    samples = [json.loads(s) for s in (args.output/"power.jsonl").read_text().splitlines() if s.endswith("}")]
    for r in rows:
        vals = [s for s in samples if r["start"]+.2 <= datetime.fromisoformat(s["timestamp"]).timestamp() <= r["end"]]
        if len(vals)<8: raise ValueError("Insufficient in-window power samples")
        r["power_samples"] = len(vals)
        r["mean_W"] = {k:statistics.mean(s[k] for s in vals) for k in ("sys_power","ane_power","gpu_power","cpu_power")}
        r["system_J_per_prediction"] = r["mean_W"]["sys_power"]/r["per_second"]
    digest = lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
    receipt=dict(case_sha256=digest(args.case),worker_sha256=digest(args.worker),trials=rows)
    (args.output/"summary.json").write_text(json.dumps(receipt,indent=2)+"\n")


if __name__=="__main__": main()
