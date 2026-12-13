"""Measure synchronous Core ML predictions and sample host power in balanced order."""
import argparse
import hashlib
import platform
import time

from power_windows import integrate
from datetime import datetime
import json
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("compiled", "case", "output"):
        p.add_argument(name,type=Path)
    p.add_argument("--worker",type=Path,help="Optimized Swift worker executable")
    args = p.parse_args()
    control = json.loads((ROOT/"m3-max.json").read_text())
    def digest(path):
        with path.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
    if digest(args.case) != control["case_sha256"] or digest(args.compiled/"weights/weight.bin") != control["weights_sha256"]:
        raise ValueError("Compiled weights or case differ from the pinned control")
    worker = [args.worker.resolve()] if args.worker else ["swift","-O",ROOT/"measure.swift"]
    args.output.mkdir()
    power = args.output/"power.jsonl"
    windows = []
    with power.open("w") as stream:
        sampler = subprocess.Popen(["macmon","pipe","-i","200"],stdout=stream)
        try:
            def wait_for_sample(after_epoch):
                deadline = time.monotonic()+10
                while time.monotonic()<deadline:
                    if sampler.poll() is not None:
                        raise RuntimeError("Power sampler stopped early")
                    for line in reversed(power.read_text().splitlines()):
                        if line.endswith("}"):
                            epoch = datetime.fromisoformat(json.loads(line)["timestamp"]).timestamp()
                            if epoch >= after_epoch: return
                            break
                    time.sleep(.05)
                raise RuntimeError("Timed out waiting for a meter sample")
            wait_for_sample(time.time())
            for i, policy in enumerate(("ane","gpu","all", "gpu","all","ane", "all","ane","gpu")):
                path = args.output/f"{i}-{policy}.json"
                subprocess.run([*worker,args.compiled,args.case,policy,"4",path],check=True)
                windows.append(json.loads(path.read_text()))
            # Continue sampling past the final endpoint; incomplete coverage is rejected below.
            wait_for_sample(windows[-1]["end"])
        finally:
            sampler.terminate()
            sampler.wait(timeout=10)
    samples = [json.loads(line) for line in power.read_text().splitlines() if line.endswith("}")]
    timestamps = [datetime.fromisoformat(x["timestamp"]).timestamp() for x in samples]
    watts = [x["sys_power"] for x in samples]
    rows = []
    for w in windows:
        t = w["milliseconds"]
        data = [x for x in samples if w["start"]+0.2 <= datetime.fromisoformat(x["timestamp"]).timestamp() <= w["end"]]
        if len(data)<8: raise ValueError("Insufficient in-window power samples")
        means = {k:statistics.mean(x[k] for x in data) for k in ("cpu_power","gpu_power","ane_power","sys_power")}
        energy = integrate(timestamps,watts,w["start"],w["end"],len(t),0.6)
        rows.append(dict(policy=w["policy"],start_epoch=w["start"],end_epoch=w["end"],predictions=len(t),power_samples=len(data),median_ms=statistics.median(t),
                         mean_ms=statistics.mean(t),mean_W=means,
                         system_J_per_prediction=energy["joules_per_prediction"],
                         max_abs_vs_reference=w["referenceMaxAbs"]))
    aggregates = {}
    for policy in ("ane","gpu","all"):
        group = [r for r in rows if r["policy"] == policy]
        aggregates[policy] = {field:statistics.median(r[field] for r in group)
                              for field in ("median_ms","system_J_per_prediction","max_abs_vs_reference")}
    report = {field:control[field] for field in ("checkpoint_sha256","case_sha256","input_fp16_sha256","batch","points","precision","weights_sha256")}
    report.update(chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
                  macos=platform.mac_ver()[0], worker_sha256=digest(args.worker) if args.worker else None, compiled_graph_sha256=digest(args.compiled/"model.mil"),
                  power_trace_sha256=digest(power), energy_domain="macmon sys_power, gross system sensor, linear interpolation",
                  trials=rows,aggregates=aggregates)
    (args.output/"apple-result.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    (args.output/"summary.json").write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__": main()
