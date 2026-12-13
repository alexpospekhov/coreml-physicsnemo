"""Join measured Apple and CUDA single-worker receipts for the pinned Transolver experiment."""
import argparse
import json
import math
from pathlib import Path
from statistics import median
from power_windows import wall_trials


def compare(apple, cuda):
    for field in ("checkpoint_sha256", "case_sha256", "input_fp16_sha256", "batch", "points", "precision"):
        if cuda[field] != apple[field]:
            raise ValueError(f"Workloads differ in {field}")
    if not cuda["gpu"] or not cuda["uuid"] or not cuda["driver"] or not cuda["cuda"]:
        raise ValueError("Missing CUDA hardware/runtime identity")
    if cuda["energy_scope"] != "GPU device cumulative NVML counter":
        raise ValueError("Unrecognized CUDA energy measurement domain")
    if not math.isfinite(cuda["pressure_mae_vs_pytorch_Pa"]) or cuda["pressure_mae_vs_pytorch_Pa"] < 0:
        raise ValueError("Invalid CUDA numerical result")
    windows = []
    for r in cuda["runs"]:
        times = r["milliseconds"]
        if not times or not all(math.isfinite(t) and t>0 for t in times):
            raise ValueError("Invalid CUDA timing samples")
        duration = r["end_epoch"] - r["start_epoch"]
        if not math.isfinite(duration) or duration < 3.99 or abs(sum(times)/1000-duration) > max(.05,.02*duration):
            raise ValueError("Synchronous prediction times do not cover the recorded window")
        initial,final = r["board_start_J"],r["board_end_J"]
        if (initial is None) != (final is None):
            raise ValueError("Incomplete NVML counter pair")
        measured = None
        if initial is not None:
            measured = (final-initial)/len(times)
            if not math.isfinite(measured) or measured<=0 or not math.isclose(measured,r["board_J_per_prediction"]):
                raise ValueError("Invalid or inconsistent device energy counter")
        elif r["board_J_per_prediction"] is not None:
            raise ValueError("Device energy estimate has no measured counter")
        windows.append((median(times),measured))
    if len(windows)!=3: raise ValueError("Three CUDA windows required")
    cuda_ms = median(t for t,_ in windows)
    board = [j for _,j in windows if j is not None]
    return dict(workload="run_197 surface, 1024 sites, single worker",cuda_gpu=cuda["gpu"],
                cuda_median_ms=cuda_ms,cuda_board_J_per_prediction=median(board) if len(board)==3 else None,
                cuda_pressure_mae_vs_reference_Pa=cuda["pressure_mae_vs_pytorch_Pa"],
                apple={p:dict(apple_median_ms=v["median_ms"],cuda_latency_divided_by_apple_latency=cuda_ms/v["median_ms"],
                              apple_gross_system_J_per_prediction=v["system_J_per_prediction"])
                       for p,v in apple["aggregates"].items()},
                comparable_energy_ratio=None,energy_comparison="Mac system sensor and NVIDIA board counter have different scopes.")


def add_wall_measurements(report, apple, cuda, apple_meter, cuda_meter):
    apple_windows = [(r["start_epoch"],r["end_epoch"],r["predictions"]) for r in apple["trials"]]
    cuda_windows = [(r["start_epoch"],r["end_epoch"],len(r["milliseconds"])) for r in cuda["runs"]]
    mac = wall_trials(apple_meter,apple_windows)
    nvidia = wall_trials(cuda_meter,cuda_windows)
    if mac["host"] == nvidia["host"] or mac["csv_sha256"] == nvidia["csv_sha256"]:
        raise ValueError("Expected distinct machines and recordings")
    cuda_j = median(w["joules_per_prediction"] for w in nvidia["windows"])
    ratios = {}
    for policy in report["apple"]:
        windows = [w["joules_per_prediction"] for w,r in zip(mac["windows"],apple["trials"],strict=True)
                   if r["policy"] == policy]
        if len(windows)!=3: raise ValueError("Three metered Apple windows required for each policy")
        ratios[policy] = cuda_j/median(windows)
    report.update(energy_comparison="Median gross AC-input joules per completed prediction",
                  comparable_energy_ratio=dict(cuda_over_apple=ratios),wall_measurements=dict(apple=mac,cuda=nvidia))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apple",type=Path)
    parser.add_argument("cuda",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--apple-meter",type=Path)
    parser.add_argument("--cuda-meter",type=Path)
    args=parser.parse_args()
    if bool(args.apple_meter) != bool(args.cuda_meter):
        parser.error("Supply both meter recordings together")
    apple,cuda=json.loads(args.apple.read_text()),json.loads(args.cuda.read_text())
    result=compare(apple,cuda)
    if args.apple_meter:
        add_wall_measurements(result,apple,cuda,args.apple_meter,args.cuda_meter)
    args.output.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
