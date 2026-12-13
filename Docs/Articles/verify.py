"""Recompute the article tables using the accompanying CSV files."""
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import fmean

ROOT = Path(__file__).resolve().parent


def pressure():
    article = (ROOT / "transolver-cfd.md").read_text()
    cases = defaultdict(dict)
    with (ROOT / "pressure-sites.csv").open() as src:
        for row in csv.DictReader(src):
            key = (row["case"], row["domain"])
            site = int(row["site"])
            if site in cases[key]:
                raise ValueError(f"Duplicate {key} site {site}")
            cases[key][site] = tuple(float(row[k]) for k in ("coreml_Pa", "pytorch_Pa", "cfd_Pa"))
    if set(cases) != {(c, d) for c in ("run_1", "run_197") for d in ("surface", "volume")}:
        raise ValueError("Missing pressure block")
    for (case, domain), sites in cases.items():
        if len(sites) != 1024:
            raise ValueError("Unexpected sample count")
        scores = [fmean(abs(v[a] - v[b]) for v in sites.values()) for a, b in [(0, 2), (1, 2), (0, 1)]]
        line = f"| {case} | {domain.title()} | " + " | ".join(f"{s:.2f}" for s in scores) + " |"
        if line not in article:
            raise ValueError(line)
    delta = sorted(abs(a - b) for a, b, _ in cases["run_197", "surface"].values())
    p95 = delta[math.ceil(.95 * len(delta)) - 1]
    if f"**{p95:.2f} Pa**" not in article:
        raise ValueError("Pressure percentile differs")


def temperature():
    article = (ROOT / "fourcastnet-coreml.md").read_text()
    rows = defaultdict(dict)
    with (ROOT / "temperature-by-latitude.csv").open() as src:
        for row in csv.DictReader(src):
            key = (int(row["lead_h"]), row["comparison"])
            lat = float(row["latitude_deg"])
            if lat in rows[key]:
                raise ValueError(f"Duplicate {key} latitude {lat}")
            rows[key][lat] = (float(row["row_mae_K"]), float(row["row_mse_K2"]))
    for comparison, metric in (
        ("Preview Core ML vs. PyTorch", "RMSE"), ("Corrected Core ML vs. PyTorch", "RMSE"),
        ("Original PyTorch vs. ERA5", "MAE"), ("Preview Core ML vs. ERA5", "MAE"),
        ("Corrected Core ML vs. ERA5", "MAE")
    ):
        values = []
        for hour in (6, 12):
            latitudes = rows[hour, comparison]
            if set(latitudes) != {90-i*.25 for i in range(720)}:
                raise ValueError("Unexpected latitude grid")
            ws = {lat: math.cos(math.radians(lat)) for lat in latitudes}
            col = int(metric == "RMSE")
            score = sum(w * latitudes[lat][col] for lat, w in ws.items()) / sum(ws.values())
            values.append(math.sqrt(score) if col else score)
        line = f"| {comparison} | {metric} | " + " | ".join(f"{s:.3f}" for s in values) + " |"
        if line not in article:
            raise ValueError(line)


def resumed_training():
    article = (ROOT / "srresnet-3d-training.md").read_text()
    with (ROOT / "srresnet-resume.csv").open() as src:
        rows = list(csv.DictReader(src))
    if [(row["device"], int(row["step"])) for row in rows] != [("cpu", 1), ("cpu", 2), ("gpu", 1), ("gpu", 2)]:
        raise ValueError("Unexpected SGD checkpoint sequence")
    for row in rows:
        values = [float(row[name]) for name in ("maxWeightError", "runningBufferMaxAbs", "resumedPredictionMaxAbs")]
        line = f"| {row['device'].upper()} | {row['step']} | " + " | ".join(f"{x:.2e}" for x in values) + " |"
        if line not in article:
            raise ValueError(line)


def recurrent_relu():
    article = (ROOT / "recurrent-relu-gradients.md").read_text()
    with (ROOT / "recurrent-relu.csv").open() as src:
        rows = list(csv.DictReader(src))
    def scientific(value, digits, signed=False):
        fmt = ("+" if signed else "") + "." + str(digits) + "e"
        result = format(value, fmt).replace("e-0", "e-")
        return "−" + result[1:] if value < 0 else result
    if [float(row["bias_change"]) for row in rows] != [-0.0001, 0., 0.0001]:
        raise ValueError("Missing recurrent threshold control")
    for row in rows:
        bias, value, error = (float(row[k]) for k in ("bias_change","torch_fp32_preactivation","max_gradient_difference"))
        label = scientific(bias, 1, True) if bias else "0"
        line = f"| {label} | {scientific(value,5,True)} | {scientific(error,2)} |"
        if line not in article:
            raise ValueError(line)


def corrdiff():
    article = (ROOT / "corrdiff-neighborhood.md").read_text()
    with (ROOT / "corrdiff-channel-errors.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 270:
        raise ValueError("Unexpected number of channel summaries")
    for step in (1, 2, 3):
        maes, ratios = [], []
        for variant in ("legacy", "corrected"):
            block = [r for r in rows if int(r["step"]) == step and r["export"] == variant]
            if sorted(int(r["channel"]) for r in block) != list(range(45)) or any(int(r["sites"]) != 65536 for r in block):
                raise ValueError("Incorrect channel coverage")
            maes.append(sum(float(r["sum_abs_error"]) for r in block) / (45 * 65536))
            ratios.append(math.sqrt(sum(float(r["sum_sq_error"]) for r in block)
                                    / sum(float(r["sum_sq_reference"]) for r in block)))
        line = f"| {step} | {maes[0]:.5f} | {maes[1]:.5f} | {ratios[0]:.2%} | {ratios[1]:.2%} |"
        if line not in article:
            raise ValueError(line)


if __name__ == "__main__":
    pressure()
    temperature()
    resumed_training()
    recurrent_relu()
    corrdiff()
    print("Verified all five articles' numerical tables.")
