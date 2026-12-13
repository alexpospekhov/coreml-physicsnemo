"""Run the linked ForecastClient twice with local assets and network access disabled."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("client", "release", "weather", "receipt"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    previous = json.loads((ROOT / "Docs/Compatibility/FORECAST_SDK.json").read_text())
    manifest = json.loads((args.weather / "era5/manifest.json").read_text())
    channel = manifest["channels"].index("t2m")
    states = []
    for hour in (0, 6):
        path = args.weather / "era5" / f"2018-01-01T{hour:02}Z.npy"
        if sha(path) != manifest["states"][path.name]:
            raise ValueError("ERA5 input checksum mismatch")
        states.append(np.load(path, mmap_mode="r", allow_pickle=False))
    with tempfile.TemporaryDirectory() as directory:
        work = Path(directory)
        input_file = work / "input.f32"
        states[0].astype("<f4").tofile(input_file)
        if sha(input_file) != previous["input_sha256"]:
            raise ValueError("Different raw input from interpreter control")
        cache = work / "cache"
        runs = []
        for label in ("first","repeat"):
            output = work / (label + ".f32")
            command = ["/usr/bin/sandbox-exec","-p","(version 1)(allow default)(deny network-inbound)(deny network-outbound)",
                       args.client,args.release / "catalog.json",previous["catalog_sha256"],cache,input_file,"t2m",output]
            message = subprocess.check_output(command,text=True).strip()
            if message != "t2m [K], +6 h, 720 × 1440":
                raise ValueError(message)
            files = list(cache.glob("*.mlmodelc"))
            if len(files) != 1:
                raise ValueError("Expected one compiled model")
            runs.append((sha(output), files[0].stat().st_ino))
        if runs[0] != runs[1]:
            raise ValueError("Repeated prediction or compiled artifact changed")
        field = np.fromfile(output, dtype="<f4").reshape(720,1440)
        if not np.isfinite(field).all():
            raise ValueError("Nonfinite prediction")
        weights = np.cos(np.deg2rad(90-np.arange(720)*0.25))
        def score(ref):
            diff = field.astype(np.float64) - ref
            return dict(mae_K=float(np.average(np.abs(diff).mean(axis=1), weights=weights)),
                        rmse_K=float(np.sqrt(np.average((diff*diff).mean(axis=1),weights=weights))))
        result = dict(client_sha256=sha(args.client),catalog_sha256=previous["catalog_sha256"],
                      input_sha256=sha(input_file),output_sha256=runs[0][0],network="inbound/outbound denied for both client processes",
                      fresh_cache_then_binary_identical_replay=True,same_compiled_cache_inode=True,variable="t2m",
                      valid_time="2018-01-01T06:00Z",sites=field.size,comparison_to_era5=score(states[1][channel]),
                      comparison_to_pytorch=score(np.load(args.weather/"forecast-pytorch/plus-6.npy",mmap_mode="r")[channel]),
                      interpreter_output_identical=runs[0][0]==previous["output_sha256"])
    args.receipt.write_text(json.dumps(result,indent=2)+"\n")


if __name__ == "__main__":
    main()
