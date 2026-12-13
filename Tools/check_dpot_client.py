"""Validate full 2D DPOTNet and 3D DPOTNet3D forward, all parameter/input VJPs, and state round-trip on CPU and GPU."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from safetensors.numpy import load_file
from check_fno_client import digest


def run(client: Path, controls: Path, receipt: Path):
    manifest = json.loads((controls / "manifest.json").read_text())
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        for case in manifest["cases"]:
            folder = controls / case["name"]
            for filename, key in (
                ("state", "stateSHA256"),
                ("input", "inputSHA256"),
                ("reference", "referenceSHA256"),
            ):
                if digest(folder / (filename + ".safetensors")) != case[key]:
                    raise ValueError("Changed fixture: " + filename)
            expected = load_file(folder / "reference.safetensors")
            weights = load_file(folder / "state.safetensors")
            cfg = work / "config.json"
            cfg.write_text(json.dumps(case["config"]))
            for dev in ("cpu", "gpu"):
                out = work / "output.safetensors"
                subprocess.run([str(client), "dpot-check", str(cfg), str(folder), str(out), dev], check=True)
                actual = load_file(out)
                state = load_file(work / "output.state.safetensors")
                if actual.keys() != expected.keys() or state.keys() != weights.keys():
                    raise ValueError(f"Key mismatch: {set(actual) ^ set(expected)}")
                for k in weights:
                    np.testing.assert_array_equal(state[k], weights[k], err_msg=k)
                maxima = {}
                for k, v in expected.items():
                    a = actual[k]
                    if a.shape != v.shape or a.dtype != v.dtype:
                        raise ValueError(f"Shape/dtype mismatch for {k}: {a.shape}/{a.dtype} vs {v.shape}/{v.dtype}")
                    np.testing.assert_allclose(a, v, atol=manifest["atol"], rtol=manifest["rtol"], err_msg=f"{case['name']} {dev} {k}")
                    maxima[k] = float(np.max(np.abs(a - v)))
                rows.append(dict(
                    case=case["name"],
                    device=dev,
                    stateSHA256=case["stateSHA256"],
                    roundtripExact=True,
                    maxOutputAbs=maxima["output"],
                    maxInputGradAbs=maxima["inputGradient"],
                    maxParamGradAbs=max(v for k, v in maxima.items() if k.startswith("gradient.")),
                    parameterTensors=case["parameterTensors"],
                ))
    receipt.write_text(json.dumps(dict(
        manifestSHA256=digest(controls / "manifest.json"),
        clientSHA256=digest(client),
        atol=manifest["atol"],
        rtol=manifest["rtol"],
        results=rows,
    ), indent=2, allow_nan=False) + "\n")
    print(f"DPOT PASS: {len(rows)} 2D/3D CPU/GPU forward+VJP cases passed!")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("client", "controls", "receipt"):
        p.add_argument(n, type=Path)
    a = p.parse_args()
    run(a.client.resolve(), a.controls, a.receipt)
