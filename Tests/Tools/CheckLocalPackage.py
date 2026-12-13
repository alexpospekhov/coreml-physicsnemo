"""Exercise an already-built CLI with an engineering release (no download or build)."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile


def check(cli, release, temp):
    target = temp / "snapshot"
    shutil.copytree(release, target)
    manifest = target / "manifest.json"
    baseline = manifest.read_bytes()
    desc = json.loads(baseline)
    first = desc["cases"][0]
    case = target / first["surface"]["path"]
    raw = case.read_bytes()
    model = next(m for m in desc["models"] if m["domain"] == "surface" and m["variant"] == "fp16")
    package = target / model["package"]
    results = []
    args = [str(cli), "--manifest", str(manifest), "--domain", "surface", "--case", first["id"],
            "--cache", str(temp / "cache")]

    def invoke(name, diagnostic=None, extra=()):
        r = subprocess.run([*args, *extra], capture_output=True, text=True, timeout=90)
        if diagnostic is None:
            if r.returncode or json.loads(r.stdout)["caseID"] != first["id"]:
                raise ValueError(f"{name}: {r.stderr}")
        elif r.returncode == 0 or diagnostic.lower() not in r.stderr.lower():
            raise ValueError(f"{name}: {r.returncode}, {r.stderr}")
        results.append({"check":name, "exitCode":r.returncode})

    invoke("pristine")
    invoke("incorrect manifest digest", "manifest checksum mismatch", ["--manifest-sha256", "0"*64])
    case.write_bytes(raw+b" ")
    invoke("changed case bytes","checksum mismatch")
    case.unlink()
    invoke("case missing","missing")
    obj = json.loads(raw)
    size = model["blockSize"]
    if obj["blockSizes"] != [size] or size <= 2 or any(
            m["domain"]=="surface" and m["variant"]=="fp16" and m["blockSize"] in (1,size-1)
            for m in desc["models"]):
        raise ValueError("This integration check requires a single engineering block without a one-point/tail variant")
    obj["blockSizes"] = [size-1,1]
    case.write_text(json.dumps(obj))
    first["surface"]["sha256"] = hashlib.sha256(case.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(desc))
    invoke("unsupported partial attention block","recorded block sizes")
    manifest.write_bytes(baseline)
    case.write_bytes(raw)
    pm = package/"Manifest.json"
    original = pm.read_bytes()
    pm.write_bytes(original+b" ")
    invoke("changed package bytes with warm cache","checksum mismatch")
    pm.write_bytes(original)
    invoke("restored snapshot")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cli", type=Path, required=True)
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--temp-parent", type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(dir=args.temp_parent) as d:
        print(json.dumps(check(args.cli.resolve(), args.release.resolve(), Path(d)), indent=2))
