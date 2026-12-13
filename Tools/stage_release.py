"""Stage a local release snapshot atomically. Source packages and cases stay untouched.

Usage: python3 Tools/stage_release.py --plan local-plan.json --output new-snapshot
Each path in the plan is relative to the plan, or an absolute path.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile


def sha256(path):
    hash_ = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            hash_.update(block)
    return hash_.hexdigest()


def asset(path, base):
    return {"path": path.relative_to(base).as_posix(), "sha256": sha256(path)}


def identifier(value):
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", value):
        raise ValueError(f"Invalid release identifier: {value!r}")
    return value


def copy_asset(source, dest, base):
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        if sha256(source) != sha256(dest):
            raise ValueError(f"Conflicting artifacts for {dest.name}")
    else:
        shutil.copyfile(source, dest)
    return asset(dest, base)


def stage(plan_file, output):
    plan = json.loads(plan_file.read_text())
    if output.exists():
        raise ValueError(f"Destination already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=".coreml02-", dir=output.parent))
    try:
        models, cases, seen = [], {}, set()
        for model in plan["models"]:
            domain = model["domain"]
            if domain not in ("surface", "volume"):
                raise ValueError(f"Unknown domain {domain}")
            variant = identifier(model["variant"])
            size = model["blockSize"]
            if type(size) is not int or size < 1 or (domain, variant, size) in seen:
                raise ValueError("Invalid or duplicate attention block")
            seen.add((domain, variant, size))
            folder = work / domain if variant == "fp16" else work / "optional" / f"{domain}-{variant}"
            dest = folder / f"transolver-{size}.mlpackage"
            dest.parent.mkdir(parents=True, exist_ok=True)
            source = plan_file.parent / model["package"]
            if source.is_symlink() or any(p.is_symlink() for p in source.rglob("*")):
                raise ValueError("Package contains symlinks")
            shutil.copytree(source, dest, ignore=shutil.ignore_patterns(".DS_Store", "._*"))
            if not (dest / "Manifest.json").is_file():
                raise ValueError("Missing Core ML package manifest")
            stats = copy_asset(plan_file.parent / model["statistics"], folder / "global_stats.json", work)
            files = [asset(p, dest) for p in sorted(dest.rglob("*")) if p.is_file()]
            models.append(dict(domain=domain, variant=variant, blockSize=size, package=dest.relative_to(work).as_posix(),
                               files=files, statistics=stats))
        if not models:
            raise ValueError("No models supplied")
        for item in plan["cases"]:
            source = plan_file.parent / item["file"]
            data = json.loads(source.read_text())
            case_id, domain = identifier(data["caseID"]), data["domain"]
            evidence = item["evidence"]
            if evidence not in ("engineeringFixture", "cfdCalibration", "cfdHeldOut"):
                raise ValueError("Unknown evidence class")
            if (evidence == "engineeringFixture") != (data.get("referencePhysical") is None):
                raise ValueError("CFD evidence and reference arrays must agree")
            if not all((domain, "fp16", n) in seen for n in data["blockSizes"]):
                raise ValueError(f"No exact FP16 package for {case_id} attention blocks")
            entry = cases.setdefault(case_id, dict(id=case_id, sourceID=data["sourceID"], evidence=evidence))
            if domain not in ("surface", "volume") or domain in entry or entry["evidence"] != evidence or entry["sourceID"] != data["sourceID"]:
                raise ValueError(f"Inconsistent case manifest for {case_id}")
            entry[domain] = copy_asset(source, work / domain / "cases" / (case_id + ".json"), work)
        if not cases:
            raise ValueError("No cases supplied")
        manifest = dict(schemaVersion=1, version=plan["version"], models=models, cases=list(cases.values()))
        (work / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        os.rename(work, output)
    finally:
        if work.exists():
            shutil.rmtree(work)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stage(args.plan.resolve(), args.output.resolve())
