"""Score physicsnemo-run JSON results against predeclared per-field, per-case budgets."""
import argparse
import hashlib
import json
import math
from pathlib import Path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def metrics(row, name, fields):
    records = row.get(name)
    if not isinstance(records, list):
        raise ValueError(f"Missing {name} reference for {row['caseID']}")
    by_field = {r["field"]: r for r in records}
    if len(records) != len(by_field) or set(by_field) != fields:
        raise ValueError(f"Incorrect physical channels in {name}")
    for r in records:
        if not all(math.isfinite(r[k]) for k in ("mae", "p95Absolute", "signedBias")) or min(r["mae"], r["p95Absolute"]) < 0:
            raise ValueError("Invalid error metric")
    return by_field


def qualify(manifest_path, budget_path, paths):
    raw = manifest_path.read_bytes()
    sha = digest(raw)
    manifest = json.loads(raw)
    budget_raw = budget_path.read_bytes()
    budget = json.loads(budget_raw)
    if budget["manifestSHA256"] != sha:
        raise ValueError("Budget and release manifest revisions differ")
    domain, variant = budget["domain"], budget["variant"]
    if not any(m["domain"] == domain and m["variant"] == variant for m in manifest["models"]):
        raise ValueError("Unregistered candidate")
    cases = {r["id"]:r for r in manifest["cases"]}
    held = set(budget["heldOutCases"])
    cal = set(budget["calibrationCases"])
    if not held or not cal or held & cal:
        raise ValueError("Distinct nonempty calibration and held-out case lists are required")
    if {cases[i]["sourceID"] for i in held} & {cases[i]["sourceID"] for i in cal}:
        raise ValueError("Source geometry leaked across the split")
    for split, expected in ((held, "cfdHeldOut"), (cal, "cfdCalibration")):
        if any(cases[i]["evidence"] != expected or domain not in cases[i] for i in split):
            raise ValueError("Evidence class or domain does not match the declared split")
    fields = set(budget["limits"])
    required = {"pressure_Pa", "wall_shear_x_Pa", "wall_shear_y_Pa", "wall_shear_z_Pa"} if domain == "surface" else {
        "velocity_x_m_s", "velocity_y_m_s", "velocity_z_m_s", "pressure_Pa", "turbulent_viscosity_m2_s"}
    if fields != required:
        raise ValueError("Budgets must include all physical channels")
    for limits in budget["limits"].values():
        if set(limits) != {"portMAE", "portP95", "addedCFDMAE"} or not all(math.isfinite(v) and v >= 0 for v in limits.values()):
            raise ValueError("Invalid physical-unit budgets")
    scored = {}
    for path in paths:
        report_raw = path.read_bytes()
        row = json.loads(report_raw)
        case_id = row["caseID"]
        if (row["manifestSHA256"],row["domain"],row["variant"],row["evidence"]) != (sha,domain,variant,"cfdHeldOut"):
            raise ValueError("Report does not match the held-out release candidate")
        if case_id not in held or row["sourceID"] != cases[case_id]["sourceID"] or case_id in scored:
            raise ValueError("Unexpected, mismatched or repeated report")
        port = metrics(row, "physicalParityErrors", fields)
        cfd = metrics(row, "cfdErrors", fields)
        upstream = metrics(row, "upstreamCFDErrors", fields)
        observed = {}
        for f in sorted(fields):
            values = {"portMAE":port[f]["mae"], "portP95":port[f]["p95Absolute"],
                      "addedCFDMAE":cfd[f]["mae"]-upstream[f]["mae"]}
            observed[f] = dict(values=values, limits=budget["limits"][f],
                               passed=all(v <= budget["limits"][f][k] for k,v in values.items()))
        scored[case_id] = dict(sourceID=row["sourceID"], reportSHA256=digest(report_raw), fields=observed)
    if set(scored) != held:
        raise ValueError("A held-out report is missing")
    return dict(passed=all(f["passed"] for c in scored.values() for f in c["fields"].values()),
                manifestSHA256=sha, budgetSHA256=digest(budget_raw), domain=domain, variant=variant, cases=scored)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--budget", type=Path, required=True)
    p.add_argument("reports", type=Path, nargs="+")
    args = p.parse_args()
    verdict = qualify(args.manifest, args.budget, args.reports)
    print(json.dumps(verdict, indent=2, allow_nan=False))
    raise SystemExit(0 if verdict["passed"] else 1)
