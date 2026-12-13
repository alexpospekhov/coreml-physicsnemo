#!/usr/bin/env python3
"""Single-source-of-truth paper number generator and claim_audit.json verifier (inspired by Qupertino, arXiv:2609.19147).

Reads all verified JSON/TSV receipts under Docs/Compatibility/ and hf-dataset-coreai-v1/release.json,
emits Docs/Articles/arxiv/generated_numbers.tex (LaTeX macros) and Docs/Articles/arxiv/claim_audit.json.
"""
import csv
import hashlib
import json
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ART = Path(os.environ.get("COREML02_ARTIFACTS", str(REPO.parent / f"{REPO.name}-artifacts")))
COMPAT = REPO / "Docs" / "Compatibility"
ARXIV_DIR = REPO / "Docs" / "Articles" / "arxiv"
ARXIV_DIR.mkdir(parents=True, exist_ok=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def main():
    macros = {}
    audit = []

    def record(macro_name: str, value: str, source_file: Path, field_path: str):
        macros[macro_name] = value
        try:
            src_str = str(source_file.relative_to(REPO))
        except ValueError:
            try:
                src_str = str(source_file.relative_to(ART))
            except ValueError:
                src_str = source_file.name
        audit.append({
            "macro": f"\\{macro_name}",
            "value": value,
            "source": src_str,
            "field": field_path,
            "source_sha256": sha256_file(source_file)[:16],
        })

    # 1. Upstream 32/32 registry count
    up_path = COMPAT / "upstream.tsv"
    reg_total = reg_verified = reg_unmapped = 0
    with open(up_path) as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row["id"].startswith("registry:"):
                reg_total += 1
                if row["swift_status"].startswith("verified"):
                    reg_verified += 1
                elif row["swift_status"] == "unmapped":
                    reg_unmapped += 1
    record("NumArchTotal", str(reg_total), up_path, "count(id starts registry:)")
    record("NumArchVerified", str(reg_verified), up_path, "count(swift_status verified*)")
    record("NumArchUnmapped", str(reg_unmapped), up_path, "count(swift_status == unmapped)")

    # 2. Core AI 26/26 checkpoint inventory
    inv_path = COMPAT / "coreai-weight-inventory.json"
    inv = load_json(inv_path)
    record("NumCkptTotal", str(inv["distinct_checkpoints"]), inv_path, "distinct_checkpoints")
    record("NumCkptExecuted", str(inv["executed_checkpoints"]), inv_path, "executed_checkpoints")

    # 3. HF Dataset release.json
    rel_path = ART / "hf-dataset-coreai-v1" / "release.json"
    rel = load_json(rel_path)
    record("NumHFModels", str(rel["stagedCoreAIModels"]), rel_path, "stagedCoreAIModels")
    record("HFSizeGB", f"{rel['stagedCoreAIBytes']/1e9:.2f}", rel_path, "stagedCoreAIBytes / 1e9")
    record("HFSizeGiB", f"{rel['stagedCoreAIBytes']/(1024**3):.2f}", rel_path, "stagedCoreAIBytes / 2^30")
    record("CatalogSHAShort", rel["coreaiCatalogSHA256"][:12], rel_path, "coreaiCatalogSHA256[:12]")

    # 4. Key MLX regression worst-case bounds
    dpot_p = COMPAT / "DPOT_REGRESSION.json"
    dpot = load_json(dpot_p)["results"]
    record("DPOTMaxOut", f"{max(r['maxOutputAbs'] for r in dpot):.2e}", dpot_p, "max(maxOutputAbs)")
    record("DPOTMaxPGrad", f"{max(r['maxParamGradAbs'] for r in dpot):.2e}", dpot_p, "max(maxParamGradAbs)")

    diff_p = COMPAT / "DIFFUSION_UNETS_REGRESSION.json"
    diff = load_json(diff_p)["results"]
    record("DiffUNetMaxPGrad", f"{max(r['maxParamGradAbs'] for r in diff):.2e}", diff_p, "max(maxParamGradAbs)")

    ba_p = COMPAT / "BATCH_A_REGRESSION.json"
    ba = load_json(ba_p)["results"]
    swin_rows = [r for r in ba if "swin" in (r.get("case") or r.get("architecture") or "").lower()]
    vfgn_rows = [r for r in ba if "vfgn" in (r.get("case") or r.get("architecture") or "").lower()]
    record("SwinMaxOut", f"{max(r['maxOutputAbs'] for r in swin_rows):.2e}", ba_p, "max(swinrnn maxOutputAbs)")
    record("VFGNMaxOut", f"{max(r['maxOutputAbs'] for r in vfgn_rows):.2e}", ba_p, "max(vfgn maxOutputAbs)")

    tr_p = COMPAT / "TRANSOLVER_REGRESSION.json"
    tr = load_json(tr_p)["results"]
    record("TransolverMLXOut", f"{max(r['maxOutputAbs'] for r in tr):.2e}", tr_p, "max(maxOutputAbs)")
    record("TransolverMLXPGrad", f"{max(r['maxParamGradAbs'] for r in tr):.2e}", tr_p, "max(maxParamGradAbs)")

    fg_p = COMPAT / "FIGCONVUNET_REGRESSION.json"
    fg = load_json(fg_p)["results"]
    record("FIGConvMLXOut", f"{max(r['maxOutputAbs'] for r in fg):.2e}", fg_p, "max(maxOutputAbs)")
    record("FIGConvMLXPGrad", f"{max(r['maxParamGradAbs'] for r in fg):.2e}", fg_p, "max(maxParamGradAbs)")

    # 5. Core AI parity highlights
    hrrr_p = COMPAT / "COREAI_CORRDIFF_ERA5_HRRR.json"
    hrrr = load_json(hrrr_p)
    record("HRRRParamsM", f"{hrrr['parameters']/1e6:.1f}", hrrr_p, "parameters / 1e6")
    record("HRRRMAE", f"{hrrr['cases'][0]['mae']:.2e}", hrrr_p, "cases[0].mae")

    dist_p = COMPAT / "COREAI_CORRDIFF_ERA5_HRRR_DISTIL.json"
    dist = load_json(dist_p)
    record("HRRRDistilParamsM", f"{dist['parameters']/1e6:.1f}", dist_p, "parameters / 1e6")
    record("HRRRDistilMAE", f"{dist['cases'][0]['mae']:.2e}", dist_p, "cases[0].mae")

    fcn_p = COMPAT / "COREAI_FOURCASTNET_V1.json"
    fcn = load_json(fcn_p)
    record("FCNCoreAITempMAE", f"{fcn['cases'][0]['t2m_weighted_mae_vs_pytorch_K']:.2e}", fcn_p, "cases[0].t2m_weighted_mae_vs_pytorch_K")

    # 6. Instruments Core AI timing + placement
    inst_p = COMPAT / "COREAI_INSTRUMENTS_BENCHMARK.json"
    inst = load_json(inst_p)
    by_model_inst = {m["model"]: m for m in inst["models"]}
    total_ane_intervals = sum(m["instruments_coreai"]["ane_interval_count"] for m in inst["models"])
    record("TotalANEIntervals", str(total_ane_intervals), inst_p, "sum(ane_interval_count)")
    name_map = {
        "DLWP-CS64": "DLWP",
        "Transolver-Surface": "Transolver",
        "GeoTransolver-Surface": "GeoTransolver",
        "FIGConvNet-DrivAerML-Surface": "FIGConvNet",
        "DoMINO-Surface": "DoMINO",
        "FourCastNet-v1": "FourCastNet",
        "StormCast-v1-UNet": "StormCastUNet",
    }
    for mname, prefix in name_map.items():
        m = by_model_inst[mname]
        record(f"{prefix}WarmMs", f"{m['instruments_coreai']['xctrace_warm_median_ms']:.2f}", inst_p, f"{mname}.xctrace_warm_median_ms")
        record(f"{prefix}CompileMs", f"{m['instruments_coreai']['compile_asset_ms']:.1f}", inst_p, f"{mname}.compile_asset_ms")

    # 7. Energy benchmark (macmon per-domain)
    en_p = COMPAT / "COREAI_ENERGY_BENCHMARK.json"
    if en_p.exists():
        en = load_json(en_p)
        by_model_en = {m["model"]: m for m in en["models"]}
        max_ane_w = max(m["power_watts"]["ane_only_w"] for m in en["models"])
        record("MaxANEWatts", f"{max_ane_w:.4f}", en_p, "max(ane_only_w)")
        for mname, prefix in name_map.items():
            e = by_model_en[mname]
            record(f"{prefix}GPUW", f"{e['power_watts']['gpu_only_w']:.1f}", en_p, f"{mname}.power_watts.gpu_only_w")
            record(f"{prefix}SoCW", f"{e['power_watts']['soc_chip_w']:.1f}", en_p, f"{mname}.power_watts.soc_chip_w")
            record(f"{prefix}SysW", f"{e['power_watts']['whole_system_w']:.1f}", en_p, f"{mname}.power_watts.whole_system_w")
            record(f"{prefix}GPUJ", f"{e['energy_joules_per_prediction']['gpu_only_j']:.3f}", en_p, f"{mname}.energy_joules_per_prediction.gpu_only_j")
            record(f"{prefix}SoCJ", f"{e['energy_joules_per_prediction']['soc_chip_j']:.3f}", en_p, f"{mname}.energy_joules_per_prediction.soc_chip_j")
            record(f"{prefix}SysJ", f"{e['energy_joules_per_prediction']['whole_system_j']:.3f}", en_p, f"{mname}.energy_joules_per_prediction.whole_system_j")

    # Emit generated_numbers.tex
    tex_lines = [
        "% Auto-generated by Tools/gen_paper_numbers.py — DO NOT EDIT BY HAND",
        "% Every macro is verified against Docs/Compatibility/*.json and logged in claim_audit.json",
    ]
    for k, v in sorted(macros.items()):
        tex_lines.append(f"\\newcommand{{\\{k}}}{{{v}}}")
    (ARXIV_DIR / "generated_numbers.tex").write_text("\n".join(tex_lines) + "\n")

    # Emit claim_audit.json
    (ARXIV_DIR / "claim_audit.json").write_text(json.dumps({
        "generator": "Tools/gen_paper_numbers.py",
        "total_macros": len(macros),
        "claims": audit,
    }, indent=2) + "\n")

    print(f"GENERATED {len(macros)} verified LaTeX macros -> {ARXIV_DIR / 'generated_numbers.tex'}")
    print(f"GENERATED claim audit -> {ARXIV_DIR / 'claim_audit.json'}")


if __name__ == "__main__":
    main()
