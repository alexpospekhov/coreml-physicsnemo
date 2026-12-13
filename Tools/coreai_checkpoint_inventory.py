"""Inventory pinned trained model files and join Core AI evidence by checkpoint digest."""
import argparse
import json
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
PROOF = ROOT/"Docs/Compatibility"
SOURCES = {
    "domino_drivaerml":"35b1bf1edafdaa2600d16182825890cd51c07427",
    "geotransolver_drivaerml":"626c1158e14f6994382924055aa871f863ff8a8c",
    "transolver_drivaerml":"96477aeb86d24c26ccf0797bca1b3851268017d0",
    "figconvnet_drivaerml_surface":"49afb15f873c31134896f2e81fa8a3bff9c54790",
    "fourcastnet1":"c67a63995f6c8e0e557eb3d791f32f437e9b02d5",
    "corrdiff-cosmo-era5":"9e2e2388fc29e4a1aabc3d5869644c441d79af83",
    "corrdiff-era5-hrrr":"4534aa2d3d7a32157a10a54ee540d60693fab1b0",
    "corrdiff-cmip6-era5":"dc7c6611e11d1eb6f56819825de1c2b2bc8629fd",
    "stormcast-conus":"bc8dd783f96fe0fa75fcff5bb67f66b549a5299f",
    "stormcast-v1-era5-hrrr":"0889757b89ca2db59e6ee18cc8e7c44c14d41dc5",
}


def inventory():
    rows,companions=[],[]
    for repo,rev in sorted(SOURCES.items()):
        base=f"https://huggingface.co/nvidia/{repo}"
        with urllib.request.urlopen(f"https://huggingface.co/api/models/nvidia/{repo}/revision/{rev}?blobs=true",timeout=30) as response:
            info=json.load(response)
        if info["sha"]!=rev:raise ValueError("Revision mismatch for "+repo)
        for file in info["siblings"]:
            name=file["rfilename"]
            if not name.endswith((".mdlus",".pt",".pth",".safetensors")):continue
            record=dict(source=base,revision=rev,file=name,sha256=file["lfs"]["sha256"],bytes=file["size"])
            if Path(name).name=="checkpoint.0.501.pt":
                companions.append(record)
            else:rows.append(record)
    dlwp=json.loads((PROOF/"COREAI_DLWP_ERA5.json").read_text())
    pix=json.loads((PROOF/"PIX2PIX_FACADES.json").read_text())
    mod=json.loads((PROOF/"MODAFNO_ERA5.json").read_text())
    mgn=json.loads((PROOF/"MESHGRAPH_CYLINDER.json").read_text())
    for source,revision,file,sha in [
        (dlwp["source"],"v0.2","dlwp.mdlus",dlwp["checkpoint_sha256"]),
        (pix["modelURL"],pix["publisherRecipe"],"facades_label2photo.pth",pix["checkpointSHA256"]),
        ("https://catalog.ngc.nvidia.com/orgs/nvidia/teams/earth-2/models/afno_dx_fi-v1-era5",mod["modelVersion"],"fcinterp-modafno-2x2.mdlus",mod["checkpointSHA256"]),
        ("https://catalog.ngc.nvidia.com/orgs/nvidia/teams/modulus/models/modulus_ns_meshgraphnet","archive-sha256","ngc.zip",mgn["checkpointSHA256"])]:
        rows.append(dict(source=source,revision=revision,file=file,sha256=sha))
    evidence={}
    for receipt in sorted(PROOF.glob("COREAI_*.json")):
        doc=json.loads(receipt.read_text())
        sha=doc.get("checkpoint_sha256") or doc.get("checkpoint_archive_sha256")
        if sha and doc.get("asset_files") and doc.get("client_sha256",doc.get("swift_client_sha256")) and (doc.get("cases") or doc.get("leads")):
            evidence[sha]=receipt.name
    if evidence.keys()-{r["sha256"] for r in rows}:raise ValueError("Measured checkpoint missing from inventory")
    for row in rows:
        row["swift_coreai_receipt"]=evidence.get(row["sha256"])
    audits={r["sha256"]:r for r in json.loads((PROOF/"DRIVAER_TRAINING_COMPANIONS.json").read_text())}
    if set(audits)!={r["sha256"] for r in companions}:
        raise ValueError("Training companion inventory differs from the audited archives")
    for item in companions:
        audit=audits[item["sha256"]]
        if set(audit["top_level"])-{"optimizer_state_dict","scheduler_state_dict","scaler_state_dict","epoch"}:
            raise ValueError("Unexpected state in training companion")
        item["audit"]="DRIVAER_TRAINING_COMPANIONS.json"
    return dict(scope="Initial publisher discovery: ten named HF repositories and four pinned external sources. Further PhysicsNeMo publishers and example families remain to inventory.",
        distinct_checkpoints=len({r["sha256"] for r in rows}),executed_checkpoints=len(evidence),checkpoints=rows,
        training_companions=companions)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path)
    args=p.parse_args();args.output.write_text(json.dumps(inventory(),indent=2)+"\n")
