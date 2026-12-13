"""Verify the candidate NVIDIA FourCastNet v1 source against the public Core ML preview."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

import numpy as np
import torch

PIN = "c67a63995f6c8e0e557eb3d791f32f437e9b02d5"
SHA = "995cdfdc3b64330caade5518aff09e0ce8f941b4262f3f8eb792b6fea8b6423a"
STATS = {"global_means.npy":"dd207b78084ad28387c1dc1110ac6db3bc85b25182433ce854ddb8968f219921",
         "global_stds.npy":"d2adff90952d7980e1951e3b7688451dbb11b63eb04c1b43991e30b2d65e3dcb"}
ROOT = Path(__file__).resolve().parents[1]


def trained_state(checkpoint):
    with checkpoint.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=SHA:
            raise ValueError("Source checkpoint hash differs")
    with tarfile.open(checkpoint,"r:") as archive:
        cfg=json.load(archive.extractfile("args.json"))
        if (cfg["__name__"],cfg["__module__"])!=("AFNO","modulus.models.afno.afno"):
            raise ValueError("Unexpected upstream architecture")
        state=torch.load(io.BytesIO(archive.extractfile("model.pt").read()),weights_only=True,map_location="cpu")
    marker=state.pop("device_buffer")
    if marker.numel()!=0:raise ValueError("Expected the empty legacy Modulus device buffer")
    return cfg["__args__"],state


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","preview","receipt"):p.add_argument(key,type=Path)
    a=p.parse_args()
    cfg,state=trained_state(a.source/"fcn.mdlus")
    inv=json.loads((ROOT/"Docs/PHYSICSNEMO_APPLE_COVERAGE.json").read_text())
    package=next(x for x in inv["packages"] if x["name"]=="FourCastNet")
    member="Data/com.apple.CoreML/weights/weight.bin"
    blob=(a.preview/package["previewPackage"]/member).read_bytes()
    preview_sha=hashlib.sha256(blob).hexdigest()
    if preview_sha!=package["files"][member]["sha256"]: raise ValueError("Preview checksum differs")
    stats={}
    for name,sha in STATS.items():
        f=a.source/name
        if hashlib.sha256(f.read_bytes()).hexdigest()!=sha:raise ValueError("Normalization checksum differs")
        arr=np.load(f,allow_pickle=False)
        if arr.shape!=(1,26,1,1) or not np.isfinite(arr).all():raise ValueError("Invalid normalization data")
        stats[name]=dict(sha256=sha,shape=arr.shape,dtype=str(arr.dtype))
    rows=[]
    for key,t in state.items():
        values=t.detach().contiguous().numpy().reshape(-1)
        row=dict(name=key,shape=list(t.shape),elements=len(values),matched=False)
        rows.append(row)
        if values.size<64 or np.unique(values[:64]).size<16:
            row["status"]="excluded by prefix diversity or length"
            continue
        row["status"]="tested"
        # The MIL spectral path can place the real and imaginary weight planes separately.
        def locate(buf, width):
            prefix=buf[:64*width]
            offset=blob.find(prefix)
            while offset!=-1 and not blob.startswith(buf,offset):
                offset=blob.find(prefix,offset+1)
            return offset
        for dt in ("<f2","<f4"):
            buf=values.astype(dt).tobytes()
            offset=locate(buf,np.dtype(dt).itemsize)
            if offset!=-1:
                row.update(matched=True,dtype=dt,byteOffset=offset)
                break
        if not row["matched"] and ".filter." in key and t.shape[0]==2:
            for dt in ("<f2","<f4"):
                offsets=[locate(part.contiguous().numpy().astype(dt).tobytes(),np.dtype(dt).itemsize) for part in t]
                if all(offset>=0 for offset in offsets):
                    row.update(matched=True,dtype=dt,complexPlaneOffsets=offsets)
                    break
    tested=sum(r["status"]=="tested" for r in rows)
    matches=sum(r["matched"] for r in rows)
    result=dict(sourceRepo="nvidia/fourcastnet1",sourceRevision=PIN,checkpointSHA256=SHA,
                previewRevision=inv["previewHub"],previewPackage=package["previewPackage"],
                previewWeightsSHA256=preview_sha,architecture=cfg,statistics=stats,
                eligible=tested,matched=matches,tensors=rows)
    with a.receipt.open("x") as f:json.dump(result,f,indent=2);f.write("\n")
    print(f"{matches}/{tested} eligible full tensors matched ({len(rows)} total state entries)")


if __name__=="__main__":main()
