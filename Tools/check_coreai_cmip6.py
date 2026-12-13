"""Check an exported full padded CMIP6 field, one model stage at a time."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from cmip6_checkpoint import restore,SHA


def digest(path):
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def field(path,channels,shift):
    a=np.memmap(path,dtype="<f4",mode="w+",shape=(1,channels,768,1536))
    y,x=np.ogrid[:768,:1536]
    for c in range(channels):
        a[0,c]=((3*y+7*x+11*c+shift)%257-128)/256.
    a.flush()
    return a


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("checkpoint","export","client","out"):p.add_argument(n,type=Path)
    a=p.parse_args()
    info=json.loads((a.export/"export.json").read_text());kind=info["kind"]
    a.out.mkdir()
    cfg=info["config"]
    n=cfg["img_in_channels"]-cfg["N_grid_channels"]
    weather_path=a.out/"weather.f32"
    field(weather_path,n,1)
    asset=a.export/f"CorrDiff-CMIP6-{kind.title()}.aimodel"
    output=a.out/"swift.f32"
    command=[a.client.resolve(),asset,weather_path,output]
    state_path=a.out/"state.f32"
    if kind=="diffusion":
        field(state_path,75,19)
        command.append(state_path)
    subprocess.run(command,check=True)
    torch.set_num_threads(2)
    model,_,_=restore(a.checkpoint,kind)
    model.to("mps")
    w=torch.from_numpy(np.memmap(weather_path,dtype="<f4",mode="c",shape=(1,n,768,1536))).to("mps")
    with torch.inference_mode():
        if kind=="regression":gold=model(torch.zeros_like(w[:,:75]),w)
        else:
            x=torch.from_numpy(np.memmap(state_path,dtype="<f4",mode="c",shape=(1,75,768,1536))).to("mps")
            gold=model(x,w,torch.tensor([0.5],device="mps"))
        reference=gold.cpu().numpy()
    del model,gold,w
    gc.collect()
    native=np.memmap(output,dtype="<f4",mode="r",shape=reference.shape)
    channel_errors=[]
    for c in range(75):
        diff=native[0,c].astype(np.float64)-reference[0,c]
        if not np.isfinite(diff).all():raise ValueError(f"Nonfinite channel {c}")
        channel_errors.append(dict(mae=float(np.abs(diff).mean()),max_abs=float(np.abs(diff).max())))
    result=dict(checkpoint_sha256=SHA[kind],client_sha256=digest(a.client),
        asset_files={str(f.relative_to(asset)):digest(f) for f in sorted(asset.rglob("*")) if f.is_file()},
        cases=[dict(normalized_condition_sha256=digest(weather_path),state_sha256=digest(state_path) if kind=="diffusion" else None,
                    output_sha256=digest(output),shape=list(reference.shape),channel_errors=channel_errors,
                    mae=float(np.mean([r['mae'] for r in channel_errors])),max_abs=max(r['max_abs'] for r in channel_errors))],
        input_kind="Synthetic normalized full-resolution checkpoint inputs")
    (a.out/"receipt.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__":main()
