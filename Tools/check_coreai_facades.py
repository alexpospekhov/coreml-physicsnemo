"""Export the authors' trained facade generator to Core AI and run its paired test images in Swift."""
import argparse
import copy
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile

import numpy as np
import torch
from PIL import Image
from coreai_torch import TorchConverter, get_decomp_table
from coreai_torch.debugging.torch_utils import save_intermediates
from pix2pix_facades import ARCHIVE, WEIGHTS, build, configuration, digest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("source","client","output"):
        p.add_argument(name,type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    root=args.source
    weights=root/"facades_label2photo.pth"
    archive=root/"facades.tar.gz"
    if digest(weights)!=WEIGHTS or digest(archive)!=ARCHIVE: raise ValueError("Unrecognized publisher inputs")
    cfg=configuration(3,3,2,64,8,8,0,norm="batch",unet=True,dropout=True)
    net=build(cfg).eval()
    net.netG.load_state_dict(torch.load(weights,weights_only=True,map_location="cpu"),strict=True)
    args.output.mkdir()
    asset=args.output/"Pix2Pix-Facades.aimodel"
    old=json.loads((Path(__file__).resolve().parents[1]/"Docs/Compatibility/PIX2PIX_FACADES.json").read_text())
    with torch.inference_mode(),tarfile.open(archive,"r:gz") as tar:
        rows=[]
        for case in old["cases"]:
            member=case["member"]
            pair=np.asarray(Image.open(io.BytesIO(tar.extractfile(member).read())).convert("RGB"))
            x=np.ascontiguousarray(pair[:,256:].transpose(2,0,1)[None].astype("f")/127.5-1)
            if hashlib.sha256(x.tobytes()).hexdigest()!=case["inputSHA256"]: raise ValueError("Image preprocessing mismatch")
            y=net(torch.from_numpy(x)).numpy()
            photo=pair[:,:256].transpose(2,0,1)[None]
            ref_photo=float(np.abs((y.astype("d")+1)*127.5-photo).mean())
            if abs(ref_photo-case["torchVsPhotoMAE"])>1e-4: raise ValueError("PyTorch reference drift")
            if not rows:
                half=copy.deepcopy(net.netG).eval().half()
                ep=torch.export.export(half,(torch.from_numpy(x).half(),)).run_decompositions(get_decomp_table())
                program=TorchConverter().add_exported_program(ep,input_names=["labels"],output_names=["facade"]).to_coreai()
                program.save_asset(asset)
                save_intermediates(ep,(torch.from_numpy(x).half(),),args.output,
                                   coreai_program=program,model_name="Pix2Pix-Facades")
                with (args.output/"inspect.json").open("w") as f:
                    subprocess.run(["xcrun","coreai-build","inspect",asset,"--ops","--json"],stdout=f,check=True)
            x.astype("<f2").tofile(args.output/"input.f16")
            output=args.output/(Path(member).stem+".f32")
            subprocess.run([args.client.resolve(),asset,args.output/"input.f16",output],check=True)
            pred=np.fromfile(output,"<f4").reshape(y.shape)
            delta=np.abs(pred.astype("d")-y)
            if not np.isfinite(delta).all():raise ValueError("Nonfinite Swift output")
            rows.append(dict(member=member,input_sha256=case["inputSHA256"],output_sha256=digest(output),
                max_abs=float(delta.max()),mae_vs_pytorch_rgb=float(delta.mean()*127.5),
                mae_vs_photo_rgb=float(np.abs((pred.astype("d")+1)*127.5-photo).mean()),pytorch_mae_vs_photo_rgb=ref_photo))
    result=dict(checkpoint_sha256=WEIGHTS,archive_sha256=ARCHIVE,model=asset.name,split="test",torch=str(torch.__version__),
        parameters=sum(p.numel() for p in net.parameters()),client_sha256=digest(args.client),
        asset_files={str(f.relative_to(asset)):digest(f) for f in sorted(asset.rglob("*")) if f.is_file()},
        signature=json.loads((args.output/"inspect.json").read_text())["summary"]["functions"],cases=rows)
    (args.output/"receipt.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")


if __name__=="__main__": main()
