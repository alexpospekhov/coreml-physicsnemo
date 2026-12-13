"""Run the authors' trained facades generator through PhysicsNeMo and the native Swift client."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

import numpy as np
from PIL import Image
import torch
from safetensors.torch import load_file
from physicsnemo.models.pix2pix.pix2pixunet import UnetSkipConnectionBlock
from check_fno_client import digest
from pix2pix_reference import configuration,convert,build

WEIGHTS="f0f0d1cc1400b5d38f1f712ded5e90e438ffe03ceb6289374ec2dcfa146e05a6"
ARCHIVE="2f6b361ffb980763db3a7462bbe271c3a0f2ce6d8643f8534024e56681cf2f2a"
URL="https://efrosgans.eecs.berkeley.edu/pix2pix"
ATOL,RTOL=3e-4,6e-4


def skip_control(block,x,keep_before_activation):
    shortcut=x.clone() if keep_before_activation and not block.outermost else x
    y=x
    for layer in block.model:
        y=skip_control(layer,y,keep_before_activation) if isinstance(layer,UnetSkipConnectionBlock) else layer(y)
    return y if block.outermost else torch.cat((shortcut,y),dim=1)


def get(path,url,sha):
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent,delete=False) as f:tmp=Path(f.name)
        try:
            subprocess.run(["curl","-fLsS","--retry","2","--max-time","180","-o",tmp,url],check=True)
            if digest(tmp)!=sha:raise ValueError("Publisher download checksum differs")
            tmp.replace(path)
        finally:tmp.unlink(missing_ok=True)
    if digest(path)!=sha:raise ValueError("Unexpected asset digest: "+path.name)


def run(root,client,receipt):
    root.mkdir(parents=True,exist_ok=True);torch.set_num_threads(2)
    archive=root/"facades.tar.gz";original=root/"facades_label2photo.pth";state=root/"generator.safetensors"
    get(archive,URL+"/datasets/facades.tar.gz",ARCHIVE);get(original,URL+"/models-pytorch/facades_label2photo.pth",WEIGHTS)
    cfg=configuration(3,3,2,64,8,8,0,norm="batch",unet=True,dropout=True)
    if not state.exists():model=convert(original,WEIGHTS,state,cfg).eval()
    else:
        model=build(cfg).eval()
        model.netG.load_state_dict(torch.load(original,weights_only=True,map_location="cpu"),strict=True)
    native=load_file(state);original_state=model.state_dict()
    if native.keys()!=original_state.keys() or any(not torch.equal(v,original_state[k]) for k,v in native.items()):
        raise ValueError("Converted trained checkpoint differs")
    rows=[]
    with torch.no_grad(),tarfile.open(archive,"r:gz") as tar,tempfile.TemporaryDirectory(dir=root) as temp:
        w=Path(temp)
        for index in (1,53,101):
            member=f"facades/test/{index}.jpg";f=tar.extractfile(member)
            if f is None:raise ValueError("Paired test example missing")
            raw=f.read();im=np.asarray(Image.open(io.BytesIO(raw)).convert("RGB"))
            if im.shape!=(256,512,3):raise ValueError("Unexpected paired example dimensions")
            labels=im[:,256:];photo=im[:,:256].transpose(2,0,1)[None].astype('d')
            x=(labels.transpose(2,0,1)[None].astype('f')/127.5-1).copy()
            y=model(torch.from_numpy(x)).numpy()
            replay=skip_control(model.netG.model,torch.from_numpy(x),False).numpy()
            np.testing.assert_array_equal(replay,y)
            pristine=skip_control(model.netG.model,torch.from_numpy(x),True).numpy()
            row=dict(member=member,memberSHA256=hashlib.sha256(raw).hexdigest(),
                     inputSHA256=hashlib.sha256(x.tobytes()).hexdigest(),shape=list(y.shape),
                     torchVsPhotoMAE=float(np.abs((y.astype('d')+1)*127.5-photo).mean()),
                     pristineSkipVsPyTorchMAE=float(np.abs(pristine.astype('d')-y).mean()*127.5),
                     pristineSkipVsPhotoMAE=float(np.abs((pristine.astype('d')+1)*127.5-photo).mean()),devices={})
            np.save(w/"input.npy",x)
            for device in ("cpu","gpu"):
                output=w/"output.npy"
                subprocess.run([client,"predict",state,w/"input.npy",output,device],check=True)
                pred=np.load(output,allow_pickle=False)
                if y.shape!=pred.shape or pred.dtype!=np.float32:raise ValueError("Wrong NCHW output")
                np.testing.assert_allclose(pred,y,atol=ATOL,rtol=RTOL)
                row["devices"][device]=dict(maxAbsNormalized=float(np.abs(pred-y).max()),
                    swiftVsPyTorchMAE=float(np.abs(pred.astype('d')-y).mean()*127.5),
                    swiftVsPhotoMAE=float(np.abs((pred.astype('d')+1)*127.5-photo).mean()))
            rows.append(row);print(member,row["devices"],flush=True)
    report=dict(upstream="7e08f49f0af9af547f5834abbdcb7c486e2a4f32",publisherRecipe="2a7afba2895d52556dd5dfe07e8555ef657ced6f",
                modelURL=URL+"/models-pytorch/facades_label2photo.pth",archiveURL=URL+"/datasets/facades.tar.gz",
                checkpointSHA256=WEIGHTS,datasetSHA256=ARCHIVE,convertedSHA256=digest(state),config=cfg,
                trainedParameters=sum(p.numel() for p in model.parameters()),strictWeightsExact=True,
                split="test",direction="B to A, RGB semantic facade labels to paired facade photos",preprocessing="right 256 columns, RGB / 127.5 - 1, NCHW",
                evaluationMode=True,maeUnits="RGB code levels on a 0–255 scale before quantization; equal weight per component and pixel",
                torch=torch.__version__,atol=ATOL,rtol=RTOL,clientSHA256=digest(client),cases=rows)
    with receipt.open("x") as f:json.dump(report,f,indent=2,allow_nan=False);f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("root","client","receipt"):p.add_argument(k,type=Path)
    a=p.parse_args();run(a.root,a.client.resolve(),a.receipt)
