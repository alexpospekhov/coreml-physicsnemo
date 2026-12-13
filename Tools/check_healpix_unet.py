"""Check full 12-face ConvNeXt U-Net inference, feedback and parameter/input VJPs."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from safetensors.numpy import load_file
from check_fno_client import digest


def check(client,root,receipt):
    meta=json.loads((root/"manifest.json").read_text());rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        w=Path(tmp)
        for case in meta["cases"]:
            f=root/case["name"];params=case["config"];encoder=case["encoder"]
            cfg=dict(inputChannels=params["input_channels"],outputChannels=params["output_channels"],constants=params["n_constants"],
                     forcing=params["decoder_input_channels"],inputTimes=params["input_time_dim"],outputTimes=params["output_time_dim"],
                     widths=encoder["n_channels"],dilations=encoder["dilations"],expansion=encoder["conv_block"]["upscale_factor"],
                     coupledChannels=sum(len(k["params"]["variables"])*len(k["params"]["input_times"]) for k in params.get("couplings",[])))
            for file,key in (("input","inputSHA256"),("reference","referenceSHA256"),("state","stateSHA256")):
                if digest(f/(file+".safetensors"))!=case[key]:raise ValueError("Changed "+file)
            if "hiddenSHA256" in case:
                cfg["recurrence"]=dict(kernel=case["decoder"]["recurrent_block"]["kernel_size"],presteps=params["presteps"],
                                       deltaHours=int(params["delta_time"].removesuffix("h")),resetHours=int(params["reset_cycle"].removesuffix("h")))
            config=w/"cfg.json";config.write_text(json.dumps(cfg))
            ref=load_file(f/"reference.safetensors");ref["last"]=ref["output"][:,:,-min(cfg["inputTimes"],cfg["outputTimes"]):]
            if "hiddenSHA256" in case:
                path=f/"hidden.safetensors"
                if digest(path)!=case["hiddenSHA256"]:raise ValueError("Changed hidden-state trace")
                ref.update({"hidden."+k:v for k,v in load_file(path).items()})
            for dev in ("cpu","gpu"):
                out=w/"output.safetensors";subprocess.run([client,"healpix-unet",config,f,out,dev],check=True)
                got=load_file(out)
                if ref.keys()!=got.keys():raise ValueError("Output keys differ")
                errs={}
                for key,v in ref.items():
                    if got[key].dtype!=v.dtype or got[key].shape!=v.shape:raise ValueError("Shape/dtype differs: "+key)
                    np.testing.assert_allclose(got[key],v,atol=meta["atol"],rtol=meta["rtol"],err_msg=key)
                    errs[key]=float(np.abs(got[key]-v).max())
                rows.append(dict(case=case["name"],device=dev,maxAbs=errs))
    with receipt.open("x") as f:json.dump(dict(clientSHA256=digest(client),manifestSHA256=digest(root/"manifest.json"),results=rows),f,indent=2);f.write("\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("client","root","receipt"):p.add_argument(n,type=Path)
    a=p.parse_args();check(a.client.resolve(),a.root,a.receipt)
