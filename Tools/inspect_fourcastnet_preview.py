"""Compare intermediate preview activations with NVIDIA's first AFNO block on one ERA5 state."""
import argparse
import json
from pathlib import Path
import numpy as np
import coremltools as ct
from coremltools.proto import FeatureTypes_pb2
import torch
from physicsnemo.models.afno import AFNO
from check_fourcastnet_weather import read_inputs,sha
from fourcastnet_provenance import ROOT,trained_state

# Immutable node names from public preview revision 5d8b3a...
NODES={"embedding":"input_1_cast_fp16","layerNorm":"x_3_cast_fp16",
       "rfftReal":"x_real_3_cast_fp16","rfftImag":"x_imag_3_cast_fp16",
       "filterResult":"x_5_cast_fp16","afterBlock0":"input_25_cast_fp16"}


def compare(a,b):
    assert a.shape==b.shape
    error=0.;norm=0.;observed=0.;maximum=0.
    for left,right in zip(np.array_split(a.reshape(-1),64),np.array_split(b.reshape(-1),64)):
        x=left.astype(np.float64);y=right.astype(np.float64)
        error+=np.sum((x-y)**2);norm+=np.sum(y*y);observed+=np.sum(x*x)
        maximum=max(maximum,float(np.max(abs(x-y))))
    return dict(shape=a.shape,relativeL2=float(np.sqrt(error/norm)),rmsRatio=float(np.sqrt(observed/norm)),maxAbs=maximum)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ("source","preview","receipt"):p.add_argument(key,type=Path)
    a=p.parse_args()
    states,mean,std,_=read_inputs(a.source)
    x=((states[0]-mean)/std)[None].astype(np.float16)
    cfg,state=trained_state(a.source/"fcn.mdlus")
    torch.set_num_threads(4)
    net=AFNO(**cfg).eval();net.load_state_dict(state);del state
    inv=json.loads((ROOT/"Docs/PHYSICSNEMO_APPLE_COVERAGE.json").read_text())
    entry=next(i for i in inv["packages"] if i["name"]=="FourCastNet")
    package=a.preview/entry["previewPackage"]
    assert all(sha(package/k)==v["sha256"] for k,v in entry["files"].items())
    spec=ct.utils.load_spec(str(package))
    b=next(iter(spec.mlProgram.functions["main"].block_specializations.values()))
    dims={t.name:[d.constant.size for d in t.type.tensorType.dimensions] for o in b.operations for t in o.outputs}
    last=next(i for i,o in enumerate(b.operations) if o.outputs[0].name==NODES["afterBlock0"])
    del b.operations[last+1:];del b.outputs[:];del spec.description.output[:]
    for key in NODES.values():
        b.outputs.append(key);out=spec.description.output.add();out.name=key
        out.type.multiArrayType.shape.extend(dims[key])
        out.type.multiArrayType.dataType=FeatureTypes_pb2.ArrayFeatureType.FLOAT16
    partial=ct.models.MLModel(spec,weights_dir=str(package/"Data/com.apple.CoreML/weights"))
    got=partial.predict({"global_atmospheric_state":x})
    with torch.inference_mode():
        # The reference sees exactly the FP16-rounded input presented to the preview.
        emb=(net.patch_embed(torch.from_numpy(x.astype(np.float32)))+net.pos_embed).reshape(1,net.h,net.w,-1)
        first=net.blocks[0];norm=first.norm1(emb)
        spec2=torch.fft.rfft2(norm,dim=(1,2),norm="ortho").reshape(1,net.h,net.w//2+1,cfg["num_blocks"],-1)
        ref=dict(embedding=emb,layerNorm=norm,rfftReal=spec2.real,rfftImag=spec2.imag,
                 filterResult=first.filter(norm),afterBlock0=first(emb))
        comparisons={k:compare(got[name],ref[k].contiguous().numpy()) for k,name in NODES.items()}
        # Isolate the observed mode-window difference with the same upstream FP32 math.
        first.filter.hard_thresholding_fraction=.5
        half=compare(got[NODES["filterResult"]],first.filter(norm).numpy())
    data=dict(firstBlock= comparisons, publishedFirstFilterRetainedSlice=dims["input_9_cast_fp16"],
              upstreamGrid=[net.h,net.w],upstreamFraction=cfg["hard_thresholding_fraction"],
              upstreamFirstFilterBands=[net.h,net.h//2+1],previewVsHalfWindowFP32=half,
              originalPackageMutated=False)
    with a.receipt.open("x") as f:json.dump(data,f,indent=2,allow_nan=False);f.write("\n")
    print({k:round(v["relativeL2"],6) for k,v in comparisons.items()},half,flush=True)


if __name__=="__main__":main()
