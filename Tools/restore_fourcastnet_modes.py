"""Restore the pinned NVIDIA Fourier window in the pinned published Core ML FourCastNet graph."""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

from coremltools.proto.Model_pb2 import Model

from fourcastnet_provenance import ROOT, SHA

# This migration is specific to this preview graph. A different graph requires a fresh converter.
SHAPES={
    (1,46,91,8,96):(1,90,91,8,96),
    (1,46,23,8,96):(1,90,46,8,96),
    (8,1,46,23,96):(8,1,90,46,96),
    (8,1058,96):(8,4140,96),
}
SLICES={
    (0,23,0,0,0):(0,0,0,0,0),
    (1,69,91,8,96):(1,90,91,8,96),
    (1,46,23,8,96):(1,90,46,8,96),
}
PADDING={(0,0,0,0,23,21,0,68,0,0):(0,0,0,0,0,0,0,45,0,0)}


def migrate(spec):
    b=next(iter(spec.mlProgram.functions["main"].block_specializations.values()))
    constants={o.outputs[0].name:o for o in b.operations if o.type=="const"}
    uses=defaultdict(set)
    for op in b.operations:
        for key,inputs in op.inputs.items():
            for arg in inputs.arguments:uses[arg.name].add((op.type,key))
    counts=Counter()
    for op in b.operations:
        if op.type=="const":continue
        for out in op.outputs:
            dims=out.type.tensorType.dimensions
            shape=tuple(d.constant.size for d in dims)
            if shape in SHAPES:
                for d,v in zip(dims,SHAPES[shape],strict=True):d.constant.size=v
                counts["typedOutputs"]+=1
        if op.type=="slice_by_index":counts["slices"]+=1
        if op.type=="pad":counts["pads"]+=1
    for name,op in constants.items():
        val=op.attributes["val"]
        if not val.HasField("immediateValue"):continue
        ints=val.immediateValue.tensor.ints.values
        old=tuple(ints)
        if not old:continue
        changed=set()
        for kind,key in uses[name]:
            if kind=="slice_by_index" and key in ("begin","end") and old in SLICES:changed.add(SLICES[old])
            elif kind=="reshape" and key=="shape" and old in SHAPES:changed.add(SHAPES[old])
            elif kind=="pad" and key=="pad" and old in PADDING:changed.add(PADDING[old])
            else:changed.add(old)
        if changed and changed!={old}:
            if len(changed)!=1:raise ValueError(f"Conflicting uses of constant {name}")
            ints[:]=changed.pop()
            counts["integerConstants"]+=1
    if counts["slices"]!=48 or counts["pads"]!=24 or counts["typedOutputs"]!=46*12 or not counts["integerConstants"]:
        raise ValueError(f"Graph differs from pinned layout: {counts}")
    spec.description.metadata.shortDescription="FourCastNet v1 AFNO, FP16, original spectral bands on a 90 x 180 patch grid"
    md=spec.description.metadata.userDefined
    md["nvidia_checkpoint_sha256"]=SHA
    md["hard_thresholding_fraction"]="1.0"
    return dict(counts)


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("previewRoot",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    inv=json.loads((ROOT/"Docs/PHYSICSNEMO_APPLE_COVERAGE.json").read_text())
    e=next(x for x in inv["packages"] if x["name"]=="FourCastNet")
    src=a.previewRoot/e["previewPackage"]
    if any(sha(src/path)!=blob["sha256"] for path,blob in e["files"].items()):
        raise ValueError("This migration only accepts the verified original package")
    if a.output.exists() or a.output.suffix!=".mlpackage":raise ValueError("Choose a new .mlpackage destination")
    rel="Data/com.apple.CoreML/model.mlmodel"
    spec=Model.FromString((src/rel).read_bytes())
    counts=migrate(spec)
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tmp:
        staged=Path(tmp)/a.output.name
        for name in e["files"]:
            dest=staged/name;dest.parent.mkdir(parents=True,exist_ok=True)
            if name==rel:dest.write_bytes(spec.SerializeToString(deterministic=True))
            else:shutil.copyfile(src/name,dest)
        staged.rename(a.output)
    print(json.dumps(dict(changes=counts,files={n:sha(a.output/n) for n in e["files"]}),indent=2))


if __name__=="__main__":main()
