"""Compare the effective residual gate at sampled tokens with all six trained modulation vectors."""
import argparse
import json
from pathlib import Path
import zipfile
import numpy as np
import torch
from check_fno_client import digest as sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for n in ("checkpoint","probes","output"):p.add_argument(n,type=Path)
    a=p.parse_args()
    receipt=json.loads((a.probes/"receipt.json").read_text())
    if sha(a.checkpoint)!=receipt["checkpoint_sha256"]:raise ValueError("Wrong checkpoint")
    with zipfile.ZipFile(a.checkpoint) as z,z.open("model.pt") as f:state=torch.load(f,map_location="cpu",weights_only=True)
    expected=np.load(a.probes/"pytorch.npy");native=np.fromfile(a.probes/"output.f32","<f4")
    def unpack(values):
        start=0;result={}
        for r in receipt["stages"]:
            result[r["stage"]]=values[start:start+r["count"]];start+=r["count"]
        if start!=values.size:raise ValueError("Probe length mismatch")
        return result
    def compare(values):
        v=unpack(values)
        key="model.model.blocks.0.adaptive_modulation.1."
        c=torch.from_numpy(v["conditioning_embedding"])
        heads=torch.nn.functional.linear(torch.nn.functional.silu(c),state[key+"weight"],state[key+"bias"]).reshape(6,768).numpy()
        att=v["attention_output"].reshape(-1,768)
        residual=(v["attention_residual"]-v["tokens_with_position"]).reshape(att.shape)
        keep=np.abs(att)>0.01
        inferred=residual[keep]/att[keep]
        return dict(elements=int(keep.sum()),mae_to_each_vector=[float(np.abs(inferred-np.broadcast_to(head,att.shape)[keep]).mean()) for head in heads])
    report=dict(checkpoint_sha256=receipt["checkpoint_sha256"],sigma=receipt["sigma"],
        vectors=["attention_shift","attention_scale","attention_gate","mlp_shift","mlp_scale","mlp_gate"],
        pytorch=compare(expected),swift_coreai=compare(native))
    a.output.write_text(json.dumps(report,indent=2)+"\n")
if __name__=="__main__":main()
