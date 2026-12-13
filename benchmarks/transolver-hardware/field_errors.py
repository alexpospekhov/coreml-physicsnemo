"""Measure inference-policy output differences in Pa on the same CFD cells, outside timing windows."""
import argparse
import array
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ["worker","compiled","case","stats","receipt"]:
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    case = json.loads(args.case.read_text())
    stats = json.loads(args.stats.read_text())
    scale = case["airDensity"] * case["inletSpeed"]**2
    def coefficients(key):
        return [scale*x for field in ("pressure","shear_stress") for x in stats[key][field]]
    offset, factor = coefficients("mean"),coefficients("std_dev")
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        for policy in ["ane","gpu","all"]:
            path = Path(tmp)/f"{policy}.f32"
            subprocess.run([args.worker,args.compiled,args.case,policy,"0",Path(tmp)/"unused.json"],
                           env={**os.environ,"TRANSOLVER_OUTPUT_F32":str(path)},check=True)
            a = array.array("f",path.read_bytes())
            if len(a)!=4*len(case["pointIDs"]): raise ValueError("Unexpected field output shape")
            fields = {}
            for col,name in enumerate(["pressure","shear_x","shear_y","shear_z"]):
                ref = case["referenceStandardized"][col::4]
                obs = case["referencePhysical"][col::4]
                fields[name] = dict(mae_to_pytorch_Pa=statistics.fmean(abs(u-v)*factor[col] for u,v in zip(a[col::4],ref,strict=True)),
                                    mae_to_cfd_Pa=statistics.fmean(abs(u*factor[col]+offset[col]-v) for u,v in zip(a[col::4],obs,strict=True)))
            result[policy]=dict(fields=fields,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    args.receipt.write_text(json.dumps(dict(case=case["caseID"],sites=len(case["pointIDs"]),policies=result),indent=2)+"\n")


if __name__=="__main__": main()
