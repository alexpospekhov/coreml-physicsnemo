"""Run the same fixed Transolver graph and FP16 inputs on a dedicated CUDA GPU."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import uuid as uuidlib

import numpy as np
import torch


sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"Tools"))
from transolver_checkpoint import fixed_graph, load_reference, PINNED


def prepare_inputs(path):
    case_bytes = path.read_bytes()
    case_sha = hashlib.sha256(case_bytes).hexdigest()
    if case_sha != "592e75283ec3e784238c4d28f22677e678278e55f7cf80f899b34cb26b81a2a5":
        raise ValueError("Case digest differs from the measured M3 Max control")
    c = json.loads(case_bytes)
    if c["caseID"] != "run_197" or c["domain"] != "surface" or c["blockSizes"] != [1024]:
        raise ValueError("Expected the 1024-site run_197 surface control")
    points = np.asarray(c["pointsMetres"],np.float32).reshape(1024,3)
    embedding = (points-np.array(c["stlCentreMetres"],np.float32))/np.array([12,4.5,3.25],np.float32)
    fx = np.concatenate([np.asarray(c["normals"],np.float32).reshape(1024,3), np.tile(np.array([c["airDensity"],c["inletSpeed"]],np.float32),(1024,1))],axis=1)
    return c, case_sha, [v.astype("<f2")[None] for v in [fx,embedding]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("checkpoint","case","output"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    import pynvml as nvml
    c, case_sha, arrays = prepare_inputs(args.case)
    inputs = [torch.from_numpy(v).cuda() for v in arrays]
    net = fixed_graph(load_reference(args.checkpoint,"surface"),1024).eval().half().cuda()
    nvml.nvmlInit()
    try:
        props = torch.cuda.get_device_properties(0)
        uuid = str(uuidlib.UUID(bytes=props.uuid)) if isinstance(props.uuid, bytes) else str(props.uuid)
        handle = nvml.nvmlDeviceGetHandleByUUID(uuid if uuid.startswith("GPU-") else "GPU-"+uuid)
        def joules():
            try: return nvml.nvmlDeviceGetTotalEnergyConsumption(handle)/1000
            except nvml.NVMLError_NotSupported: return None
        runs = []
        with torch.inference_mode():
            for _ in range(4): out = net(*inputs)
            torch.cuda.synchronize()
            diff = np.abs(out.float().cpu().numpy().ravel()-np.array(c["referenceStandardized"]))
            pressure_delta = (out.float().cpu().numpy().reshape(1024,4)[:,0] -
                              np.asarray(c["referenceStandardized"],np.float64).reshape(1024,4)[:,0])
            # Pressure standard deviation from the measured Surface release normalization.
            pressure_mae_pa = float(np.abs(pressure_delta).mean()*0.17764701*c["airDensity"]*c["inletSpeed"]**2)
            if not np.isfinite(diff).all(): raise ValueError("Nonfinite output")
            for _ in range(3):
                times = []
                initial = joules()
                start_epoch = time.time()
                start = time.perf_counter()
                while time.perf_counter()-start < 4:
                    tick = time.perf_counter()
                    out = net(*inputs)
                    torch.cuda.synchronize()
                    times.append((time.perf_counter()-tick)*1000)
                end_epoch = time.time()
                final = joules()
                runs.append(dict(milliseconds=times,start_epoch=start_epoch,end_epoch=end_epoch,board_start_J=initial,board_end_J=final,board_J_per_prediction=None if initial is None else (final-initial)/len(times)))
        result=dict(gpu=props.name,uuid=uuid,driver=nvml.nvmlSystemGetDriverVersion(),torch=str(torch.__version__),
                    cuda=torch.version.cuda,checkpoint_sha256=PINNED["surface"][0],
                    case_sha256=case_sha, input_fp16_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in arrays],
                    batch=1,points=1024,precision="fp16",runs=runs,
                    pressure_mae_vs_pytorch_Pa=pressure_mae_pa,max_abs_vs_reference=float(diff.max()),energy_scope="GPU device cumulative NVML counter")
        args.output.write_text(json.dumps(result,indent=2)+"\n")
    finally:
        nvml.nvmlShutdown()


if __name__=="__main__": main()
