"""Check distributed real FFT with three Swift MPI ranks against the PyTorch definitions."""
import argparse
import json
import hashlib
import inspect
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import shlex
import subprocess
import tempfile

import torch
from physicsnemo.distributed import fft as upstream

ROOT = Path(__file__).resolve().parents[1]


def compare_gradients(actual, key, x, expected, norm):
    h, w = x.shape
    j = torch.arange(expected.numel()).reshape(expected.shape)
    cotangent = torch.complex(((j*5)%17-8)/8, ((j*3)%11-5)/8)
    variable = x.detach().requires_grad_()
    coeff = expected.detach().requires_grad_()
    dx, = torch.autograd.grad(torch.fft.rfft2(variable, norm=norm), variable, cotangent)
    dg, = torch.autograd.grad(torch.fft.irfft2(coeff, s=(h,w), norm=norm), coeff, x)
    refs = {"euclidean": (dx, dg)}
    # Full-field reference for NVIDIA's custom backward. Its single-rank transpose is identity.
    ctx = SimpleNamespace(dim=(0,1), norm=norm, s=(h,w), last_dim_size=w, orig_dim_size=w//2+1)
    with patch.object(upstream, "DistributedManager", return_value=SimpleNamespace(group=lambda _: None)), \
         patch.object(upstream, "distributed_transpose", side_effect=lambda value, *a, **kw: ([value], None)):
        refs["nvidia"] = (upstream.DistributedRFFT2.backward(ctx,cotangent)[0],
                          upstream.DistributedIRFFT2.backward(ctx,x)[0])
    errors = {}
    for label, (ref_dx, ref_dg) in refs.items():
        native_dx = torch.tensor(actual[key+label+"_dx"]).reshape(w,h).T
        native_dg = torch.view_as_complex(torch.tensor(actual[key+label+"_dg"]).reshape(h,w//2+1,2))
        for suffix, native, reference in [("dx",native_dx,ref_dx),("dg",native_dg,ref_dg)]:
            torch.testing.assert_close(native,reference,atol=3e-6,rtol=1e-6)
            errors[label+"_"+suffix] = (native-reference).abs().max().item()
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    sources = ROOT / "Distributed/Sources"
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder)/"fft.swift"
        files = [sources/"PhysicsNeMoDistributed"/(name+".swift") for name in ("ProcessGroup","DistributedFFT")]
        script.write_text("".join(p.read_text() for p in files+[ROOT/"Tools/check_distributed_fft.swift"]))
        flags = []
        for kind in ("compile", "link"):
            flags.extend(shlex.split(subprocess.check_output(["mpicc", "--showme:"+kind], text=True)))
        output = Path(folder)/"out.json"
        subprocess.run(["mpiexec","--host","localhost:3","-n","3","swift","-I",str(sources/"COpenMPI"),
                        *flags,str(script),str(output)],check=True,timeout=90)
        actual = json.loads(output.read_text())
    rows = []
    for h,w in [(8,10),(7,9),(2,5),(5,2)]:
        x = ((torch.arange(h*w).reshape(h,w)*7)%19-9)/8
        for norm in ("ortho","backward","forward"):
            key = f"{h}_{w}_{norm}"
            expected = torch.fft.rfft2(x,norm=norm)
            candidate = torch.view_as_complex(torch.tensor(actual[key+"_spectrum"]).reshape(*expected.shape,2))
            # Give each inverse the same spectrum precision as its own preceding forward.
            reference = torch.fft.irfft2(candidate + complex(0.125,-0.25),s=(h,w),norm=norm)
            inverse = torch.tensor(actual[key+"_inverse"]).reshape(w,h).T
            torch.testing.assert_close(candidate,expected,atol=3e-6,rtol=1e-6)
            torch.testing.assert_close(inverse,reference,atol=3e-6,rtol=1e-6)
            rows.append(dict(height=h,width=w,normalization=norm,
                             spectrum_max_abs=(candidate-expected).abs().max().item(),
                             inverse_max_abs=(inverse-reference).abs().max().item(),
                             gradients=compare_gradients(actual,key,x,expected,norm)))
    args.receipt.write_text(json.dumps(dict(ranks=3,hosts=1,torch=str(torch.__version__),
            mpi=subprocess.check_output(["mpiexec","--version"],text=True).splitlines()[0],
            source_fft_sha256=hashlib.sha256(Path(inspect.getfile(upstream)).read_bytes()).hexdigest(),
            atol=3e-6,rtol=1e-6,checks=rows),indent=2)+"\n")


if __name__ == "__main__":
    main()
