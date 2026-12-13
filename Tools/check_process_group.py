"""Compare three Swift MPI ranks on one host with single-process PyTorch autograd."""
import argparse
import json
import hashlib
import platform
from pathlib import Path
import shlex
import subprocess
import tempfile

import torch

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--tcp-loopback", action="store_true",
                        help="Force Open MPI data messages through the TCP loopback interface")
    args = parser.parse_args()
    transport = (["--mca", "pml", "ob1", "--mca", "btl", "self,tcp", "--mca", "btl_tcp_if_include", "lo0"]
                 if args.tcp_loopback else [])
    ranks = 3
    with tempfile.TemporaryDirectory() as folder:
        temp = Path(folder)
        src = ROOT / "Distributed/Sources"
        script = temp / "runner.swift"
        script.write_text((src/"PhysicsNeMoDistributed/ProcessGroup.swift").read_text() +
                          (ROOT/"Tools/check_process_group.swift").read_text())
        flags = []
        for kind in ("compile", "link"):
            flags.extend(shlex.split(subprocess.check_output(["mpicc", "--showme:"+kind], text=True)))
        checkpoint = temp / "state.json"
        def run(mode, step):
            result = subprocess.run(["mpiexec", *transport, "--host", "localhost:3", "-n", str(ranks), "swift",
                            "-I", str(src/"COpenMPI"), *flags, str(script), str(checkpoint), mode, str(step)],
                           check=False, timeout=60, capture_output=True, text=True)
            if mode == "lose-rank":
                if result.returncode != 73:
                    raise ValueError(f"Unexpected injected failure: {result.returncode} {result.stderr}")
                return result.returncode
            result.check_returncode()
            return json.loads(checkpoint.read_text())
        full = run("fresh", 3)
        at_one = run("fresh", 1)
        committed = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        failure_exit = run("lose-rank", 3)
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != committed:
            raise ValueError("Interrupted update replaced the committed checkpoint")
        resumed = run("resume", 3)
        if resumed != full:
            raise ValueError("Restarted distributed state differs from continuous execution")
    ids = torch.arange(11)
    x = ((ids*7 % 13 - 6)/8).requires_grad_()
    target = (ids*3 % 7 - 3)/16
    weight = torch.tensor(0.25, requires_grad=True)
    optimizer = torch.optim.SGD([weight], lr=0.1, momentum=0.8)
    checks = {}
    for step in range(1, 4):
        x.grad = None
        optimizer.zero_grad()
        prediction = x + weight * (x.roll(1) - 2*x + x.roll(-1))
        (prediction-target).square().mean().backward()
        optimizer.step()
        if step == 2:
            continue
        state = at_one if step == 1 else full
        errors = {}
        for key, ref in [("coefficient", weight), ("momentum", optimizer.state[weight]["momentum_buffer"]),
                         ("prediction", prediction), ("inputGradient", x.grad)]:
            actual = torch.tensor(state[key])
            torch.testing.assert_close(actual, ref.detach(), rtol=0, atol=3e-7)
            errors[key] = (actual-ref.detach()).abs().max().item()
        checks[str(step)] = errors
    args.receipt.write_text(json.dumps(dict(ranks=ranks, hosts=1, transport="tcp-lo0" if transport else "MPI default", architecture=platform.machine(),
        mpi=subprocess.check_output(["mpiexec", "--version"], text=True).splitlines()[0], torch=str(torch.__version__),
        partitions=[4,4,3], operator="periodic one-dimensional discrete Laplacian with learned coefficient",
        atol=3e-7, reference_max_absolute_errors=checks, restart_exact=True,
        injected_rank_loss=dict(rank=1, in_progress_update=2, launcher_exit=failure_exit,
                                committed_update=1, checkpoint_bytes_unchanged=True,
                                fresh_job_final_state_exact=True),
        rank_zero_only_storage=True, missing_file_error_collective=True,
        collective_shape_failure_recovered=True, empty_partitions_checked=True), indent=2)+"\n")


if __name__ == "__main__":
    main()
