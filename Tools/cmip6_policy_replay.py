"""Compare Core AI specialization preferences with the same frozen full-resolution CPU references."""
import argparse
import json
import os
from pathlib import Path
import subprocess

from cmip6_repeatability import metrics,sha


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("root","references","client","output"):p.add_argument(name,type=Path)
    a=p.parse_args()
    refs=json.loads((a.references/"results.json").read_text())
    a.output.mkdir()
    cases=[]
    for ref in refs["cases"]:
        kind=ref["kind"]
        cpu=a.references/kind/"cpu.f32"
        if sha(cpu)!=ref["output_sha256"]["cpu"]: raise ValueError("CPU reference changed")
        src=a.root/f"cmip6-{kind}-check"
        graph=a.root/f"cmip6-{kind}-v3"/f"CorrDiff-CMIP6-{kind.title()}.aimodel"
        if sha(src/"weather.f32")!=ref["inputs"]:raise ValueError("Changed weather input")
        for policy in ["gpu","ane"]:
            outputs=[]
            for index in range(2):
                output=a.output/f"{kind}-{policy}-{index}.f32"
                command=[a.client.resolve(),graph,src/"weather.f32",output]
                if kind=="diffusion":command.append(src/"state.f32")
                subprocess.run(command,env={**os.environ,"CMIP6_COMPUTE_PREFERENCE":policy},check=True)
                outputs.append(output)
            cases.append(dict(kind=kind,preference=policy,reference_sha256=sha(cpu),output_sha256=[sha(f) for f in outputs],
                              vs_frozen_cpu=[metrics(f,cpu) for f in outputs],repeat_delta=metrics(*outputs)))
            print(kind,policy,cases[-1]["repeat_delta"],flush=True)
        (a.output/"policies.json").write_text(json.dumps(dict(client_sha256=sha(a.client),cases=cases),indent=2)+"\n")


if __name__=="__main__":main()
