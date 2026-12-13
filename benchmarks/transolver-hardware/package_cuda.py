"""Package the public, pinned benchmark inputs for an offline CUDA runner."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifacts",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    d = args.artifacts
    case = d/"cfd-validation-197/snapshot-surface-volume/surface/cases/run_197.json"
    receipt = json.loads((HERE/"m3-max.json").read_text())
    checkpoint = d/"upstream/transolver_drivaerml_surface_checkpoint/Transolver.0.501.mdlus"
    assets = {"benchmarks/transolver-hardware/cuda.py":HERE/"cuda.py","Tools/transolver_checkpoint.py":ROOT/"Tools/transolver_checkpoint.py",
              "benchmarks/transolver-hardware/compare.py":HERE/"compare.py","input-parity.json":HERE/"input-parity.json",
              "benchmarks/transolver-hardware/power_windows.py":HERE/"power_windows.py",
              "run_197.json":case,"surface.mdlus":checkpoint,"licenses/CC-BY-SA-4.0.txt":d/"dataset-sources/CC-BY-SA-4.0.txt",
              "licenses/NVIDIA-Open-Model-Agreement.pdf":d/"dataset-sources/NVIDIA-Open-Model-Agreement-2026-04-02.pdf",
              "licenses/NVIDIA-model-card.md":d/"upstream/README.md","licenses/Apache-2.0.txt":ROOT/"LICENSE",
              "apple-reference.json":HERE/"m3-max-integrated.json","README.md":HERE/"cuda-runner.md"}
    def sha(p):
        with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
    checks = {name:sha(path) for name,path in assets.items()}
    if checks["run_197.json"] != receipt["case_sha256"] or checks["surface.mdlus"] != "eb98f399a050a8f8a24919335c61642e4a835bd4044f7e21abec231aa31fd82c":
        raise ValueError("Source inputs do not match the pinned control")
    with zipfile.ZipFile(args.output,"x",zipfile.ZIP_DEFLATED) as archive:
        for name,path in assets.items():archive.write(path,name)
        archive.writestr("SHA256SUMS","".join(f"{digest}  {name}\n" for name,digest in checks.items()))
    with zipfile.ZipFile(args.output) as archive:
        if archive.testzip():raise ValueError("Archive failed CRC check")
    print(sha(args.output))


if __name__=="__main__": main()
