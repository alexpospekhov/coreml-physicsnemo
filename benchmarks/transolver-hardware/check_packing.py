"""Compare the production SDK packer to its pinned predecessor in one optimized process."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SDK = ROOT/"SwiftPackage/Sources/AppleSiliconPhysics"
BASE = "47db9d1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("release",type=Path)
    parser.add_argument("receipt",type=Path)
    args = parser.parse_args()
    results = []
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        path = SDK/"PhysicsSession.swift"
        text = subprocess.check_output(["git","-C",ROOT,"show",f"{BASE}:{path.relative_to(ROOT)}"],text=True)
        method = text[text.index("  static func features("):].replace("static func features(","static func previousFeatures(",1)
        (tmp/"Previous.swift").write_text("import CoreML\nimport Foundation\nextension PhysicsSession {\n"+method)
        (tmp/"main.swift").write_text((HERE/"check_packing.swift").read_text())
        parts = [SDK/n for n in ("PhysicsRelease.swift","CompiledPackage.swift","DrivAerFields.swift","PhysicsSession.swift","FieldExport.swift")]
        worker = tmp/"worker"
        subprocess.run(["xcrun","swiftc","-O",*parts,tmp/"Previous.swift",tmp/"main.swift","-o",worker],check=True)
        for domain in ["surface","volume"]:
            folder = args.release/domain
            subprocess.run(["xcrun","coremlcompiler","compile",folder/"transolver-1024.mlpackage",tmp],check=True,stdout=subprocess.DEVNULL)
            for case in ["run_197","run_1"]:
                subprocess.run([worker,tmp/"transolver-1024.mlmodelc",folder/"cases"/(case+".json"),tmp/"out.json"],check=True)
                results.append(json.loads((tmp/"out.json").read_text()))
            import shutil
            shutil.rmtree(tmp/"transolver-1024.mlmodelc")
    args.receipt.write_text(json.dumps(dict(baseline=BASE,policy="cpuAndGPU",rows=results),indent=2)+"\n")


if __name__=="__main__":main()
