"""Exercise each native MLX backend case in its own process and retain failures."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "Fixtures/Primitives/reference.json"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable",type=Path)
    p.add_argument("output",type=Path)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new result file")
    executable = args.executable.resolve()
    cases = json.loads(FIXTURE.read_text())["cases"]
    results=[]
    for device in ("cpu","gpu"):
        for operation in sorted(cases):
            child = subprocess.run([executable,FIXTURE,device,operation],capture_output=True,text=True)
            if child.returncode:
                results.append(dict(device=device,operation=operation,passed=False,
                                    exitCode=child.returncode,diagnostic=child.stderr[-2000:]))
                continue
            row=json.loads(child.stdout)
            assert row["device"]==device and row["operation"]==operation
            results.append(dict(passed=True,**row))
    report=dict(chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
                os=platform.mac_ver()[0],architecture=platform.machine(),
                xcode=subprocess.check_output(["xcodebuild","-version"],text=True).strip(),
                fixtureSHA256=hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
                executableSHA256=hashlib.sha256(executable.read_bytes()).hexdigest(),
                results=results)
    args.output.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    passed=sum(row["passed"] for row in results)
    print(f"{passed}/{len(results)} passed. Receipt: {args.output}")
    return int(passed!=len(results))


if __name__=="__main__":
    sys.exit(main())
