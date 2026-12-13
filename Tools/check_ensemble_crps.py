"""Compare Swift local ensemble scores with both upstream kernel CRPS estimators."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import torch
from physicsnemo.metrics.general.crps import kcrps

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    driver = """
let obs = (0..<12).map { Float($0 % 5 - 2) / 4 }
var output = [[Float]]()
for n in [2, 5, 17] {
    let x = (0..<n*12).map { Float(($0 * 7) % 13 - 6) / 8 }
    for biased in [false, true] {
        output.append(try EnsembleScores.crps(members: x, count: n, observations: obs, biased: biased))
    }
}
print(String(decoding: try JSONEncoder().encode(output), as: UTF8.self))
"""
    with tempfile.TemporaryDirectory() as folder:
        p = Path(folder)/"compare.swift"
        p.write_text((ROOT/"SwiftPackage/Sources/AppleSiliconPhysics/EnsembleScores.swift").read_text()+driver)
        actual = iter(json.loads(subprocess.check_output(["swift",str(p)])))
    obs = ((torch.arange(12)%5-2)/4).reshape(3,4)
    rows = []
    for n in [2,5,17]:
        x = ((torch.arange(n*12)*7%13-6)/8).reshape(n,3,4)
        for biased in [False, True]:
            result = torch.tensor(next(actual)).reshape(3,4)
            ref = kcrps(x,obs,biased=biased)
            torch.testing.assert_close(result,ref,atol=1e-6,rtol=0)
            rows.append(dict(members=n,biased=biased,max_abs=(result-ref).abs().max().item()))
    args.receipt.write_text(json.dumps(dict(shape=[3,4],torch=str(torch.__version__),atol=1e-6,checks=rows),indent=2)+"\n")


if __name__ == "__main__":
    main()
