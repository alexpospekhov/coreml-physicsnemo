"""Qualification predicates only; no case in this test is release evidence."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "Tools"))
from qualify import qualify


class QualificationTests(unittest.TestCase):
    def test_split_missing_fields_and_budget(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps(dict(models=[dict(domain="surface",variant="fp16")], cases=[
                dict(id="a",sourceID="one",evidence="cfdCalibration",surface={}),
                dict(id="b",sourceID="two",evidence="cfdHeldOut",surface={})])))
            sha = hashlib.sha256(manifest.read_bytes()).hexdigest()
            names = ["pressure_Pa","wall_shear_x_Pa","wall_shear_y_Pa","wall_shear_z_Pa"]
            b = dict(manifestSHA256=sha,domain="surface",variant="fp16",calibrationCases=["a"],
                     heldOutCases=["b"],limits={n:dict(portMAE=1,portP95=1,addedCFDMAE=1) for n in names})
            bp = root / "budget.json"
            bp.write_text(json.dumps(b))
            values = [dict(field=n,mae=.25,p95Absolute=.5,signedBias=.1) for n in names]
            r = dict(manifestSHA256=sha,domain="surface",variant="fp16",evidence="cfdHeldOut",
                     caseID="b",sourceID="two",physicalParityErrors=values,cfdErrors=values,upstreamCFDErrors=values)
            rp = root / "result.json"
            rp.write_text(json.dumps(r))
            self.assertTrue(qualify(manifest,bp,[rp])["passed"])
            with self.assertRaises(ValueError):
                qualify(manifest,bp,[])
            b["limits"][names[0]]["portP95"] = .1
            bp.write_text(json.dumps(b))
            self.assertFalse(qualify(manifest,bp,[rp])["passed"])
            r["physicalParityErrors"] = None
            rp.write_text(json.dumps(r))
            with self.assertRaises(ValueError):
                qualify(manifest,bp,[rp])
            b["calibrationCases"] = ["b"]
            bp.write_text(json.dumps(b))
            with self.assertRaises(ValueError):
                qualify(manifest,bp,[rp])


if __name__ == "__main__":
    unittest.main()
