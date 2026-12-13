"""Deterministic metering controls; these synthetic signals do not produce benchmark receipts."""
import csv
import hashlib
import json
from pathlib import Path
import tempfile

from compare import add_wall_measurements
from power_windows import integrate


def main():
    times = [i/4 for i in range(17)]
    powers = [4*t+3 for t in times]
    # Analytic integral for a ramp at off-sample endpoints.
    assert abs(integrate(times,powers,.1,3.9,2,.3)["joules_per_prediction"]-20.9) < 1e-12
    for t,p in [(times[2:],powers[2:]),(times[:4]+times[7:],powers[:4]+powers[7:])]:
        try: integrate(t,p,.1,3.9,2,.3)
        except ValueError: pass
        else: raise AssertionError("Accepted missing coverage")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        def meter(host,watts):
            path = root/(host+".csv")
            with path.open("w") as stream:
                writer=csv.writer(stream)
                writer.writerow(["utc_epoch_s","watts"])
                writer.writerows((i/4,watts) for i in range(50))
            meta = root/(host+".json")
            meta.write_text(json.dumps(dict(domain="whole-system-ac-input",sample_type="point_power_W",
                host_id=host,meter_id="synthetic-control",csv=path.name,clock_alignment="same synthetic clock",
                csv_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),max_gap_seconds=.3)))
            return meta
        mac,nv = meter("A",10),meter("B",40)
        a=dict(trials=[dict(policy="all",predictions=100,start_epoch=i*4,end_epoch=i*4+4) for i in range(3)])
        c=dict(runs=[dict(milliseconds=[20]*200,start_epoch=i*4,end_epoch=i*4+4) for i in range(3)])
        report=dict(apple={"all":{}})
        add_wall_measurements(report,a,c,mac,nv)
        assert report["comparable_energy_ratio"]["cuda_over_apple"]["all"] == 2
        try: add_wall_measurements(report,a,c,mac,mac)
        except ValueError: pass
        else: raise AssertionError("Accepted same recording twice")
    print("Verified exact integration, rejection of missing samples and whole-system ratio orientation.")


if __name__=="__main__": main()
