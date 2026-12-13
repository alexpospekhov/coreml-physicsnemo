"""Integrate timestamped point power samples over exact prediction windows."""
from bisect import bisect_left, bisect_right
import csv
import hashlib
import json
import math


def read_points(path):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    times = [float(row["utc_epoch_s"]) for row in rows]
    watts = [float(row["watts"]) for row in rows]
    if (len(times) < 2 or not all(math.isfinite(t) for t in times)
            or any(a >= b for a,b in zip(times,times[1:]))
            or not all(math.isfinite(w) and w >= 0 for w in watts)):
        raise ValueError("Invalid timestamps or power samples")
    return times,watts


def integrate(times, watts, start, end, count, max_gap):
    if not (times[0] <= start < end <= times[-1] and count > 0 and 0 < max_gap <= (end-start)/4):
        raise ValueError("Window needs a positive count, coverage at both ends, and adequate sampling")
    first = bisect_right(times,start)-1
    last = bisect_left(times,end)
    total = 0.0
    for i in range(first,last):
        t0,t1 = times[i:i+2]
        gap = t1-t0
        if gap > max_gap:
            raise ValueError(f"Missing meter coverage inside inference window ({gap:.3f} s gap)")
        lo,hi = max(start,t0),min(end,t1)
        slope = (watts[i+1]-watts[i])/gap
        left = watts[i]+slope*(lo-t0)
        right = watts[i]+slope*(hi-t0)
        total += (left+right)*0.5*(hi-lo)
    return dict(joules=total, joules_per_prediction=total/count, mean_watts=total/(end-start),
                seconds=end-start, predictions=count)


def wall_trials(metadata, windows):
    doc = json.loads(metadata.read_text())
    if doc["domain"] != "whole-system-ac-input" or doc["sample_type"] != "point_power_W":
        raise ValueError("Expected whole-system AC input and point power samples")
    if not doc["meter_id"] or not doc["host_id"] or not doc["clock_alignment"]:
        raise ValueError("Meter, host and clock alignment must be identified")
    path = metadata.parent / doc["csv"]
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != doc["csv_sha256"]:
        raise ValueError("Meter data checksum mismatch")
    if any(b[0] < a[1] for a,b in zip(windows,windows[1:])):
        raise ValueError("Sequential single-worker trials overlap or are out of order")
    times,watts = read_points(path)
    values = [integrate(times,watts,a,b,n,float(doc["max_gap_seconds"])) for a,b,n in windows]
    if any(r["joules"] <= 0 for r in values):
        raise ValueError("Expected positive host energy for active inference")
    return dict(host=doc["host_id"],meter=doc["meter_id"],clock_alignment=doc["clock_alignment"],
                csv_sha256=digest, windows=values)
