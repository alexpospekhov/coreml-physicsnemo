"""Stage a full-grid ERA5 2 m temperature field for a 2010 CMIP6 evaluation case."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import ssl

import certifi
import fsspec
import h5py
import numpy as np
import requests


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    a.out.mkdir()
    url="https://nsf-ncar-era5.s3.amazonaws.com/e5.oper.an.sfc/201001/e5.oper.an.sfc.128_167_2t.ll025sc.2010010100_2010013123.nc"
    response=requests.head(url,timeout=30)
    response.raise_for_status()
    etag=response.headers["ETag"]
    ssl_ctx=ssl.create_default_context(cafile=certifi.where())
    valid=datetime(2010,1,2,12,tzinfo=timezone.utc)
    hours=int((valid-datetime(1900,1,1,tzinfo=timezone.utc)).total_seconds()/3600)
    with fsspec.open(url,mode="rb",ssl=ssl_ctx,block_size=2**20,headers={"If-Match":etag}) as stream,h5py.File(stream) as f:
        hour=36
        assert f["time"].attrs["units"]==b"hours since 1900-01-01 00:00:00"
        assert int(f["time"][hour])==hours and int(f["utc_date"][hour])==2010010212
        np.testing.assert_array_equal(f["latitude"][:],np.linspace(90,-90,721))
        np.testing.assert_array_equal(f["longitude"][:],np.arange(1440)*.25)
        var,=[v for v in f.values() if int(np.asarray(v.attrs.get("ecmwf_parameter",-1)).item())==167]
        assert var.attrs["units"]==b"K" and var.shape[1:]==(721,1440)
        raw=var[hour]
        for attr in ("_FillValue","missing_value"):
            if attr in var.attrs and np.any(raw==var.attrs[attr]):raise ValueError("Incomplete field")
        field=np.ascontiguousarray(raw.astype(np.float32)*float(var.attrs.get("scale_factor",1))+float(var.attrs.get("add_offset",0)),dtype="<f4")
        assert np.isfinite(field).all()
    np.save(a.out/"t2m.npy",field)
    doc=dict(source=url,etag=etag,valid_time=valid.isoformat(),shape=list(field.shape),unit="K",
             variable="t2m",min_K=float(field.min()),max_K=float(field.max()),sha256=hashlib.sha256(field.tobytes()).hexdigest(),
             scope="Verification reanalysis only. A complete corresponding CMIP6 initialization and preprocessing are required before scoring.")
    (a.out/"observation.json").write_text(json.dumps(doc,indent=2)+"\n")
if __name__=="__main__":main()
