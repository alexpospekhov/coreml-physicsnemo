"""Prepare bounded Gray–Scott test windows from the archive used in NVIDIA's 3-D RNN example."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile

import h5py
import numpy as np

URL="https://zenodo.org/api/records/5148524/files/grayscott_test.tar.gz/content"
MD5="e5344985e9a8745f4cc452c22d044525"
SIZE=2432891303
MEMBER="grayscott_test.hdf5"


def digest(path,algorithm="sha256"):
    with path.open("rb") as f:return hashlib.file_digest(f,algorithm).hexdigest()


def stage(root):
    manifest=root/"source.json"
    if manifest.exists():
        saved=json.loads(manifest.read_text())
        if saved["url"]!=URL or saved["archiveMD5"]!=MD5:raise ValueError("Unexpected cached source")
        for c in saved["cases"]:
            if digest(root/c["file"])!=c["sha256"]:raise ValueError("Gray–Scott crop changed")
        return saved
    root.mkdir(parents=True,exist_ok=True);archive=root/"test.tar.gz"
    if not archive.exists():
        with tempfile.NamedTemporaryFile(dir=root,delete=False) as f:partial=Path(f.name)
        try:
            subprocess.run(["curl","-fLsS","--retry","2","--connect-timeout","12","--max-time","900","-o",partial,URL],check=True)
            if partial.stat().st_size!=SIZE or digest(partial,"md5")!=MD5:raise ValueError("Archive checksum differs")
            partial.replace(archive)
        finally:partial.unlink(missing_ok=True)
    if archive.stat().st_size!=SIZE or digest(archive,"md5")!=MD5:raise ValueError("Unexpected Gray–Scott archive")
    rows=[]
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        w=Path(tmp);h5=w/MEMBER
        with tarfile.open(archive,"r|gz") as tar:
            for info in tar:
                if info.name==MEMBER:
                    if not info.isfile() or info.size!=2953005312:raise ValueError("Unexpected HDF5 archive member")
                    stream=tar.extractfile(info)
                    with h5.open("wb") as out:shutil.copyfileobj(stream,out,1024*1024)
                    break
            else:raise ValueError("Missing Gray–Scott test member")
        with h5py.File(h5) as f:
            for traj,start in (("0",5),("1",17)):
                u,v=f[traj]["u"],f[traj]["v"]
                if u.ndim!=4 or v.shape!=u.shape or u.shape[0]<start+8:raise ValueError("Unexpected Gray–Scott field shape")
                window=(12,12,16);starts=[(size-length)//2 for size,length in zip(u.shape[1:],window,strict=True)]
                if min(starts)<0:raise ValueError("Source smaller than crop")
                axes=[slice(o,o+l) for o,l in zip(starts,window,strict=True)]
                idx=(slice(start,start+8),*axes)
                values=np.stack((u[idx],v[idx]),axis=0).astype('f')
                if not np.isfinite(values).all():raise ValueError("Nonfinite test field")
                name=f"test-{traj}-t{start}.npz";path=w/name
                np.savez_compressed(path,fields=values)
                rows.append(dict(trajectory=traj,start=start,steps=8,originalShape=list(u.shape),
                                 spatialStart=starts,spatialShape=list(window),file=name,sha256=digest(path)))
        doc=dict(url=URL,record="10.5281/zenodo.5148524",license="CC-BY-4.0",split="test",
                 archiveBytes=SIZE,archiveMD5=MD5,archiveSHA256=digest(archive),hdf5Member=MEMBER,channels=["u","v"],
                 layout="channel, time, three spatial axes in source HDF5 order",cases=rows)
        for c in rows:(w/c["file"]).replace(root/c["file"])
        m=w/"source.json";m.write_text(json.dumps(doc,indent=2)+"\n");m.replace(manifest)
    return doc


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("directory",type=Path)
    print(json.dumps(stage(p.parse_args().directory)["cases"],indent=2))
