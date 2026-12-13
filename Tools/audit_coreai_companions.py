"""Identify whether the six DrivAerML training snapshots contain any model parameters."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import pickle
import zipfile


class Placeholder(dict):
    def __init__(self,*parts):
        super().__init__()

    def __setstate__(self, state):
        pass


class StructureReader(pickle.Unpickler):
    """Read container keys without importing archive globals or materializing tensors."""
    def find_class(self, module, name):
        if (module,name)==("collections","OrderedDict"):
            return dict
        return Placeholder

    def persistent_load(self, pid):
        return None


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("inventory",type=Path)
    p.add_argument("cache",type=Path)
    p.add_argument("receipt",type=Path)
    a=p.parse_args()
    a.cache.mkdir(parents=True,exist_ok=True)
    doc=json.loads(a.inventory.read_text())
    records=doc.get("companion_files_requiring_content_audit",doc.get("training_companions",[]))
    if len(records)!=6:raise ValueError("Unexpected companion inventory")
    results=[]
    for r in records:
        target=a.cache/(r["sha256"]+".pt")
        def verify(path):
            with path.open("rb") as stream: return hashlib.file_digest(stream,"sha256").hexdigest()==r["sha256"]
        if not target.exists():
            with tempfile.TemporaryDirectory(dir=a.cache) as directory:
                tmp=Path(directory)/"download"
                url=r["source"]+"/resolve/"+r["revision"]+"/"+r["file"]
                subprocess.run(["curl","-fLsS","--retry","2","--max-time","180","-o",tmp,url],check=True)
                if not verify(tmp):raise ValueError("Publisher checksum mismatch")
                tmp.rename(target)
        elif not verify(target):raise ValueError("Cache checksum mismatch")
        with zipfile.ZipFile(target) as archive:
            candidates=[name for name in archive.namelist() if name.endswith("/data.pkl")]
            if len(candidates)!=1:raise ValueError("Unexpected checkpoint container")
            with archive.open(candidates[0]) as member:state=StructureReader(member).load()
        results.append(dict(file=r["file"],sha256=r["sha256"],top_level=list(state),
                            sections={k:list(v)[:16] for k,v in state.items() if isinstance(v,dict)}))
    a.receipt.write_text(json.dumps(results,indent=2)+"\n")
if __name__=="__main__":main()
