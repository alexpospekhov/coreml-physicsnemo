"""Verify the complete local Hugging Face Dataset payload."""
import hashlib
import json
from pathlib import Path


def verify(root):
    release=json.loads((root/"release.json").read_text())
    raw=(root/"artifacts.jsonl").read_bytes()
    if hashlib.sha256(raw).hexdigest()!=release["indexSHA256"]:
        raise ValueError("Index differs from release manifest")
    rows=[json.loads(line) for line in raw.splitlines()]
    seen=set()
    for row in rows:
        relative=Path(row["path"])
        path=root/relative
        if relative.is_absolute() or ".." in relative.parts or path in seen:
            raise ValueError("Duplicate or invalid artifact path")
        seen.add(path)
        if path.stat().st_size!=row["bytes"]:raise ValueError("Size mismatch: "+row["path"])
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=row["sha256"]:
                raise ValueError("Digest mismatch: "+row["path"])
    count=len(rows);total=sum(r["bytes"] for r in rows)
    if (count,total)!=(release["fileCount"],release["payloadBytes"]):raise ValueError("Totals differ")
    return count,total


if __name__=="__main__":
    print("Verified files and payload bytes:",*verify(Path(__file__).resolve().parent))
