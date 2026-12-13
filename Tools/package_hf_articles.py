"""Build and verify the English Community Articles submission kit from the repository."""
import argparse
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ARTICLES = ROOT / "Docs/Articles"


def package(output):
    output.parent.mkdir(parents=True, exist_ok=True)
    files = subprocess.check_output(["git", "-C", ROOT, "ls-files", "-z", "Docs/Articles"], text=True).split("\0")
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        work = Path(tmp)
        archive = work / "articles.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            for rel in sorted(filter(None, files)):
                source = ROOT / rel
                entry = zipfile.ZipInfo("PhysicsNeMo-HF-Articles/" + source.relative_to(ARTICLES).as_posix())
                entry.compress_type = zipfile.ZIP_DEFLATED
                entry.create_system = 3
                entry.external_attr = 0o100644 << 16
                bundle.writestr(entry, source.read_bytes())
        with zipfile.ZipFile(archive) as bundle:
            if bundle.testzip() is not None:
                raise ValueError("Article archive checksum failure")
            bundle.extractall(work)
        subprocess.run([sys.executable, "verify.py"], cwd=work / "PhysicsNeMo-HF-Articles", check=True)
        archive.replace(output)
    with output.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    print(package(a.output.resolve()))
