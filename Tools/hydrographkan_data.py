"""Read selected Muncie hydrographs from the publisher's ZIP64 archive by HTTP range."""
import argparse
import hashlib
from pathlib import Path
import tempfile
import zipfile
import zlib

import requests

URL = "https://zenodo.org/api/records/14969507/files/HydroGraphNet.zip/content"
SIZE = 8282654094
TAIL_SIZE = 1024 * 1024
TAIL_SHA = "16dc20a5c548f28e99985368c4621bebf80707448850007015dd90db5013084a"


def fetch(start, end):
    headers = {"Range": f"bytes={start}-{end}", "Accept-Encoding": "identity"}
    with requests.get(URL, params={"range": f"{start}-{end}"}, headers=headers,
                      stream=True, timeout=(10, 45)) as response:
        expected = f"bytes {start}-{end}/{SIZE}"
        if response.status_code != 206 or response.headers.get("Content-Range") != expected:
            raise ValueError(f"Publisher did not serve the requested range {expected}")
        data = response.raw.read(end - start + 2)
        if len(data) != end - start + 1:
            raise ValueError("Incomplete archive range")
        return data


def stage(root):
    root.mkdir(parents=True, exist_ok=True)
    tail = fetch(SIZE - TAIL_SIZE, SIZE - 1)
    if hashlib.sha256(tail).hexdigest() != TAIL_SHA:
        raise ValueError("Changed ZIP central directory")
    with tempfile.TemporaryFile(dir=root) as sparse:
        sparse.seek(SIZE - TAIL_SIZE)
        sparse.write(tail)
        with zipfile.ZipFile(sparse) as archive:
            items = sorted(archive.infolist(), key=lambda entry: entry.header_offset)
            ends = {item.filename: next_offset for item, next_offset in
                    zip(items, [entry.header_offset for entry in items[1:]] + [archive.start_dir], strict=True)}

            def copy_member(name):
                info = archive.getinfo(name)
                target = root / name
                if target.is_file() and target.stat().st_size == info.file_size:
                    if zlib.crc32(target.read_bytes()) == info.CRC:
                        return
                start, end = info.header_offset, ends[name]
                if end - start > 20 * 1024**2 or info.file_size > 100 * 1024**2:
                    raise ValueError(f"Unexpected member size for {name}")
                sparse.seek(start)
                sparse.write(fetch(start, end - 1))
                with tempfile.NamedTemporaryFile(dir=root, delete=False) as staged:
                    try:
                        staged.write(archive.read(name))  # ZipFile verifies header, decompression and CRC.
                        staged.flush()
                        Path(staged.name).replace(target)
                    finally:
                        Path(staged.name).unlink(missing_ok=True)

            copy_member("train.txt")
            train = set((root / "train.txt").read_text().split())
            all_ids = [f"H{i}" for i in range(1, 501)]
            if not train or not train <= set(all_ids):
                raise ValueError("Unexpected publisher training IDs")
            held_out = [event for event in all_ids if event not in train]
            candidates = held_out or all_ids
            events = [candidates[0], candidates[-1]]
            for name in ["static_norm_stats.json", "dynamic_norm_stats.json"]:
                copy_member(name)
            for field in ("XY", "CA", "CE", "CS", "A", "CU", "N", "FA", "IP"):
                copy_member(f"M80_{field}.txt")
            for event in events:
                for field in ("WD", "US_InF", "V", "Pr"):
                    copy_member(f"M80_{field}_{event}.txt")
            (root / "selected.txt").write_text("\n".join(events) + "\n")
            print(events, len(train), "publisher training IDs", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    stage(parser.parse_args().directory)
