"""Stage CRC-verified prefixes of the publisher's immutable cylinder_flow TFRecords."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import time
import hashlib
import json
from pathlib import Path
import struct

from crc32c import crc32c
import requests

URL="https://storage.googleapis.com/dm-meshgraphnets/cylinder_flow"
GEN={"train":"1622067156357701","test":"1622065371731707"}


def masked_crc(data):
    crc=crc32c(data)
    return (((crc >> 15) | (crc << 17)) + 0xa282ead8) & 0xffffffff


def read_record(stream):
    header=stream.read(12)
    if len(header)!=12:raise EOFError("Truncated TFRecord header")
    size,checksum=struct.unpack("<QI",header)
    if checksum!=masked_crc(header[:8]) or not 0<size<128*1024**2:
        raise ValueError("Corrupt TFRecord length")
    payload=stream.read(size)
    footer=stream.read(4)
    if len(payload)!=size or len(footer)!=4 or struct.unpack("<I",footer)[0]!=masked_crc(payload):
        raise ValueError("Truncated or corrupt example")
    return header+payload+footer


@contextmanager
def range_stream(url,offset):
    """Overlap bounded ranges, deliver bytes to the CRC reader in strict source order."""
    with requests.head(url,timeout=30) as response:
        response.raise_for_status()
        size=int(response.headers.get("x-goog-stored-content-length") or response.headers["Content-Length"])
        etag=response.headers["ETag"]
    def fetch(start,end):
        for attempt in range(4):
            try:
                with requests.get(url,headers={"Range":f"bytes={start}-{end-1}","If-Match":etag},
                                  timeout=(15,90)) as response:
                    response.raise_for_status()
                    if response.status_code!=206 or response.headers.get("Content-Range")!=f"bytes {start}-{end-1}/{size}":
                        raise ValueError("Wrong byte range")
                    data=response.content
                    if len(data)!=end-start:raise IOError("Short byte range")
                    return data
            except (requests.RequestException,IOError):
                if attempt==3:raise
                time.sleep(1+attempt)
    with ThreadPoolExecutor(max_workers=6) as pool:
        chunk_size=16*1024**2
        offsets=iter(range(offset,size,chunk_size))
        pending=deque()
        def enqueue():
            start=next(offsets,None)
            if start is not None:pending.append(pool.submit(fetch,start,min(size,start+chunk_size)))
        for _ in range(6):enqueue()
        class Reader:
            available=memoryview(b"")
            def read(self,n):
                parts=[]
                while n:
                    if not self.available:
                        if not pending:break
                        self.available=memoryview(pending.popleft().result());enqueue()
                    used=min(n,len(self.available))
                    parts.append(self.available[:used]);self.available=self.available[used:];n-=used
                return b"".join(parts)
        try:yield Reader()
        finally:
            for future in pending:future.cancel()


def stage(folder,split,count):
    directory=folder/split
    directory.mkdir(exist_ok=True,parents=True)
    members=[];offset=0
    def record(i,raw):
        nonlocal offset
        members.append(dict(index=i,offset=offset,size=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
        offset+=len(raw)
    i=0
    while i<count and (path:=directory/f"{i:04}.tfrecord").exists():
        with path.open("rb") as stream:
            raw=read_record(stream)
            if stream.read(1):raise ValueError("Extra bytes after example")
        record(i,raw);i+=1
    url=f"{URL}/{split}.tfrecord?generation={GEN[split]}"
    if i<count:
        with range_stream(url,offset) as stream:
            while i<count:
                raw=read_record(stream)
                tmp=directory/f"{i:04}.partial"
                tmp.write_bytes(raw);tmp.rename(directory/f"{i:04}.tfrecord")
                record(i,raw);i+=1
                if i%50==0: print(split,i,offset,flush=True)
    (directory/"prefix.json").write_text(json.dumps(dict(url=url,records=members),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("folder",type=Path);a=p.parse_args()
    stage(a.folder,"test",1)
    stage(a.folder,"train",400)
