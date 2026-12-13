"""Identify the legacy tile's projection weights, positional tokens and attention domain."""
import argparse
import json
from pathlib import Path
import re
import zipfile

import numpy as np
import torch
from coremltools.libmilstoragepython import _BlobStorageReader
from check_fno_client import digest


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for n in ("checkpoint","compiled","receipt"):parser.add_argument(n,type=Path)
    a=parser.parse_args()
    checksum=digest(a.checkpoint)
    if checksum!="b7e545f7368c2fca3be7db34fd210c1691f4dc65c43d4aaf79f9c951986a2ce3":raise ValueError("Wrong checkpoint")
    with zipfile.ZipFile(a.checkpoint) as z:
        cfg=json.loads(z.read("args.json"))["__physicsnemo.Module__.model.model"]["__args__"]
        with z.open("model.pt") as f:state=torch.load(f,weights_only=True,map_location="cpu")
    path=a.compiled/"model.mil"
    mil=path.read_text()
    reader=_BlobStorageReader(str(a.compiled/"weights/weight.bin"))
    def blob(name):
        decl=next(l for l in mil.splitlines() if f" {name} = const()" in l)
        offset=int(re.search(r"offset = tensor<uint64, \[\]>\((\d+)\)",decl)[1])
        return np.asarray(reader.read_fp16_data(offset)).view(np.float16)
    matched=0
    for i in range(cfg["depth"]):
        expected=state[f"model.model.blocks.{i}.attention.qkv.weight"].half().numpy().ravel()
        np.testing.assert_array_equal(blob(f"dit_blocks_{i}_attention_qkv_weight_to_fp16"),expected)
        matched+=expected.size
    grid=[n//cfg["patch_size"] for n in cfg["input_size"]]
    pos=state["model.model.tokenizer.pos_embed"]
    local=blob("tile_pos_embed_to_fp16").reshape(1,4096,768)
    np.testing.assert_array_equal(pos[:,:4096].half().numpy(),local)
    tile=pos.reshape(1,*grid,768)[:,:64,:64].reshape(1,4096,768).half().numpy()
    doc=dict(source_checkpoint_sha256=checksum,matched_qkv_values=matched,token_grid=grid,
             source_local_kernel=[cfg["attn_kwargs"]["attn_kernel"]]*2,preview_token_grid=[64,64],
             global_softmax_ops=len(re.findall(r"tensor<fp16, \[1, 12, 4096, 4096\]> \w+ = softmax\(",mil)),
             preview_position_equals_flat_prefix=True,preview_position_difference_count_vs_upper_left=int(np.count_nonzero(local!=tile)),
             compiled_mil_sha256=digest(path))
    a.receipt.write_text(json.dumps(doc,indent=2)+"\n")


if __name__=="__main__":main()
