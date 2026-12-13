"""Check the fused Core AI Metal attention primitive at corners, edges and interior queries."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from coreai_torch import TorchConverter,get_decomp_table
from coreai_local_attention import make_kernel,call_kernel


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("client",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args();a.out.mkdir()
    h,w,heads,size=8,9,2,5
    def reference(q,k,v,kernel):
        grid=torch.arange(h*w).reshape(h,w)
        keys=[]
        for y in range(h):
            for x in range(w):
                start_y=min(max(0,y-kernel//2),h-kernel)
                start_x=min(max(0,x-kernel//2),w-kernel)
                keys.append(grid[start_y:start_y+kernel,start_x:start_x+kernel].flatten())
        ids=torch.stack(keys)
        q,k,v=[z.reshape(h*w,heads,64) for z in (q,k,v)]
        return torch.nn.functional.scaled_dot_product_attention(q[:,:,None],k[ids].transpose(1,2),
                                                                v[ids].transpose(1,2)).reshape(1,h,w,heads,64)
    kernel=make_kernel(h,w,heads,size,reference)
    class Layer(torch.nn.Module):
        def forward(self,q,k,v):return call_kernel(kernel,q,k,v)
    torch.manual_seed(1515)
    inputs=tuple(torch.randn(1,h,w,heads,64) for _ in range(3))
    ep=torch.export.export(Layer(),inputs).run_decompositions(get_decomp_table())
    cv=TorchConverter()
    cv.register_custom_kernels([kernel])
    cv.add_exported_program(ep,input_names=["q","k","v"],output_names=["out"]).to_coreai().save_asset(a.out/"LocalAttention.aimodel")
    for name,x in zip("qkv",inputs,strict=True):x.numpy().tofile(a.out/(name+".f32"))
    subprocess.run([a.client.resolve(),a.out],check=True)
    actual=torch.from_numpy(np.fromfile(a.out/"out.f32","<f4")).reshape_as(inputs[0])
    gold=reference(*inputs,size)
    torch.testing.assert_close(actual,gold,atol=2e-5,rtol=2e-5)
    delta=(actual-gold).abs()
    (a.out/"receipt.json").write_text(json.dumps(dict(seed=1515,shape=list(actual.shape),neighborhood=size,
        mae=delta.mean().item(),max_abs=delta.max().item(),atol=2e-5,rtol=2e-5),indent=2)+"\n")


if __name__=="__main__":main()
