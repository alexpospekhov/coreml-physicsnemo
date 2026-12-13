"""Produce exact HEALPix halo source pairs plus independent forward and adjoint controls."""
import argparse
import json
from pathlib import Path
import torch
from safetensors.torch import save_file
from physicsnemo.nn.module.hpx.padding import HEALPixPadding,HEALPixFoldFaces,HEALPixUnfoldFaces
from check_fno_client import digest


def fixtures(root):
    torch.set_num_threads(1);root.mkdir();rows=[]
    for i,(side,pad,b,c,nhwc) in enumerate(((1,1,1,1,False),(4,1,2,3,True),(5,2,2,2,False),(6,3,1,3,True),(4,4,1,2,False))):
        torch.manual_seed(1493+i);layer=HEALPixPadding(pad,enable_nhwc=nhwc)
        ids=torch.arange(12*side**2,dtype=torch.float64).reshape(12,1,side,side)
        mean=layer(ids);square=layer(ids.square());sigma=(square-mean.square()).clamp_min(0).sqrt()
        low=(mean-sigma).to(torch.int32);high=(mean+sigma).to(torch.int32)
        assert torch.equal((low.double()+high.double())*.5,mean)
        shape=(b,12,c,side,side)
        x=torch.randn(shape,requires_grad=True);fold=HEALPixFoldFaces(nhwc);unfold=HEALPixUnfoldFaces(12,nhwc)
        torch.testing.assert_close(unfold(fold(x)),x,atol=0,rtol=0)
        y=layer(fold(x));q=torch.randn_like(y)/y.numel()**.5;(y*q).sum().backward()
        flat=x.detach().permute(0,1,3,4,2).reshape(b,-1,c)
        gathered=(flat[:,low.flatten().long()]*.5+flat[:,high.flatten().long()]*.5)
        matched=gathered.reshape(b*12,side+2*pad,side+2*pad,c).permute(0,3,1,2)
        torch.testing.assert_close(matched,y,atol=0,rtol=0)
        probe=q.reshape(b,12,c,side+2*pad,side+2*pad).permute(0,1,3,4,2).reshape(b,-1,c)
        adjoint=torch.zeros_like(flat)
        for source in (low,high):
            adjoint.index_add_(1,source.flatten().long(),0.5*probe)
        actual=x.grad.permute(0,1,3,4,2).reshape_as(flat)
        torch.testing.assert_close(adjoint,actual,atol=2e-7,rtol=2e-5)
        if int((low!=high).sum())!=8*pad:raise ValueError("Unexpected equatorial diagonal count")
        name=f"side{side}-pad{pad}";folder=root/name;folder.mkdir()
        def save(name,tensors):
            p=folder/name;save_file({k:v.detach().contiguous().clone() for k,v in tensors.items()},str(p));return digest(p)
        rows.append(dict(name=name,side=side,padding=pad,batch=b,channels=c,channelsLastMemory=nhwc,
                         blendedSites=int((low!=high).sum()),inputSHA256=save("input.safetensors",dict(input=fold(x),cotangent=q)),
                         referenceSHA256=save("reference.safetensors",dict(low=low.flatten(),high=high.flatten(),output=y,inputGradient=fold(x.grad)))))
    (root/"manifest.json").write_text(json.dumps(dict(upstream="7e08f49f0af9af547f5834abbdcb7c486e2a4f32",torch=torch.__version__,cases=rows),indent=2)+"\n")
    print(len(rows),"HEALPix forward, address-pair and gradient controls")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("output",type=Path);fixtures(p.parse_args().output)
