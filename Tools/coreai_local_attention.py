"""Fused 2-D noncausal neighborhood attention for FP32, 64 channels per head, Apple GPU."""
import torch
from coreai.authoring import MetalParameter
from coreai_torch import TorchMetalKernel


def make_kernel(height,width,heads,kernel,reference):
    if min(height,width)<kernel or kernel%2!=1:raise ValueError("Invalid neighborhood")
    def torch_impl(query: torch.Tensor,key: torch.Tensor,value: torch.Tensor) -> torch.Tensor:
        layout=(1,height,width,heads,64)
        return reference(query.reshape(layout),key.reshape(layout),value.reshape(layout),kernel).reshape(-1,64)

    # One threadgroup covers one query position and head. Each SIMD lane accumulates
    # two value channels. A running maximum keeps the unnormalized softmax stable.
    src="""
        uint pixel = gid.x / 32;
        uint head = gid.y;
        uint lane = gid.x % 32;
        uint row = pixel / WIDTH;
        uint col = pixel % WIDTH;
        uint top = uint(clamp(int(row) - KERNEL/2, 0, HEIGHT-KERNEL));
        uint left = uint(clamp(int(col) - KERNEL/2, 0, WIDTH-KERNEL));
        uint qi = pixel * HEADS + head;
        float q0 = query[lane,qi];
        float q1 = query[lane+32,qi];
        float m = -INFINITY, total = 0.0f;
        float a0 = 0.0f, a1 = 0.0f;
        for (uint y=top; y<top+KERNEL; ++y) {
            for (uint x=left; x<left+KERNEL; ++x) {
                uint ki = (y * WIDTH + x) * HEADS + head;
                float score = simd_sum(q0*key[lane,ki] + q1*key[lane+32,ki]) * 0.125f;
                float next = max(m,score);
                float oldWeight = exp(m-next), newWeight = exp(score-next);
                a0 = a0*oldWeight + value[lane,ki]*newWeight;
                a1 = a1*oldWeight + value[lane+32,ki]*newWeight;
                total = total*oldWeight + newWeight;
                m = next;
            }
        }
        result[lane,qi] = a0/total;
        result[lane+32,qi] = a1/total;
    """
    for name,val in [("WIDTH",width),("HEIGHT",height),("HEADS",heads),("KERNEL",kernel)]:
        src=src.replace(name,str(val))
    return TorchMetalKernel(f"local_attention_{height}_{width}_{heads}_{kernel}",
        input_names=["query","key","value"],result_names=["result"],src=src,torch_defn=torch_impl,
        metal_params=[MetalParameter("gid","uint2","thread_position_in_grid")])


def call_kernel(op,q,k,v):
    batch,h,w,heads,dim=q.shape
    if batch!=1 or dim!=64:raise ValueError("Expected batch one and head dimension 64")
    values=[a.reshape(h*w*heads,64) for a in (q,k,v)]
    out=op(*values,threads_per_grid=(32*h*w,heads,1),threads_per_thread_group=(32,1,1),
           result_shapes=[[h*w*heads,64]])
    return out.reshape(1,h,w,heads,64)
