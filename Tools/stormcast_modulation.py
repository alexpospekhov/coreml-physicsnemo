"""Export independently owned DiT modulation projections, preserving the upstream chunk order."""
import torch
from typing import NamedTuple


class ModulationParts(NamedTuple):
    vectors: tuple

    def chunk(self, chunks, dim):
        assert dim==1 and chunks==len(self.vectors)
        return self.vectors


class SeparateProjection(torch.nn.Module):
    def __init__(self,source,parts):
        super().__init__()
        self.activation=source[0]
        linear=source[1]
        weights=linear.weight.detach().chunk(parts,dim=0)
        biases=linear.bias.detach().chunk(parts,dim=0)
        self.projections=torch.nn.ModuleList()
        for w,b in zip(weights,biases,strict=True):
            layer=torch.nn.Linear(w.shape[1],w.shape[0],device=w.device,dtype=w.dtype)
            layer.weight=torch.nn.Parameter(w.clone(),requires_grad=False)
            layer.bias=torch.nn.Parameter(b.clone(),requires_grad=False)
            self.projections.append(layer)

    def forward(self,c):
        activated=self.activation(c)
        return ModulationParts(tuple(layer(activated) for layer in self.projections))


def separate_modulation(dit):
    for block in dit.blocks:
        block.adaptive_modulation=SeparateProjection(block.adaptive_modulation,6)
    proj=dit.detokenizer.proj_layer
    proj.adaptive_modulation=SeparateProjection(proj.adaptive_modulation,2)
