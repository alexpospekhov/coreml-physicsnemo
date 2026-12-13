"""PhysicsNeMo PhysicsInformer and closed-form controls for a manufactured 2-D Poisson problem."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import sympy
import torch
from physicsnemo.sym.eq.pde import PDE
from physicsnemo.sym.eq.phy_informer import PhysicsInformer

ROOT = Path(__file__).resolve().parents[1]
POINTS = [[.125,.25],[.375,.875],[.625,.5],[.875,.75]]
WALL = [[0.,.125],[0.,.875],[.25,0.],[.75,0.]]
FLUX = [[1.,.25],[1.,.5],[1.,.875]]
INITIAL = [0.75,1.25]
LR, MOMENTUM = .01,.5
ATOL, RTOL = 2e-6, 2e-5


class Poisson(PDE):
    def __init__(self):
        self.dim = 2
        x,y = sympy.symbols("x y")
        u = sympy.Function("u")(x,y)
        self.equations = dict(residual=u.diff(x,2)+u.diff(y,2)-6*x-2,
                              mixed=u.diff(x,y), dx=u.diff(x), xx=u.diff(x,2), yy=u.diff(y,2))


def field(params, coords):
    x,y=coords[:,:1],coords[:,1:]
    return params[0]*(x*x*x+x*y)+params[1]*y*y


def run_step(informer,params,optimizer):
    coords,wall,flux=[torch.tensor(q,requires_grad=True) for q in (POINTS,WALL,FLUX)]
    def call(q):
        return informer.forward(dict(u=field(params,q),coordinates=q,x=q[:,:1]))
    evaluated=call(coords)
    residual=evaluated["residual"].flatten()
    bc=field(params,wall).flatten()-field(torch.ones_like(params),wall).flatten()
    normal=call(flux)["dx"].flatten()-(3+flux[:,1])
    loss=residual.square().mean()+bc.square().mean()+normal.square().mean()
    optimizer.zero_grad()
    loss.backward()
    # Analytic derivatives of the three residual groups, independent of PhysicsInformer.
    x,y=coords[:,0],coords[:,1]
    zero=torch.zeros_like(flux[:,0])
    basis=(torch.stack([6*x,torch.full_like(x,2)],1),
           torch.stack([wall[:,0]**3+wall[:,0]*wall[:,1],wall[:,1]**2],1),
           torch.stack([3+flux[:,1],zero],1))
    analytic=[matrix @ (params.detach()-1) for matrix in basis]
    for v,w in zip((residual,bc,normal),analytic,strict=True):
        torch.testing.assert_close(v,w,rtol=RTOL,atol=ATOL)
    gradient=sum(2*(v[:,None]*b).mean(0) for v,b in zip(analytic,basis,strict=True))
    torch.testing.assert_close(gradient,params.grad,rtol=RTOL,atol=ATOL)
    for name,true in dict(dx=params[0]*(3*x*x+y),mixed=params[0].expand_as(x),
                          xx=params[0]*6*x,yy=2*params[1].expand_as(x)).items():
        torch.testing.assert_close(evaluated[name].flatten(),true,rtol=RTOL,atol=ATOL)
    out={k:v.detach().flatten().tolist() for k,v in evaluated.items()}
    out.update(dirichlet=bc.detach().tolist(),neumann=normal.detach().tolist(),
               loss=loss.detach().item(),gradient=params.grad.tolist())
    optimizer.step()
    out.update(after=params.detach().tolist(),momentum=optimizer.state[params]["momentum_buffer"].tolist())
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check",action="store_true")
    p.add_argument("--resume",type=Path,help=argparse.SUPPRESS)
    p.add_argument("--receipt",type=Path,help=argparse.SUPPRESS)
    args=p.parse_args()
    if importlib.metadata.version("nvidia-physicsnemo")!="2.1.1" or torch.__version__!="2.10.0":
        raise ValueError("Expected pinned PhysicsNeMo and torch")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    pde=Poisson()
    pi=PhysicsInformer(list(pde.equations),pde,grad_method="autodiff",device="cpu")
    params=torch.nn.Parameter(torch.tensor(INITIAL))
    opt=torch.optim.SGD([params],lr=LR,momentum=MOMENTUM)
    if args.resume:
        snap=torch.load(args.resume,weights_only=True,map_location="cpu")
        with torch.no_grad():params.copy_(snap["param"])
        opt.load_state_dict(snap["optimizer"])
        args.receipt.write_text(json.dumps(run_step(pi,params,opt)))
        return
    first=run_step(pi,params,opt)
    with tempfile.TemporaryDirectory() as tmp:
        file=Path(tmp)/"after1.pt";receipt=Path(tmp)/"step2.json"
        torch.save(dict(param=params.detach(),optimizer=opt.state_dict()),file)
        second=run_step(pi,params,opt)
        subprocess.run([sys.executable,__file__,"--resume",file,"--receipt",receipt],check=True)
        assert json.loads(receipt.read_text())==second
    true_params=torch.nn.Parameter(torch.ones(2))
    exact=run_step(pi,true_params,torch.optim.SGD([true_params],lr=0,momentum=MOMENTUM))
    assert exact["loss"]==0 and exact["gradient"]==[0,0]
    data=dict(dtype="float32",torch=torch.__version__,physicsnemo="2.1.1",interior=POINTS,
              wall=WALL,flux=FLUX,initial=INITIAL,lr=LR,momentum=MOMENTUM,atol=ATOL,rtol=RTOL,
              first=first,second=second,exactSolution=exact)
    payload=(json.dumps(data,indent=2,sort_keys=True,allow_nan=False)+"\n").encode()
    dest=ROOT/"Fixtures/Poisson2D/reference.json"
    if args.check:
        if dest.read_bytes()!=payload:raise ValueError("PDE reference differs")
    else:dest.write_bytes(payload)
    print(hashlib.sha256(payload).hexdigest(),first["loss"],second["loss"],"analytical checks and resume passed")


if __name__=="__main__":main()
