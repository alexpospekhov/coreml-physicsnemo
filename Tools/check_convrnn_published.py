"""Reproduce the four output files shipped with the PhysicsNeMo 2.1.1 recurrent forward tests."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
import torch
from check_fno_client import digest
from convrnn_reference import REV,TYPES,export

OUTPUTS={
    ("One2ManyRNN",2):("conv_rnn_one2many_2d_output.pth","0516ef4b48c7730d7811bee46a856adac97b162d17648c2d58b157dfedc5656a"),
    ("One2ManyRNN",3):("conv_rnn_one2many_3d_output.pth","89a6e67aaef5289db2ea32fcd84a4d72a9ede03db0df5a1b651e53471f956e4f"),
    ("Seq2SeqRNN",2):("conv_rnn_seq2seq_2d_output.pth","120f783697c0fedffc8946119d081dbfbe611ece82957e64a54a0e949d13013d"),
    ("Seq2SeqRNN",3):("conv_rnn_seq2seq_3d_output.pth","c095267c9a09ad1ace8e422ffbc31eb552ca70ea1daa7a68cf6a8b825a68ea89"),
}


def check(client,upstream,receipt):
    if subprocess.check_output(["git","-C",upstream,"rev-parse","HEAD"],text=True).strip()!=REV:
        raise ValueError("Unexpected PhysicsNeMo source revision")
    torch.set_num_threads(1);rows=[];atol=1e-4;rtol=1e-5
    with tempfile.TemporaryDirectory() as tmp,torch.inference_mode():
        work=Path(tmp)
        for (family,dim),(file,sha) in OUTPUTS.items():
            path=upstream/"test/models/rnn/data"/file
            if digest(path)!=sha:raise ValueError("Published output digest differs")
            expected=torch.load(path,weights_only=True,map_location="cpu")[0]
            many=family=="One2ManyRNN"
            cfg=dict(input_channels=1,dimension=dim,nr_latent_channels=8 if many else 4,
                     activation_fn="relu",nr_downsamples=2,nr_tsteps=4 if many else 8)
            torch.manual_seed(0)
            model=TYPES[family](**cfg).eval()
            x=torch.randn(2,1,1 if many else 8,*([8]*dim))
            original=model(x)
            torch.testing.assert_close(original,expected,atol=atol,rtol=rtol)
            state=work/"state.safetensors";inp=work/"input.npy";out=work/"output.npy"
            export(model,family,cfg,state);np.save(inp,x.numpy())
            row=dict(family=family,dimension=dim,file=file,sha256=sha,inputSHA256=digest(inp),outputShape=list(expected.shape),
                     pytorchMaxAbs=float((original-expected).abs().max()),swiftMaxAbs={})
            for dev in ("cpu","gpu"):
                subprocess.run([client,"predict",state,inp,out,dev],check=True)
                y=torch.from_numpy(np.load(out,allow_pickle=False))
                torch.testing.assert_close(y,expected,atol=atol,rtol=rtol)
                row["swiftMaxAbs"][dev]=float((y-expected).abs().max())
            rows.append(row)
    with receipt.open("x") as f:
        json.dump(dict(upstream=REV,clientSHA256=digest(client),torch=torch.__version__,seed=0,atol=atol,rtol=rtol,rows=rows),f,indent=2);f.write("\n")
    print("All four published output tensors matched on CPU and GPU")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("client","upstream","receipt"):p.add_argument(name,type=Path)
    a=p.parse_args();check(a.client.resolve(),a.upstream,a.receipt)
