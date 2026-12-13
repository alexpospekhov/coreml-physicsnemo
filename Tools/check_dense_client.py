"""Run the independent Swift package in fresh processes against the v2.0 fixture."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import platform
import struct
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "Fixtures/FullyConnected/reference.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    path.write_text(json.dumps(data, allow_nan=False))


def compare(actual, expected, tolerance, name):
    if actual["dtype"] != expected["dtype"] or actual["shape"] != expected["shape"]:
        raise ValueError(f"{name}: tensor shape/dtype mismatch")
    if len(actual["values"]) != math.prod(expected["shape"]):
        raise ValueError(f"{name}: invalid element count")
    maximum = 0.
    for index, (x, y) in enumerate(zip(actual["values"], expected["values"], strict=True)):
        # Swift JSONEncoder emits the shortest decimal that round-trips to Float.
        x, y = struct.unpack("<ff", struct.pack("<ff", x, y))
        delta = abs(x-y)
        if not math.isfinite(delta) or delta > tolerance["atol"] + tolerance["rtol"] * abs(y):
            raise ValueError(f"{name}[{index}]: {x} vs {y}, error {delta}")
        maximum = max(delta, maximum)
    return maximum


def verify_step(ref, checkpoint, step, expected, index):
    maxima = {}
    tol = ref["tolerances"]
    def check(a,b,kind,name):
        value=compare(a,b,tol[kind],name)
        maxima[kind]=max(maxima.get(kind,0),value)
    for field,key,kind in [("prediction","prediction","prediction"),("loss","loss","loss"),
                           ("inputGradient","input_gradient","gradient")]:
        check(step[field],expected[key],kind,field)
    truth=expected["after"]
    names=set(truth["parameters"])
    assert set(step["parameterGradients"])==set(checkpoint["parameters"])==set(checkpoint["moments"])==names
    assert checkpoint["step"]==index and checkpoint["buffers"]==truth["buffers"]
    assert checkpoint["sourceRandomState"]==truth["torch_rng_uint8_base64"]
    for name in sorted(names):
        check(step["parameterGradients"][name],expected["parameter_gradients"][name],"gradient",name)
        check(checkpoint["parameters"][name],truth["parameters"][name],"parameter",name)
        for native,original in [("first","exp_avg"),("second","exp_avg_sq")]:
            check(checkpoint["moments"][name][native],truth["adam"][name][original],original,name)
        assert truth["adam"][name]["step"]["values"]==[index]
    return maxima


def run(exe, tmp, ref):
    arch=ref["architecture"]
    adam=ref["optimizer"]
    cfg=dict(model=dict(inputFeatures=arch["in_features"],outputFeatures=arch["out_features"],
                        width=arch["layer_size"],hiddenLayers=arch["num_layers"],
                        activation=arch["activation_fn"],skipConnections=False),
             optimizer=dict(learningRate=adam["lr"],beta1=adam["betas"][0],beta2=adam["betas"][1],epsilon=adam["eps"]),
             seed=ref["seed"],parameters=ref["initial"]["parameters"],buffers=ref["initial"]["buffers"],
             sourceRandomState=ref["initial"]["torch_rng_uint8_base64"])
    save(tmp/"config",cfg)
    save(tmp/"batch",dict(input=ref["inputs"],target=ref["targets"]))
    save(tmp/"input",ref["inputs"])

    def call(*args, fail=False):
        process=subprocess.run([exe,*args],cwd=tmp,capture_output=True,text=True)
        if (process.returncode!=0)!=fail or (fail and process.returncode<0):
            raise RuntimeError(f"{args}: exit {process.returncode}: {process.stderr}")
        return process.stderr.strip()

    read=lambda name: json.loads((tmp/name).read_text())
    call("init","config","state0")
    start=read("state0")
    assert start["step"]==0 and start["moments"]=={} and start["buffers"]==ref["initial"]["buffers"]
    assert start["parameters"].keys()==cfg["parameters"].keys()
    for n,t in cfg["parameters"].items():
        compare(start["parameters"][n],t,dict(atol=0,rtol=0),n)
    call("predict","state0","input","eval")
    eval_error=compare(read("eval"),ref["first"]["prediction"],ref["tolerances"]["prediction"],"eval prediction")
    errors=[]
    for i,label in enumerate(["first","resumedSecond"],1):
        call("step",f"state{i-1}","batch",f"state{i}",f"receipt{i}")
        ck=read(f"state{i}")
        for field in ("schemaVersion","training","model","optimizer","mlxRandomKey"):
            assert start[field]==ck[field]
        errors.append(verify_step(ref,ck,read(f"receipt{i}"),ref[label],i))
    call("step","state1","batch","replay","replay-step")
    assert read("replay")==read("state2") and read("replay-step")==read("receipt2")
    rejects={}
    for corruption in ("missing-parameter","wrong-shape","missing-moment","nonfinite-value","missing-buffer"):
        ck=copy.deepcopy(read("state1"))
        name="final_layer.linear.weight"
        if corruption=="missing-parameter":del ck["parameters"][name]
        elif corruption=="wrong-shape":ck["parameters"][name]["shape"].reverse()
        elif corruption=="missing-buffer":del ck["buffers"]["device_buffer"]
        elif corruption=="missing-moment":del ck["moments"][name]
        elif corruption=="nonfinite-value":ck["parameters"][name]["values"][0]="NaN"
        save(tmp/"damaged",ck)
        rejects[corruption]=call("step","damaged","batch","bad-state","bad-step",fail=True)
        assert not (tmp/"bad-state").exists()
    seeded = dict(cfg)
    del seeded["parameters"]
    del seeded["sourceRandomState"]
    save(tmp/"seeded",seeded)
    call("init","seeded","seed-a")
    call("init","seeded","seed-b")
    assert read("seed-a")==read("seed-b")
    seeded["seed"] += 1
    save(tmp/"seeded",seeded)
    call("init","seeded","seed-c")
    assert read("seed-c")["parameters"]!=read("seed-a")["parameters"]
    bad_batch=read("batch")
    bad_batch["input"]["values"]=[3.0e38]*len(bad_batch["input"]["values"])
    save(tmp/"overflow",bad_batch)
    rejects["overflowing-batch"]=call("step","state1","overflow","bad-state","bad-step",fail=True)
    assert not (tmp/"bad-state").exists()
    return dict(maxAbsoluteErrors=errors,evalError=eval_error,repeatResumeIdentical=True,
                nativeSeedReproduced=True,
                parameterTensors=len(cfg["parameters"]),rejections=rejects)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("client",type=Path)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args()
    sha=digest(FIXTURE)
    assert sha==json.loads(FIXTURE.with_name("manifest.json").read_text())["referenceSHA256"]
    with tempfile.TemporaryDirectory() as temp:
        result=run(args.client.resolve(),Path(temp),json.loads(FIXTURE.read_text()))
    result.update(fixtureSHA256=sha,clientSHA256=digest(args.client),os=platform.mac_ver()[0],
                  chip=subprocess.check_output(["sysctl","-n","machdep.cpu.brand_string"],text=True).strip(),
                  xcode=subprocess.check_output(["xcodebuild","-version"],text=True).strip())
    with args.receipt.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
    print("2 fresh-process Swift steps matched PyTorch, including gradients and optimizer state")


if __name__=="__main__":
    main()
