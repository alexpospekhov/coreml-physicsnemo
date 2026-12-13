"""Build a local Hugging Face Dataset snapshot using an explicit artifact inventory."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT=Path(__file__).resolve().parents[1]
UPSTREAM="7e08f49f0af9af547f5834abbdcb7c486e2a4f32"
FCN="c67a63995f6c8e0e557eb3d791f32f437e9b02d5"
TRANS="96477aeb86d24c26ccf0797bca1b3851268017d0"
CFD="5d448b209bf654503c64ce7261c34fa125f46392"
OML="NVIDIA Open Model Agreement"
COMMUNITY="NVIDIA Community Model License"
BYSA="CC-BY-SA-4.0"
APACHE="Apache-2.0"


def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()


def stage(art,out):
    revision=subprocess.check_output(["git","-C",ROOT,"rev-parse","HEAD"],text=True).strip()
    git="https://github.com/alexpospekhov/coreml-physicsnemo"
    if out.exists():raise ValueError("Choose a new dataset output")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as scratch:
        work=Path(scratch)/"dataset";work.mkdir()
        rows=[]
        def add(file,path,role,source,rev,terms,expected=None):
            target=work/path
            if target.exists():raise ValueError("Path collision: "+path)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copyfile(file,target)
            digest=sha(target)
            if expected and digest!=expected:raise ValueError("Source identity differs: "+path)
            rows.append(dict(path=path,kind=role,bytes=target.stat().st_size,sha256=digest,source=source,revision=rev,terms=terms))
        def own(file,path,role,terms=APACHE):add(file,path,role,git,revision,terms)
        for name in ("README.md","verify.py","NOTICES.md"):own(ROOT/"Dataset"/name,name,"dataset-documentation")
        own(ROOT/"LICENSE","licenses/Apache-2.0.txt","licence")
        own(ROOT/"Fixtures/SRResNet/NOTICE.txt","licenses/SRResNet-upstream.txt","licence","MIT")
        own(ROOT/"Fixtures/Pix2Pix/NOTICE.txt","licenses/Pix2Pix-upstream.txt","licence","BSD source notices")
        for name,expected,url in [
            ("CC-BY-4.0.txt","9ba9550ad48438d0836ddab3da480b3b69ffa0aac7b7878b5a0039e7ab429411","https://creativecommons.org/licenses/by/4.0/legalcode.txt"),
            ("NVIDIA-Community-Model-License.pdf","3074b5b3cd2abcde86b118a4a20055a0c1bad15564042734fb7a08c58e9c6364","https://www.nvidia.com/content/dam/en-zz/Solutions/license-agreements/enterprise-software/NVIDIA-Models-Community-License-2025-04-15-FINAL.pdf"),
            ("NVIDIA-Open-Model-Agreement-2026-04-02.pdf","679cc672f7c10322db9426b1e0f4b1dc48148438e3c9e9133228ab13c00ec13c","https://www.nvidia.com/content/dam/en-zz/Solutions/license-agreements/enterprise-services/nvidia-open-model-agreement-2026-04-02.pdf"),
            ("CC-BY-SA-4.0.txt","28a9529c7d0bb4dc51f4bf5c116a3d16ef247a052f7591466768ddf563fd1cf5","https://creativecommons.org/licenses/by-sa/4.0/legalcode.txt")]:
            add(art/"dataset-sources"/name,"licenses/"+name,"licence",url,expected,"publisher licence text",expected)
        proof=ROOT/"Docs/Compatibility"
        fcn=json.loads((proof/"FOURCASTNET_ERA5.json").read_text()); folder=art/"fourcastnet1"
        src="https://huggingface.co/nvidia/fourcastnet1"
        add(folder/"fcn.safetensors","weights/fourcastnet/fcn.safetensors","trained-weights",src,FCN,APACHE,fcn["swiftCheckpointSHA256"])
        for name,d in json.loads((proof/"FOURCASTNET_WEIGHTS.json").read_text())["statistics"].items():
            add(folder/name,"weights/fourcastnet/"+name,"normalization",src,FCN,APACHE,d["sha256"])
        add(folder/"README.md","licenses/NVIDIA-FourCastNet-card.md","source-card",src,FCN,APACHE)
        pack="FourCastNet-v1-fullband.mlpackage"
        for name,expected in fcn["restoredCoreML"]["files"].items():
            add(folder/pack/name,"weights/fourcastnet/"+pack+"/"+name,"corrected-coreml-package",src,FCN,APACHE,expected)
        for name in ("catalog.json","channels.json"):
            own(ROOT/"Fixtures/FourCastNetCatalog"/name,"weights/fourcastnet/"+name,"sdk-resource")
        corr=json.loads((proof/"CORRDIFF_PACKAGE.json").read_text())
        pack=corr["package"]
        for name,expected in corr["files"].items():
            add(art/"corrdiff-native-sampling"/pack/name,"weights/corrdiff/"+pack+"/"+name,
                "corrected-coreml-package",corr["source"],corr["revision"],corr["license"],expected)
        add(ROOT/"models/climate/CorrDiff-Diffusion/LICENSE.NVIDIA","licenses/CorrDiff-OpenMDW-1.1.txt",
            "licence",corr["source"],corr["revision"],corr["license"])
        for config in json.loads((proof/"DENSE_ONNX.json").read_text())["checks"]:
            variant=config["activation"]
            for name,field in (("trained","checkpoint_sha256"),("model.onnx","graph_sha256")):
                add(art/"onnx-interop/dense-3"/variant/name,"controls/DenseONNX/"+variant+"/"+name,
                    "one-step-training-control",git,revision,APACHE,config[field])
        src="https://catalog.ngc.nvidia.com/orgs/nvidia/teams/earth-2/models/afno_dx_fi-v1-era5"
        folder=art/"modafno-era5-v0.1.0"
        mod=json.loads((proof/"MODAFNO_ERA5.json").read_text())
        add(folder/"model.safetensors","weights/modafno/model.safetensors","trained-weights",src,"v0.1.0",COMMUNITY,mod["swiftSafetensorsSHA256"])
        import base64
        for entry in mod["modelFiles"]:
            name=entry["path"]
            if name in ("global_means.npy","global_stds.npy"):
                add(folder/name,"weights/modafno/"+name,"normalization",src,"v0.1.0",COMMUNITY,base64.b64decode(entry["sha256_base64"]).hex())
        cfd=art/"cfd-validation-197"
        snapshot=cfd/"snapshot-surface-volume"
        doc=json.loads((snapshot/"manifest.json").read_text())
        trans="https://huggingface.co/nvidia/transolver_drivaerml"
        drives="https://huggingface.co/datasets/neashton/drivaerml"
        add(snapshot/"manifest.json","transolver/manifest.json","swift-release-manifest",git,revision,APACHE,
            "3a6e92027059ec7507ad62050ecbdb275eba4b8d2fa22952460f92b56f2c5d1c")
        for model in doc["models"]:
            for f in model["files"]:
                rel=model["package"]+"/"+f["path"]
                add(snapshot/rel,"transolver/"+rel,"coreml-package",trans,TRANS,OML,f["sha256"])
            f=model["statistics"];rel=f["path"]
            add(snapshot/rel,"transolver/"+rel,"normalization",trans,TRANS,OML,f["sha256"])
        for case in doc["cases"]:
            for domain in ("surface","volume"):
                f=case[domain];rel=f["path"]
                add(snapshot/rel,"transolver/"+rel,"prepared-cfd-case",drives,CFD,BYSA,f["sha256"])
        add(art/"upstream/README.md","licenses/NVIDIA-Transolver-card.md","source-card",trans,TRANS,OML)
        add(cfd/"errors.csv","results/TRANSOLVER_CFD.csv","validation",drives,CFD,BYSA)
        for p in sorted((ROOT/"Fixtures").glob("*/*.json")):
            if p.parent.name=="FourCastNetCatalog": continue
            if p.parent.name=="Mesh" and p.name.startswith("run_"):
                add(p,"controls/Mesh/"+p.name,"derived-cfd-mesh",drives,CFD,BYSA)
            else:own(p,"controls/"+p.parent.name+"/"+p.name,"numeric-control")
        # Bounded, seeded fixtures include inputs, all original parameters, and native comparison targets.
        receipts={"HybridMeshGraphNet":"HYBRID_MESHGRAPH_REGRESSION.json",
                  "BiStrideMeshGraphNet":"BISTRIDE_REGRESSION.json",
                  "GraphCastNet":"GRAPHCAST_REGRESSION.json",
                  "SRResNet":"SRRESNET_REGRESSION.json",
                  "Pix2Pix":"PIX2PIX_REGRESSION.json",
                  "ConvRNN":"CONVRNN_REGRESSION.json",
                  "MeshGraphKAN":"MESHGRAPHKAN_REGRESSION.json"}
        for family,sub,manifest_key,keys in [
            ("FNO","fno-reference-2","case",["state.json","input.json","reference.json"]),
            ("AFNO","afno-reference-1","name",["state.safetensors","input.json","reference.json"]),
            ("ModAFNO","modafno-reference-final","name",["model.safetensors","input.json","ref.json"]),
            ("MeshGraphNet","meshgraph-ref-1","name",["state.safetensors","input.json","reference.json"]),
            ("MeshGraphKAN","meshgraphkan-controls-1","name",["state.safetensors","input.json","reference.json"]),
            ("BiStrideMeshGraphNet","bistride-controls-1","name",["state.safetensors","input.json","reference.json"]),
            ("GraphCastNet","graphcast-controls-2","name",["state.safetensors","geometry.safetensors","input.json","reference.json"]),
            ("SRResNet","srresnet-controls-2","name",["state.safetensors","input.json","reference.json"]),
            ("Pix2Pix","pix2pix-controls-1","name",["state.safetensors","input.json","training-input.json","reference.json"]),
            ("ConvRNN","convrnn-controls-1","name",["state.safetensors","input.json","reference.json"]),
            ("HybridMeshGraphNet","hybrid-mgn-controls-1","name",["state.safetensors","input.json","reference.json"])]:
            m=json.loads((ROOT/"Fixtures"/family/"manifest.json").read_text())
            recorded=json.loads((proof/receipts[family]).read_text()) if family in receipts else None
            for item in m["cases"]:
                tag=item[manifest_key]
                for name in keys:
                    p=art/sub/tag/name
                    expected=item.get("hashes",{}).get(p.stem)
                    if name=="input.json":expected=expected or item.get("inputSHA256")
                    elif name=="training-input.json":expected=item["trainingInputSHA256"]
                    elif name in ("ref.json","reference.json"):expected=expected or item.get("referenceSHA256")
                    if recorded is not None and name in ("state.safetensors","geometry.safetensors"):
                        hash_key = "stateSHA256" if name=="state.safetensors" else "geometrySHA256"
                        hashes={r[hash_key] for r in recorded["results"] if r["case"]==tag}
                        if len(hashes)!=1:raise ValueError(f"Missing or inconsistent tested {name} for {tag}")
                        expected=hashes.pop()
                    add(p,f"controls/{family}/{tag}/{name}","regression-fixture","https://github.com/NVIDIA/physicsnemo",UPSTREAM,APACHE,expected)
        hybrid=json.loads((proof/"HYBRID_MESHGRAPH_PLATE.json").read_text())
        add(art/"deforming-plate/seeded-model.safetensors","controls/HybridMeshGraphNet/plate/seeded-model.safetensors",
            "initialized-architecture-control","https://github.com/NVIDIA/physicsnemo",UPSTREAM,APACHE,hybrid["modelSHA256"])
        muncie=json.loads((proof/"MESHGRAPHKAN_MUNCIE.json").read_text())
        add(art/"hydrographkan/seeded-model.safetensors","controls/MeshGraphKAN/muncie/seeded-model.safetensors",
            "initialized-architecture-control","https://github.com/NVIDIA/physicsnemo",UPSTREAM,APACHE,muncie["swiftWeightsSHA256"])
        bistride=json.loads((proof/"BISTRIDE_CYLINDER.json").read_text())
        add(art/"bistride-cylinder/seeded-model.safetensors","controls/BiStrideMeshGraphNet/cylinder/seeded-model.safetensors",
            "initialized-architecture-control","https://github.com/NVIDIA/physicsnemo",UPSTREAM,APACHE,bistride["stateSHA256"])
        graphcast=json.loads((proof/"GRAPHCAST_ERA5.json").read_text())
        add(art/"graphcast-era5/model.safetensors","controls/GraphCastNet/era5/seeded-model.safetensors",
            "initialized-architecture-control","https://github.com/NVIDIA/physicsnemo",UPSTREAM,APACHE,graphcast["stateSHA256"])
        geometry_manifest=ROOT/"Fixtures/GraphCastNet/geometry-manifest.json"
        geometry_receipt=json.loads((proof/"GRAPHCAST_GEOMETRY.json").read_text())
        if sha(geometry_manifest)!=geometry_receipt["manifestSHA256"]:
            raise ValueError("GraphCast geometry manifest differs from its tested revision")
        for case in json.loads(geometry_manifest.read_text())["cases"]:
            for file,field in (("input.json","inputSHA256"),("oracle.npz","oracleSHA256")):
                name=case["name"]
                add(art/"graphcast-geometry-2"/name/file,f"controls/GraphCastNet/topology/{name}/{file}",
                    "regression-fixture","https://github.com/NVIDIA/physicsnemo",UPSTREAM,APACHE,case[field])
        volume=json.loads((proof/"SRRESNET_WELL.json").read_text())
        residual=json.loads((proof/"PIX2PIX_WELL.json").read_text())
        add(art/"pix2pix-well/seeded-model.safetensors","controls/Pix2Pix/well/seeded-model.safetensors",
            "initialized-architecture-control","https://github.com/NVIDIA/physicsnemo",UPSTREAM,APACHE,residual["stateSHA256"])
        well=volume["source"]
        add(art/"srresnet-well/seeded-model.safetensors","controls/SRResNet/well/seeded-model.safetensors",
            "initialized-architecture-control","https://github.com/NVIDIA/physicsnemo",UPSTREAM,APACHE,volume["stateSHA256"])
        for entry in well["cases"]:
            name=entry["file"]
            add(art/"srresnet-well"/name,"controls/SRResNet/well/"+name,"derived-test-volume",
                "https://huggingface.co/datasets/"+well["repository"],well["revision"],"CC-BY-4.0",entry["sha256"])
        sr_manifest=json.loads((ROOT/"Fixtures/SRResNet/manifest.json").read_text())
        for shuffle in sr_manifest["shuffles"]:
            for key in ("input","output"):
                name=shuffle[key]
                add(art/"srresnet-controls-2"/name,"controls/SRResNet/shuffle/"+name,"index-order-fixture",
                    "https://github.com/NVIDIA/physicsnemo",UPSTREAM,APACHE,shuffle[key+"SHA256"])
        recurrent=json.loads((proof/"CONVRNN_GRAYSCOTT.json").read_text())
        graph_root=art/"convrnn-grayscott"
        for case in recurrent["source"]["cases"]:
            name=case["file"]
            add(graph_root/name,"controls/ConvRNN/grayscott/"+name,"derived-test-volume",
                recurrent["source"]["url"],recurrent["source"]["archiveSHA256"],"CC-BY-4.0",case["sha256"])
        for model in recurrent["runs"]:
            name=model["stateFile"]
            kind="converted-regression-checkpoint" if "file" in model["weights"] else "initialized-architecture-control"
            add(graph_root/"models"/name,"controls/ConvRNN/grayscott/models/"+name,kind,
                "https://github.com/NVIDIA/physicsnemo",UPSTREAM,APACHE,model["stateSHA256"])
        # Only checked-in measurement files are eligible for staging.
        reports=subprocess.check_output(["git","-C",ROOT,"ls-tree","-r","--name-only",revision,"Docs/Compatibility"],text=True).splitlines()
        for rel in reports:
            p=ROOT/rel
            if p.suffix in (".json",".csv"):
                own(p,"results/"+p.name,"validation")
        external={"MeshGraphNet":{"status":"upstream terms for republishing the converted trained weights unconfirmed",
                    "model":"https://catalog.ngc.nvidia.com/orgs/nvidia/teams/modulus/models/modulus_ns_meshgraphnet",
                    "archiveSHA256":json.loads((proof/"MESHGRAPH_CYLINDER.json").read_text())["checkpointSHA256"],
                    "convertedSHA256":sha(art/"vortex-mgn/model.safetensors"),
                    "recipe":"Tools/meshgraph_reference.py convert-ngc ngc.zip model.safetensors"},
                  "previewCatalog":{"source":"https://huggingface.co/alexpospekhov/coreml-physicsnemo",
                                    "revision":"5d8b3ad4f2af18e46a4dc46221eeb56ba2516e7b",
                                    "inventory":"Docs/PHYSICSNEMO_APPLE_COVERAGE.json"}}
        trained=json.loads((proof/"PIX2PIX_FACADES.json").read_text())
        external["Pix2PixUnet"]={"status":"publisher-hosted trained generator and paired test archive",
            "model":trained["modelURL"],"checkpointSHA256":trained["checkpointSHA256"],
            "data":trained["archiveURL"],"datasetSHA256":trained["datasetSHA256"],
            "testedConvertedSHA256":trained["convertedSHA256"],"config":"controls/Pix2Pix/facades-config.json",
            "recipe":"Tools/pix2pix_reference.py convert facades_label2photo.pth "+trained["checkpointSHA256"]+
                     " generator.safetensors --netg-config controls/Pix2Pix/facades-config.json"}
        f=Path(scratch)/"external-weights.json";f.write_text(json.dumps(external,indent=2)+"\n")
        own(f,"external-weights.json","retrieval-recipes")
        rows.sort(key=lambda row:row["path"])
        index=work/"artifacts.jsonl";index.write_text("".join(json.dumps(row,sort_keys=True)+"\n" for row in rows))
        release=dict(repoType="dataset",stage="local candidate",sourceRevision=revision,indexSHA256=sha(index),
                     fileCount=len(rows),payloadBytes=sum(row["bytes"] for row in rows))
        (work/"release.json").write_text(json.dumps(release,indent=2)+"\n")
        subprocess.run(["python3",work/"verify.py"],check=True)
        work.rename(out)
    return release


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("artifacts",type=Path);p.add_argument("output",type=Path)
    a=p.parse_args();print(json.dumps(stage(a.artifacts.resolve(),a.output.resolve()),indent=2))
