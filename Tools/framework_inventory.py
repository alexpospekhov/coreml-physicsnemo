"""Build or check the PhysicsNeMo 2.1.1 Swift compatibility ledger using only stdlib."""
import argparse
import ast
import csv
import difflib
import io
import json
import re
import subprocess
import tomllib
from importlib.util import resolve_name
from itertools import islice
from pathlib import Path

REVISION = "7e08f49f0af9af547f5834abbdcb7c486e2a4f32"
DEST = Path(__file__).resolve().parents[1] / "Docs/Compatibility"
OWNERS = {
    "core": 1490, "optim": 1490, "datapipes": 1491, "mesh": 1491, "metrics": 1491,
    "sym": 1492, "nn": 1493, "models": 1493, "experimental": 1494, "diffusion": 1494,
    "active_learning": 1494, "distributed": 1495, "domain_parallel": 1495,
    "deploy": 1496, "utils": 1497, "compat": 1497,
}
FUNCTION = (ast.FunctionDef, ast.AsyncFunctionDef)
COLUMNS = ("id", "kind", "scope", "source", "alias_target", "inputs", "output",
           "operator_hints", "precision_hints", "work_package", "swift_status")
TOKENS = re.compile(r"\b(cuda|warp|cupy|nccl|cpu|distributed|triton|float64|float32|float16|bfloat16)\b", re.I)
LAZY = {
    "physicsnemo.diffusion.noise_schedulers": {"DomainParallelNoiseScheduler": "physicsnemo.diffusion.noise_schedulers.domain_parallel.DomainParallelNoiseScheduler"},
    "physicsnemo.utils.memory": {"unified_gpu_memory": "physicsnemo.utils.memory._setup_unified_gpu_memory"},
}


def git(root, *args):
    return subprocess.check_output(["git", "-C", root, *args]).decode()


def module_name(path):
    return path.removesuffix(".py").replace("/", ".").removesuffix(".__init__")


def names_in_scope(nodes):
    """Traverse branches but never leak function locals or nested class names."""
    for node in nodes:
        yield node
        if isinstance(node, (ast.If, ast.Try, ast.With)):
            yield from names_in_scope(node.body)
            yield from names_in_scope(getattr(node, "orelse", []))
            yield from names_in_scope(getattr(node, "finalbody", []))
            for handler in getattr(node, "handlers", []):
                yield from names_in_scope(handler.body)


def table(columns, rows):
    buf = io.StringIO()
    writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return buf.getvalue()


def resolve_alias(symbol, rows):
    visited = set()
    while symbol in rows and rows[symbol][4] and symbol not in visited:
        visited.add(symbol)
        symbol = rows[symbol][4]
    return symbol


def generate(root):
    if git(root, "rev-parse", "HEAD").strip() != REVISION or git(root, "status", "--porcelain", "--untracked-files=no"):
        raise ValueError("Use a clean tracked checkout of " + REVISION)
    files = sorted(git(root, "ls-tree", "-r", "-z", "--name-only", "HEAD").strip("\0").split("\0"))
    registry = tomllib.loads((root / "pyproject.toml").read_text())["project"]["entry-points"]["physicsnemo.models"]
    if len(registry) != 32:
        raise ValueError("Expected 32 upstream registry entries")

    rows, references = {}, set()
    for path in files:
        if not path.startswith("physicsnemo/") or not path.endswith(".py"):
            continue
        mod = module_name(path)
        package = mod if path.endswith("/__init__.py") else mod.rpartition(".")[0]
        src = (root / path).read_text()
        lines = src.splitlines()
        tree = ast.parse(src)
        parts = mod.split(".")
        owner = 1488 if "conftest" in parts else OWNERS[parts[1]] if len(parts) > 1 else 1490
        scope = "experimental" if "experimental" in parts else "regular"
        private = any(part.startswith("_") or part == "conftest" for part in parts)

        def add(symbol, kind, node=None, alias="", args="", result=""):
            line = getattr(node, "lineno", 1)
            body = "\n".join(lines[line-1:getattr(node, "end_lineno", len(lines))])
            hints = {x.lower() for x in TOKENS.findall(body)}
            precision = {x for x in hints if "float" in x}
            rows[symbol] = (symbol, kind, "internal" if private else scope, f"{path}:{line}",
                            alias, args, result, ",".join(sorted(hints-precision)),
                            ",".join(sorted(precision)), f"milestone-{owner}", "unmapped")

        add("module:"+mod, "module")
        if private:
            continue
        exports = set()
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in node.targets):
                exports.update(ast.literal_eval(node.value))
        for node in names_in_scope(tree.body):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if not isinstance(target, ast.Name):
                        continue
                    key = target.id
                    if key in ("COMPAT_MAP", "OBJECT_COMPAT_MAP") and mod == "physicsnemo.compat":
                        for old, new in ast.literal_eval(node.value).items():
                            add("compat:" + old, "v1-alias", node, new)
                    if key == "__DEPRECATED_NAMES" and mod == "physicsnemo.models.dit":
                        for name in sorted(ast.literal_eval(node.value)):
                            add(mod+"."+name, "deprecated-alias", node, "physicsnemo.nn."+name)
                    if not key.startswith("_"):
                        add(mod+"."+key, "binding", node, args="", result=ast.unparse(node.value) if isinstance(node.value, (ast.Name, ast.Attribute)) else "")
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and not node.target.id.startswith("_"):
                add(mod+"."+node.target.id, "binding", node, result=ast.unparse(node.annotation))
            if isinstance(node, ast.ImportFrom):
                target = resolve_name("."*node.level + (node.module or ""), package) if node.level else node.module
                for a in node.names:
                    name = a.asname or a.name
                    if name == "*":
                        raise ValueError(f"Review wildcard export in {path}")
                    if not name.startswith("_") and (name in exports or (target or "").startswith("physicsnemo")):
                        kind = "re-export" if path.endswith("/__init__.py") or name in exports else "import-binding"
                        add(mod+"."+name, kind, node, target+"."+a.name)
            if not isinstance(node, (*FUNCTION, ast.ClassDef)) or node.name.startswith("_"):
                continue
            key = mod+"."+node.name
            if isinstance(node, ast.ClassDef):
                add(key, "class", node)
                for member in names_in_scope(node.body):
                    if isinstance(member, FUNCTION) and (not member.name.startswith("_") or member.name in ("__init__", "__call__", "__getitem__", "__iter__", "__len__", "__next__")):
                        add(key+"."+member.name, "method", member, args=ast.unparse(member.args),
                            result=ast.unparse(member.returns) if member.returns else "")
                    elif isinstance(member, ast.AnnAssign) and isinstance(member.target, ast.Name) and not member.target.id.startswith("_"):
                        add(key+"."+member.target.id, "field", member, result=ast.unparse(member.annotation))
            else:
                add(key, "function", node, args=ast.unparse(node.args), result=ast.unparse(node.returns) if node.returns else "")
        for name, target in LAZY.get(mod, {}).items():
            add(mod+"."+name, "lazy-export", alias=target)
        for name in sorted(exports):
            if mod+"."+name not in rows:
                add(mod+"."+name, "explicit-export")

    for name, target in registry.items():
        alias = target.replace(":", ".")
        if alias not in rows:
            raise ValueError("Missing entry point target: " + alias)
        rows["registry:"+name] = ("registry:"+name,"entry-point","regular","pyproject.toml",alias,"","","","","v2.0","unmapped")

    for path in files:
        if path.startswith("examples/"):
            kind = "asset"
            if path.endswith((".py", ".sh", ".ipynb")):
                kind = "example-code"
            elif Path(path).name.lower().startswith("readme"):
                kind = "example-guide"
            key = "example:"+path
            rows[key] = (key,kind,"examples",path,"","","","","","v2.0","unmapped")
        if path.startswith("test/") and path.endswith(".py"):
            for node in ast.walk(ast.parse((root/path).read_text())):
                if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("physicsnemo"):
                    for a in node.names:
                        references.add((node.module+"."+a.name,path))
                if isinstance(node, ast.Import):
                    for a in node.names:
                        if a.name.startswith("physicsnemo"):
                            references.add((a.name,path))
        if path.startswith("docs/api/") and path.endswith(".rst"):
            for symbol in re.findall(r"^\s*\.\. auto(?:module|class|function|method|attribute|data)::\s+(physicsnemo[\w.]*)", (root/path).read_text(),re.M):
                references.add((symbol,path))
    known = {k.removeprefix("module:") for k in rows}
    missing_docs = {s for s, path in references if path.startswith("docs/") and s not in known}
    if missing_docs:
        raise ValueError(f"Undisposed documentation targets: {sorted(missing_docs)}")
    catalog = json.loads((DEST.parent / "PHYSICSNEMO_APPLE_COVERAGE.json").read_text())
    swift = []
    trained_classes = {
        "Transolver": "physicsnemo.models.transolver.Transolver",
        "GeoTransolver": "physicsnemo.experimental.models.geotransolver.GeoTransolver",
        "FourCastNet": "physicsnemo.models.afno.AFNO",
        "DoMINO": "physicsnemo.models.domino.DoMINO",
        "FIGConvUNet": "physicsnemo.models.figconvnet.FIGConvUNet",
    }
    for pkg in catalog["packages"]:
        name = pkg["name"]
        symbol = trained_classes.get(name, "")
        if symbol:
            assert symbol in rows
        if not (DEST.parents[1] / pkg["swift"]).is_file():
            raise ValueError(f"Missing Swift wrapper: {pkg['swift']}")
        group = "external-earth2" if name == "FourCastNet" or not symbol else rows[symbol][2]
        swift.append((name, group, symbol, pkg["swift"], pkg["previewPackage"],
                      json.dumps(pkg["inputs"],sort_keys=True), json.dumps(pkg["outputs"],sort_keys=True),
                      pkg.get("checkpointSHA256","unverified"), "inference-preview",
                      "Docs/PHYSICSNEMO_APPLE_COVERAGE.json"))
    # Do not count an inference wrapper as API compatibility for a trainable class.
    wrapper_targets = {resolve_alias(row[2], rows): row[3] for row in swift if row[2]}
    with (DEST/"qualified.tsv").open() as f:
        qualified = {r["symbol"]: r for r in csv.DictReader(f,delimiter="\t")}
    for symbol, entry in qualified.items():
        if symbol not in rows or not (DEST/entry["receipt"]).is_file() or not (DEST.parents[1]/entry["swift_target"]).is_file():
            raise ValueError("Missing upstream symbol, Swift implementation or receipt: "+symbol)
    mapped = []
    for key, row in sorted(rows.items()):
        symbol = resolve_alias(key, rows)
        wrapper = wrapper_targets.get(symbol, "")
        status = "inference-only" if wrapper else row[-1]
        if symbol in qualified:
            entry = qualified[symbol]
            wrapper = entry["swift_target"]
            status = "verified-config:"+entry["issue"]
        mapped.append((*row[:-1], status, wrapper))
    references = {(symbol, resolve_alias(symbol, rows), path) for symbol,path in references}
    return {
        "swift.tsv": table(("package","scope","related_symbol","swift_wrapper","package_path","inputs","outputs","upstream_weight_sha256","status","proof"),swift),
        "upstream.tsv": table((*COLUMNS,"swift_target"),mapped),
        "references.tsv": table(("symbol_or_module","resolved_symbol","upstream_test_or_docs"),sorted(references)),
    }


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("upstream",type=Path)
    parser.add_argument("--check",action="store_true")
    parser.add_argument("--output", type=Path, default=DEST)
    args=parser.parse_args()
    for name,content in generate(args.upstream).items():
        target=args.output/name
        if args.check:
            existing=target.read_text() if target.exists() else ""
            if existing != content:
                change=difflib.unified_diff(existing.splitlines(),content.splitlines(),n=0)
                raise SystemExit("Inventory differs: "+name+"\n"+"\n".join(islice(change,15)))
        else:
            target.write_text(content)
        print(name,len(content.splitlines())-1,"records")


if __name__=="__main__":
    main()
