"""Generate encrypted USD overrides for the requested BEHAVIOR-1K objects only."""
import argparse
import json
import math
import os
from pathlib import Path

TARGET = 1e-10
CUTOFF = 1e-9
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("assets", nargs="*")
parser.add_argument("--file", action="append", type=Path, default=[])
args = parser.parse_args()
root = Path(os.environ["PATCH_DATA"]).resolve() / "behavior-1k-assets" / "objects"
out = Path(os.environ["PATCH_OUT"])
ids = list(args.assets)
for txt in args.file:
    for line in txt.read_text(encoding="utf-8-sig").splitlines():
        ids.extend(line.partition("#")[0].split())
if not ids:
    parser.error("Specify at least one category-model or a non-empty --file.")
sources = {}
for item in ids:
    key = item.rstrip("/")
    parts = key.split("/") if "/" in key else key.rsplit("-", 1)
    if len(parts) != 2 or any(not part or part in (".","..") for part in parts):
        parser.error(f"Expected category-model or category/model, got {item!r}")
    cat, model = parts
    rel = Path(cat, model, "usd", model + ".encrypted.usd")
    src = root / rel
    if not src.is_file() or not src.resolve().is_relative_to(root.resolve()):
        parser.error(f"Not a dataset model: {item}")
    sources[rel] = f"{cat}-{model}"

import omnigibson
from omnigibson.utils.asset_utils import decrypted, encrypt_file
from pxr import Gf, Usd, UsdPhysics

def patch(tmp):
    stage = Usd.Stage.Open(tmp)
    changes = {}
    for prim in stage.Traverse():
        if not prim.GetName().startswith("meta__") or not prim.HasAPI(UsdPhysics.MassAPI):
            continue
        attr = prim.GetAttribute("physics:diagonalInertia")
        if not attr or not attr.HasAuthoredValueOpinion() or attr.GetNumTimeSamples():
            continue
        v = attr.Get()
        if v is None or not all(math.isfinite(x) for x in v) or max(v) <= CUTOFF:
            continue
        changes[str(attr.GetPath())] = list(v)
        if not attr.Set(Gf.Vec3f(TARGET)):
            raise ValueError(f"Cannot set {attr.GetPath()}")
    if changes and not stage.GetRootLayer().Save():
        raise IOError("USD save failed")
    return changes

results = {}
with (out / "mounts").open("wb") as mounts:
    for rel, key in sources.items():
        src = root / rel
        dst = out / "objects" / rel
        with decrypted(str(src)) as tmp:
            changes = patch(tmp)
            if changes:
                dst.parent.mkdir(parents=True, exist_ok=True)
                encrypt_file(tmp, encrypted_filename=str(dst))
                for arg in ("--ro-bind", dst, src):
                    mounts.write(os.fsencode(arg) + b"\0")
        results[key] = changes
        print(f"{key}: {len(changes)} changed" if changes else f"{key}: skipped (no eligible auxiliary inertia)")
report = dict(target_kg_m2=TARGET, cutoff_kg_m2=CUTOFF, original_values=results)
(out / "report.json").write_text(json.dumps(report, indent=2) + "\n")
print(f"{len(sources)} models, {sum(map(bool, results.values()))} modified, {sum(map(len, results.values()))} links")
