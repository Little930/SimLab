"""One shard of single-body RoboTwin measurements, in the native sim interpreter."""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import time
import traceback
from fixture import targets, ROOT, save
from friction import measure as pull
from weigh import measure as weigh
from pendulum import measure as pendulum
import sapien as s


def prepare(out, mode):
    # Per-run, private view. Use the checked-in physics dataset, never edit shared assets.
    view = out / "workspace"
    view.mkdir()
    if mode == "eval":
        for name in ("script", "task_config", "description", "envs"):
            (view / name).symlink_to(ROOT / "evaluation" / name)
        (view / "assets").symlink_to(Path(os.environ["ROBOTWIN_PATH"]) / "assets")
        (view / "policy").mkdir()
        return
    for category in (ROOT / "dataset/objects").iterdir():
        if not (category / "collision").is_dir():
            continue
        dest = view / "assets/objects" / category.name
        dest.mkdir(parents=True)
        for f in category.iterdir():
            if f.name == "collision" or f.match("model_data*.json"):
                (dest / f.name).symlink_to(f)
        # create_actor validates visual paths, even when rendering is disabled.
        (dest / "visual").symlink_to(
            Path(os.environ["ROBOTWIN_PATH"])
            / "assets/objects"
            / category.name
            / "visual"
        )
    os.chdir(view)


def job(args, key, spec):
    start = time.time()
    out = args.out / key
    out.mkdir()
    stage = "mass"
    try:
        if args.mode in ("inertia", "friction"):
            stage = args.mode
            src = args.inputs / key
            if not src.is_dir():
                (src,) = args.inputs.glob("shard*/" + key)
            item = json.loads((src / "item.json").read_text())
            if item["id"] != key:
                raise ValueError("different asset")
        else:
            item = weigh(key, spec, out)
            save(out / "item.json", item)
        result = {"status": "ok"}
        if args.mode == "friction":
            result = pull(spec, item, out)
        elif args.mode != "mass_com":
            stage = "inertia"
            result = pendulum(spec, item, out, args.seconds, args.cuda)
        record = dict(
            id=key,
            stage=stage,
            status=result["status"],
            reason=result.get("reason"),
            tensor_pct=result.get("comparison", {}).get("tensor_pct"),
        )
    except Exception as e:
        (out / "error.txt").write_text(traceback.format_exc())
        record = dict(id=key, stage=stage, status="error", reason=str(e))
    record["seconds"] = round(time.time() - start, 2)
    save(out / "status.json", record)
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["mass_com", "inertia", "both", "friction", "eval"])
    ap.add_argument("--out", type=Path, required=True)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--ids", nargs="+")
    group.add_argument("--full", action="store_true")
    ap.add_argument("--inputs", type=Path)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument(
        "--cuda",
        action="store_true",
        help="batch the pose checks on the visible CUDA device",
    )
    ap.add_argument("--seconds", type=int, default=180)
    args = ap.parse_args()
    args.out = args.out.resolve()
    if args.mode == "eval":
        prepare(args.out, args.mode)
        return
    if args.mode in ("inertia", "friction"):
        if not args.inputs:
            ap.error("--inputs required")
        args.inputs = args.inputs.resolve(strict=True)
    if not 0 <= args.shard < args.shards or args.workers < 1 or args.seconds < 18:
        ap.error("invalid limits")
    all_specs = targets()
    ids = args.ids or (list(all_specs) if args.full else [])
    if not ids or len(set(ids)) != len(ids) or set(ids) - all_specs.keys():
        ap.error("use --full or valid unique --ids")
    ids = ids[args.shard :: args.shards]
    prepare(args.out, args.mode)
    save(
        args.out / "plan.json",
        dict(
            ids=ids,
            sapien=s.__version__,
            mode=args.mode,
            commit=os.environ.get("SIMLAB_COMMIT"),
            gpu=os.environ.get("CUDA_VISIBLE_DEVICES"),
            cuda=args.cuda,
            workers=args.workers,
            seconds=args.seconds,
            source=str(args.inputs),
        ),
    )
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        tasks = [pool.submit(job, args, k, all_specs[k]) for k in ids]
        results = []
        for task in concurrent.futures.as_completed(tasks):
            r = task.result()
            print(len(results) + 1, len(ids), r, flush=True)
            results.append(r)
    save(args.out / "complete.json", results)
    if any(r["status"] != "ok" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
