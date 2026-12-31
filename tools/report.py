"""Collate completed shards, reporting failures and rejected fits as separate rows."""

import csv
import json
from pathlib import Path
import sys


def read(p):
    return json.loads(p.read_text()) if p.is_file() else {}


def collect(d):
    s = read(d / "status.json")
    m = read(d / "mass.json")
    i = read(d / "inertia.json")
    row = dict(
        id=d.name,
        mass_status=m.get("status", "missing"),
        mass_g=m.get("mass_g"),
        reference_g=m.get("engine_g"),
        mass_error_pct=m.get("mass_pct"),
        method=m.get("mode"),
        com_error_mm=m.get("error_mm"),
        inertia_status=i.get("status", "missing"),
        tensor_error_pct=i.get("comparison", {}).get("tensor_pct"),
        heldout_max_pct=i.get("heldout_max_pct"),
        reason=s.get("reason") or m.get("reason"),
        failed_stations=i.get("failed"),
        quality=i.get("quality_backend"),
    )
    for k, src, name in [
        ("com", m, "com_mm"),
        ("engine_com", m, "engine_mm"),
        ("inertia", i, "I"),
        ("engine_inertia", i, "reference_inertia"),
    ]:
        data = src.get(name)
        if k.endswith("com"):
            for j, axis in enumerate("xyz"):
                row[k + "_" + axis + "_mm"] = data[j] if data is not None else None
        else:
            for a, b in ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)):
                row[k + "_" + "xyz"[a] + "xyz"[b] + "_kg_m2"] = (
                    data[a][b] if data is not None else None
                )
    return row


if __name__ == "__main__":
    w = None
    for path in sys.argv[1:]:
        root = Path(path)
        for key in read(root / "plan.json")["ids"]:
            row = collect(root / key)
            if w is None:
                w = csv.DictWriter(sys.stdout, fieldnames=row)
                w.writeheader()
            w.writerow(row)
