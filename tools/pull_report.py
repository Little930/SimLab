"""One CSV row per direction. A rejected phase has an empty coefficient."""

import csv
import json
from pathlib import Path
import sys


def rows(root):
    plan = json.loads((root / "plan.json").read_text())
    for key in plan["ids"]:
        obj = json.loads((root / key / "friction.json").read_text())
        assert key == obj["item"]["id"] and set(obj["directions"]) == {
            "+X",
            "-X",
            "+Y",
            "-Y",
        }
        pair = obj["reference_average"] or [None, None]
        mat = obj["material"][0] if len(obj["material"]) == 1 else [None, None]
        for direction, result in obj["directions"].items():
            a, b = result["static"], result["dynamic"]
            row = dict(
                id=key,
                direction=direction,
                body_s=mat[0],
                body_d=mat[1],
                plate_s=obj["plate"][0][0],
                plate_d=obj["plate"][0][1],
                reference_s=pair[0],
                reference_d=pair[1],
                onset=a.get("mu"),
                dynamic=b.get("mu"),
                critical_N=a.get("critical_N"),
                static_motion=a["motion"],
                static_reason=a.get("reason"),
                dynamic_motion=b["motion"],
                dynamic_reason=b.get("reason"),
                low=a["onset_bracket"][0],
                high=a["onset_bracket"][1],
                low_moves=a["low_moves"],
                high_moves=a["high_moves"],
                confirm=a["confirm"],
                confirm_deg=a["rotation_deg"],
                free_deg=b.get("rotation_deg"),
                release_m_s=b["release_m_s"],
                distance_mu=b.get("mu_distance"),
                fit_samples=b.get("samples"),
                rmse_m_s=b.get("rmse_m_s"),
                static_normal_ratio=a.get("normal_ratio"),
                dynamic_normal_ratio=b.get("normal_ratio"),
            )
            for name, ref in [("onset", pair[0]), ("dynamic", pair[1])]:
                v = row[name]
                row[name + "_error_pct"] = (
                    100 * abs(v / ref - 1) if v is not None and ref else None
                )
            yield row


if __name__ == "__main__":
    writer = None
    for arg in sys.argv[1:]:
        for row in rows(Path(arg)):
            if writer is None:
                writer = csv.DictWriter(
                    sys.stdout, fieldnames=list(row), lineterminator="\n"
                )
                writer.writeheader()
            writer.writerow(row)
