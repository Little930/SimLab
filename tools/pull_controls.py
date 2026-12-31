"""Flat sliders with specified coefficients. Keep distinct from target results."""

from pathlib import Path
import sys
from friction import measure


def main(root):
    for u, v in ((0.3, 0.3), (0.6, 0.4), (0.0, 0.0)):
        key = f"slider-{u}-{v}"
        out = root / key
        out.mkdir(parents=True)
        item = dict(id=key, com=[0, 0, 0], mass=0.2, size=[0.1, 0.1, 0.02])
        result = measure(None, item, out, control=(u, v))
        for d, row in result["directions"].items():
            onset, moving = row["static"]["mu"], row["dynamic"]["mu"]
            print(key, d, onset, moving)
            assert abs(moving - (v + 0.5) / 2) < 0.002
            if u == v:
                assert abs(onset - (u + 0.5) / 2) < 0.005


if __name__ == "__main__":
    main(Path(sys.argv[1]))
