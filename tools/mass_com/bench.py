"""Select the fixture from geometry alone. All masses in kg, lengths in m."""

import json
import math
import os
from pathlib import Path
from typing import NamedTuple


class Bench(NamedTuple):
    edge: float
    board: float
    standard: float
    initial_range: float  # gross rating per support


BENCHES = (
    Bench(0.06, 0.010, 0.003, 0.05),
    Bench(0.46, 0.45, 0.2, 5),
    Bench(1.2, 4.0, 2, 50),
    Bench(2.5, 12.0, 5, 250),
    Bench(5.0, 60, 25, 2500),
)
RANGES = (0.05, 5, 50, 250, 2500, 25000, 100000)


def choose(size, micro=False):
    if (
        not isinstance(size, (list, tuple))
        or len(size) != 3
        or not all(math.isfinite(x) and x >= 0 for x in size)
        or not max(size)
    ):
        raise ValueError("missing or invalid bbox_size")
    longest = max(size)
    if micro:
        if longest > BENCHES[0].edge:
            raise ValueError("oversize for --micro")
        return BENCHES[0]
    for bench in BENCHES:
        if longest <= 0.90 * bench.edge:
            return bench
    # Special order fixtures for architectural meshes, one isolated scene.
    # Double the footprint until the same 10% allowance is met.
    level = math.ceil(math.log2(longest / 4.5))
    if level > 5:
        raise ValueError("beyond 160 m platform")
    factor = 2**level
    return Bench(
        5.0 * factor, 60.0 * factor, 25.0 * factor, 2500 if factor <= 4 else 25000
    )


def plan(keys, micro=False):
    root = (
        Path(os.environ.get("OMNIGIBSON_DATA_PATH", Path(__file__).resolve().parents[2] / "BEHAVIOR-1K/datasets"))
        / "behavior-1k-assets/objects"
    )
    groups, rejected = {}, {}
    for k in keys:
        cat, model = k.rsplit("-", 1)
        try:
            size = json.loads((root / cat / model / "misc/metadata.json").read_text())[
                "bbox_size"
            ]
            spec = choose(size, micro)
        except (OSError, TypeError, KeyError, ValueError) as e:
            rejected[k] = str(e)
            continue
        groups.setdefault(spec, {})[k] = size
    return groups, rejected


def read_range(samples, gravity, dt, initial, sensor_type):
    """Virtual range front-end. Never rescale the raw N used in force balance.

    Replay each gain through the original 5000 g meter. Check both the
    five-second mean and the meter's filtered readings over the same window.
    """
    import numpy as np

    n = round(5 / dt)
    window = samples[-n:]
    mean_peak = float(np.max(np.mean(window, axis=0)) / gravity)
    for limit in RANGES:
        if limit < initial or mean_peak > limit:
            continue
        gain = 5000 / (limit * 1000)
        peak = 0.0
        for data in samples[-n - round(0.5 / dt) :].T:
            sensor = sensor_type(dt, gravity)
            for j, value in enumerate(data):
                sensor.sample(float(value) * gain)
                if j >= len(data) - n:
                    peak = max(peak, sensor.gross_weight_g / (1000 * gain))
            if peak > limit:
                break
        if peak <= limit:
            return dict(
                range_kg=limit, gain=gain, filtered_peak_kg=peak, mean_peak_kg=mean_peak
            )
    raise ValueError("overload")
