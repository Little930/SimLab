"""Batched mount drift, tilt and axis tests for 42 traces. Same SI checks as identify.quality."""

import numpy as np


def evaluate(traces, lengths):
    import torch

    # Keep all time samples of a given pose, split poses to limit temporary memory.
    rows = {}
    for start in range(1, len(lengths), 6):
        end = min(start + 6, len(lengths))
        n = max(lengths[start:end])
        x = torch.as_tensor(
            traces[:n, start:end, :14].copy(), device="cuda", dtype=torch.float64
        )
        mask = torch.arange(n, device="cuda")[:, None] < torch.tensor(
            lengths[start:end], device="cuda"
        )

        def matrix(q):
            q = torch.nn.functional.normalize(q, dim=-1)
            a, b, c, w = q.unbind(-1)
            return torch.stack(
                (
                    1 - 2 * (b * b + c * c),
                    2 * (a * b - c * w),
                    2 * (a * c + b * w),
                    2 * (a * b + c * w),
                    1 - 2 * (a * a + c * c),
                    2 * (b * c - a * w),
                    2 * (a * c - b * w),
                    2 * (b * c + a * w),
                    1 - 2 * (a * a + b * b),
                ),
                -1,
            ).reshape(*q.shape[:-1], 3, 3)

        def peak(z):
            return z.masked_fill(~mask, 0).amax(0)

        def spread(z):
            return peak(torch.linalg.vector_norm(z - z[0], dim=-1))

        def degrees(z):
            return torch.rad2deg(2 * torch.asin(z.clamp(0, 1)))

        U, V = matrix(x[..., 3:7]), matrix(x[..., 10:14])
        rot = U.transpose(-2, -1)
        rel = rot @ V
        pos = (rot @ (x[..., 7:10] - x[..., :3]).unsqueeze(-1)).squeeze(-1)
        axis = V[..., 2, :]
        # Frobenius distance of rotation matrices equals sqrt(8) sin(angle/2).
        vals = torch.stack(
            [
                degrees(spread(axis) / 2),
                1000 * spread(pos),
                degrees(spread(rel.flatten(-2)) / np.sqrt(8)),
                torch.rad2deg(torch.acos(peak_abs_min(U[..., 2, 2], mask))),
            ],
            -1,
        )
        for i, (a, b) in enumerate(
            zip(axis[0].cpu().numpy(), vals.cpu().numpy()), start
        ):
            rows[i] = dict(
                n=a, axis_deg=b[0], position_mm=b[1], relative_deg=b[2], tilt_deg=b[3]
            )
    return rows


def peak_abs_min(x, mask):
    return x.masked_fill(~mask, 1).amin(0).clamp(-1, 1)
