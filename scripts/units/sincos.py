"""2D sine-cosine position table: half the channels encode the row, half the column."""

import torch


def sincos_2d(grid: int, dim: int) -> torch.Tensor:
    def one_axis(pos: torch.Tensor, d: int) -> torch.Tensor:
        freqs = 1.0 / (10000 ** (torch.arange(0, d, 2).float() / d))
        angles = pos[:, None] * freqs[None]
        return torch.cat([angles.sin(), angles.cos()], dim=1)  # (N, d)

    rows, cols = torch.meshgrid(torch.arange(grid).float(), torch.arange(grid).float(), indexing="ij")
    return torch.cat([one_axis(rows.flatten(), dim // 2), one_axis(cols.flatten(), dim // 2)], dim=1)
