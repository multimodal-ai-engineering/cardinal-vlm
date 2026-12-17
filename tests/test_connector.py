"""Pixel shuffle must put each 2x2 patch neighborhood into one token, in a known order."""

import torch

from model.connector import Connector, pixel_shuffle


def test_pixel_shuffle_places_2x2_blocks():
    # Feature vector of patch (row, col) on the 14 x 14 grid = [row, col].
    rows, cols = torch.meshgrid(torch.arange(14), torch.arange(14), indexing="ij")
    grid = torch.stack([rows, cols], dim=-1).reshape(1, 196, 2).float()  # (1, 196, 2)

    out = pixel_shuffle(grid, 2)  # (1, 49, 8)
    assert out.shape == (1, 49, 8)

    for r in range(7):
        for c in range(7):
            token = out[0, r * 7 + c].reshape(4, 2)  # four (row, col) pairs
            expected = torch.tensor(
                [[2 * r, 2 * c], [2 * r, 2 * c + 1], [2 * r + 1, 2 * c], [2 * r + 1, 2 * c + 1]]
            ).float()
            assert torch.equal(token, expected), (r, c, token)


def test_pixel_shuffle_example_token():
    # Token 8 is block (1, 1): patches 30, 31, 44, 45 of the row-major 14 x 14 grid.
    x = torch.arange(196).float().reshape(1, 196, 1)
    assert pixel_shuffle(x)[0, 8].tolist() == [30, 31, 44, 45]


def test_connector_shapes():
    out = Connector(768, 960)(torch.randn(2, 196, 768))
    assert out.shape == (2, 49, 960)
