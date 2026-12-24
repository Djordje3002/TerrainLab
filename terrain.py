"""Spatially held-out DEM reconstruction. All tensors are NCHW."""
from pathlib import Path
import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

SIZE = 32
SCALE = 70.
SPLITS = {'train': (0, 6), 'validation': (6, 8), 'calibration': (8, 10), 'test': (10, 12)}


def tiles():
    from matplotlib import get_data_path
    path = Path(get_data_path()) / 'sample_data/jacksboro_fault_dem.npz'
    with np.load(path) as data:
        dem = data['elevation'].astype('float32')[:320, :384]
    grid = dem.reshape(10, SIZE, 12, SIZE).transpose(0, 2, 1, 3)
    return {name: torch.from_numpy(grid[:, a:b].copy().reshape(-1, 1, SIZE, SIZE))
            for name, (a, b) in SPLITS.items()}


def corrupt(y, seed, shift=False):
    """One irregular hole, or a wider missing survey strip at test time."""
    rng = np.random.default_rng(seed)
    r, c = np.mgrid[:SIZE, :SIZE]
    masks = []
    for _ in y:
        if shift:
            hole = abs(c - rng.uniform(13, 19) - (r-16)*rng.uniform(-.3, .3)) < 6
        else:
            i, j = rng.integers(10, 22, 2)
            a, b = rng.uniform(4, 10, 2)
            hole = ((r-i)/a)**2 + ((c-j)/b)**2 < 1
            hole |= (abs(r-i-4) < 4) & (abs(c-j+3) < 5)
        masks.append(hole)
    return torch.tensor(np.stack(masks))[:, None]


def prepare(observed, hole, iterations=96):
    """Construct inputs using observed cells only. Missing values may be NaN."""
    known = observed.masked_fill(hole, 0)
    count = (~hole).sum((2, 3), keepdim=True)
    if (count == 0).any():
        raise ValueError('Need at least one observed pixel per tile')
    mean = known.sum((2, 3), keepdim=True) / count
    field = torch.where(hole, mean, known)
    for _ in range(iterations):
        z = F.pad(field, (1, 1, 1, 1), mode='replicate')
        avg = (z[:, :, :-2, 1:-1] + z[:, :, 2:, 1:-1] +
               z[:, :, 1:-1, :-2] + z[:, :, 1:-1, 2:]) * .25
        field = torch.where(hole, avg, known)
    return torch.cat(((field-mean)/SCALE, hole.float()), 1), field, mean


class Repair(nn.Module):
    """Learn a correction to the discrete harmonic extension."""
    def __init__(self, width=16):
        super().__init__()
        self.stem = nn.Conv2d(2, width, 3, padding=1)
        self.layers = nn.ModuleList(nn.Conv2d(width, width, 3, dilation=d, padding=d)
                                    for d in (1, 2, 4, 2, 1))
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, x, base):
        z = self.stem(x)
        for layer in self.layers:
            z = z + F.silu(layer(z))
        return base + SCALE * self.out(z) * x[:, 1:2]


def objective(pred, y, hole):
    diff = (pred-y)/SCALE
    pixel = diff.abs()[hole].mean()
    # Include a slope whenever at least one endpoint is missing.
    slope = 0
    for axis in (2, 3):
        length = hole.size(axis) - 1
        affected = hole.narrow(axis, 0, length) | hole.narrow(axis, 1, length)
        slope = slope + diff.diff(dim=axis).abs()[affected].mean()
    return pixel + .2*slope


def scores(pred, y, mask):
    err = (pred-y).abs()[mask]
    return dict(mae=err.mean().item(), rmse=err.square().mean().sqrt().item(),
                p95=err.quantile(.95).item())
