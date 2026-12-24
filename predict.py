"""Fill NaN gaps in an unseen 32 by 32 NumPy elevation tile in metres."""
import argparse
from pathlib import Path
import numpy as np
import torch
from terrain import Repair, prepare, SIZE


@torch.no_grad()
def predict(array, checkpoint=Path(__file__).with_name('repair.pt')):
    if array.shape != (SIZE, SIZE) or np.isinf(array).any():
        raise ValueError('Expected one 32 by 32 tile with NaN gaps and no infinities')
    tile = torch.tensor(array, dtype=torch.float32)[None, None]
    x, base, _ = prepare(tile, tile.isnan())
    net = Repair()
    net.load_state_dict(torch.load(checkpoint, weights_only=True, map_location='cpu'))
    net.eval()
    return net(x, base)[0, 0].numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    args = parser.parse_args()
    np.save(args.output, predict(np.load(args.input, allow_pickle=False)))
