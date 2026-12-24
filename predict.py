"""Fill NaN gaps in an unseen 32 by 32 NumPy elevation tile in metres."""
import argparse
from pathlib import Path
import numpy as np
import torch
from terrain import Repair, prepare, SIZE


DEFAULT_CHECKPOINT = Path(__file__).with_name("repair.pt")


def load_model(checkpoint=DEFAULT_CHECKPOINT):
    net = Repair()
    weights = torch.load(checkpoint, weights_only=True, map_location="cpu")
    net.load_state_dict(weights)
    return net.eval()


@torch.inference_mode()
def predict(array, checkpoint=DEFAULT_CHECKPOINT):
    array = np.asarray(array)
    if array.shape != (SIZE, SIZE) or array.dtype.kind not in "iuf":
        raise ValueError("Expected a 32 by 32 tile of real elevations")
    with np.errstate(over="ignore"):
        tile = torch.from_numpy(array.astype(np.float32))[None, None]
    if tile.isinf().any():
        raise ValueError("Elevations must fit in finite float32 values or be NaN")
    x, base, _ = prepare(tile, tile.isnan())
    result = load_model(checkpoint)(x, base)[0, 0]
    if not result.isfinite().all():
        raise ValueError("Prediction overflowed. Check the elevation scale.")
    return result.numpy()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    args = parser.parse_args()
    np.save(args.output, predict(np.load(args.input, allow_pickle=False)))
