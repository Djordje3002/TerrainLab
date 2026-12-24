# When does a learned correction help?

The published checkpoint was selected on one validation region. This second experiment rotates the test region so the comparison covers the whole crop. The checkpoint and the interactive viewer remain unchanged.

## Protocol

1. Reconstruct the 10 × 12 grid of tiles from the original split. Each pair of columns makes a band. A fold holds out one entire band for testing.
2. Use the next band for validation and exclude the previous band as a buffer. Indices wrap at the edges. No training tile touches a test tile. Each fold has 60 training, 20 validation, 20 unused and 20 test tiles. Adjacent validation tiles can still resemble the test geography.
3. Initialize a fresh network with seed 42. Train for 45 epochs using the original optimizer and loss. Keep the epoch with the lowest validation MAE. No test masks enter selection.
4. For every test tile, generate five irregular holes and five wide strips using seeds 201 through 205. Use exactly the same mask and observed elevations for both methods. The harmonic solver supplies the network’s starting estimate.
5. Compute mean absolute error (MAE) over missing cells for each example. Average across the five masks within each tile, then across tiles. A win requires strictly lower tile MAE for the network. Each row of the [paired results](results/tiles.csv) is one tile and one geometry. Row and column indices start at zero.

## Reading the results

[Open the comparison](results/README.md) for the six folds, aggregate scores and the largest regression under each gap type. A lower overall average can coexist with sites where a simple interpolator performs better.

This is a retrospective robustness check. Some terrain was used when developing the original architecture. Folds share training areas, neighboring tiles are spatially correlated, and repeated masks share the same ground truth. The 1,200 masked examples represent 120 distinct tiles from one survey. They cannot establish performance in a different region. The original calibration radius belongs to the original checkpoint only.

## Reproduce

Run from the repository root after installing the dependencies in the [setup guide](README.md).

```bash
python spatial_cv.py --output /tmp/terrain-cv
python -m unittest -v
```

The first command writes a fresh CSV and Markdown table without overwriting the checkpoint. Hardware and numerical libraries can affect training. The second command checks the committed table against the CSV, the spatial partitions, a short training pass and the original checkpoint’s pooled scores. CI skips the full six-model training run.
