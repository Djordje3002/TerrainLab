# TerrainLab

[![Model checks](https://github.com/Djordje3002/TerrainLab/actions/workflows/tests.yml/badge.svg)](https://github.com/Djordje3002/TerrainLab/actions/workflows/tests.yml)

[Spatial evaluation](evaluation.md) · [Results by region](results/README.md) · [Per-tile data](results/tiles.csv)

Reconstruct missing elevation cells with a small residual convolutional network. The model starts from a harmonic interpolation, learns a correction only inside the gap and preserves every observed cell. The experiment includes spatial holdouts, a wider-gap stress test and a separate calibration region.

![Error in metres on irregular holes](benchmark.svg)

## Does the improvement hold across the map?

Six fresh models each predict a different held-out region. The comparison covers **120 distinct tiles and 1,200 simulated gaps**, with five masks per tile for each shape. The error below is mean absolute error (MAE) in metres, weighted equally across tiles.

| Missing region | Harmonic | Network | Tiles with lower network error |
|---|---:|---:|---:|
| Irregular holes | 26.14 m | **21.26 m** | 96 of 120 |
| Wide strips | 34.52 m | **28.20 m** | 109 of 120 |

**Where it fails.** On irregular holes in columns 10–11, the network won on only 5 of 20 tiles. Interpolation averaged 18.06 m error against 18.87 m for the model. This band also appears in the original benchmark below. The two experiments change both training geography and mask sampling, so the cause of the reversal remains open.

[Inspect all six folds](results/README.md) or [reproduce the experiment](evaluation.md). These are repeated measurements on one survey. The original viewer and checkpoint below use a single split.

## Explore the result

Open **index.html** with **experiment.js** beside it. Drag the mesh to rotate it. Switch between the masked input, harmonic fill, network output, measured terrain and error map. The viewer contains all 40 test cases and rounds heights to metres. The aggregate metrics use full precision.

## Reproduce on CPU

Python 3.11 is a suitable environment. The measured run used Python 3.9 on Apple silicon. The dependencies include PyTorch. No GPU or separate dataset download is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest -v
python train.py
```

Training regenerates **repair.pt**, **metrics.json** and **experiment.js**. The included checkpoint uses validation epoch 36 of 45. Random seeds are fixed, but numerical results can vary across hardware. For a quick run, use `python train.py --epochs 2` in a separate copy to avoid overwriting the published checkpoint.

## Predict on a new tile

```bash
python -c "from terrain import tiles, corrupt; import numpy as np; y=tiles()['test'][:1]; np.save('gap.npy',y.masked_fill(corrupt(y,8),float('nan'))[0,0].numpy())"
python predict.py gap.npy restored.npy
```

Input is a 32 × 32 NumPy elevation array in metres. NaN marks unknown cells. At least one observed cell is required. Output is float32. The checkpoint loader requests tensor weights only.

## Experiment design

The [Matplotlib sample data](https://github.com/matplotlib/matplotlib/tree/v3.9.4/lib/matplotlib/mpl-data/sample_data) includes the Jacksboro fault digital elevation model, **jacksboro_fault_dem.npz**. The training script loads it directly from the installed package. The viewer contains derived test tiles. Elevations are measured data and the missing regions are simulated.

- Crop the first 320 × 384 cells and partition into non-overlapping 32 × 32 tiles. Consecutive column bands allocate 60 tiles for training and 20 each for validation, calibration and testing. Augment training tiles with rotations, flips and randomized holes.
- Mask before computing the tile mean or any model input. Initialize gaps with the observed mean and run 96 Jacobi steps with replicated boundaries.
- Feed the centered interpolant and binary mask into a 16-channel CNN. Five residual layers use dilation 1, 2, 4, 2, 1. Optimize masked L1 error plus a 0.2-weighted gradient loss with AdamW, gradient clipping and cosine learning-rate decay.
- Select the lowest validation MAE. Estimate a global error radius from the 90th percentile of absolute calibration residuals, then evaluate the frozen model on both gap geometries.

## Original checkpoint results

| Missing region | Mean fill MAE | Harmonic MAE | Network MAE | Network RMSE | Within ±46.78 m |
|---|---:|---:|---:|---:|---:|
| Irregular holes | 35.73 m | 18.87 m | **16.47 m** | 22.42 m | 94.7% |
| Wide strips | 37.36 m | 22.91 m | **20.47 m** | 28.87 m | 90.4% |

The network reduced pooled missing-cell MAE by 12.7% on irregular holes. Resampling **tiles** instead of individual pixels gives an equal-tile mean difference of −2.21 m with a 95% bootstrap interval of [−4.98, +0.38] m. That interval includes zero. On wide strips the corresponding interval is [−3.81, −1.03] m. [Full metrics](metrics.json) include the validation curve and tail errors.

This is one small geographic region. Neighboring tiles are correlated, the test geometries share terrain, and the calibration radius is empirical. It provides no formal coverage guarantee. Testing on an independent elevation survey would be the next step before applying the method elsewhere.
