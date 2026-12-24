"""Six buffered geographic folds, with paired errors on repeated masks."""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from terrain import SIZE, SPLITS, tiles
from train import batch, evaluate, tile_error, train

BANDS = 6
MASK_SEEDS = (201, 202, 203, 204, 205)


def split(test):
    """Reserve both neighbors (cyclic at edges) to separate training and test."""
    return {
        "test": [test],
        "validation": [(test + 1) % BANDS],
        "buffer": [(test - 1) % BANDS],
        "train": [(test + k) % BANDS for k in (2, 3, 4)],
    }


def regions(parts):
    """Undo the original tile partition before slicing two-column bands."""
    blocks = [parts[name].reshape(10, end - start, 1, SIZE, SIZE)
              for name, (start, end) in SPLITS.items()]
    grid = torch.cat(blocks, dim=1)
    return [block.reshape(-1, 1, SIZE, SIZE) for block in grid.chunk(BANDS, dim=1)]


def paired_errors(model, region, strips):
    # Reduce masks within a tile before comparing tiles. Each seed uses
    # the same positions across folds to avoid confounding mask and geography.
    rows = []
    for seed in MASK_SEEDS:
        data = batch(region, seed, strips)
        y, mask, _, baseline, _ = data
        pred, _ = evaluate(model, data)
        rows.append([tile_error(a, y, mask) for a in (baseline, pred)])
    return np.mean(rows, axis=0)


def records(epochs):
    bands = regions(tiles())
    for test in range(BANDS):
        ids = split(test)
        parts = {role: torch.cat([bands[i] for i in indices])
                 for role, indices in ids.items()}
        torch.manual_seed(42)
        model, _, epoch = train(parts, epochs)
        for kind in ("holes", "strips"):
            baseline, net = paired_errors(model, parts["test"], kind == "strips")
            for i, (a, b) in enumerate(zip(baseline, net)):
                yield dict(band=test, row=i // 2, column=2 * test + i % 2,
                           geometry=kind, selected_epoch=epoch,
                           harmonic_m=round(a, 5), network_m=round(b, 5))


def summary(rows):
    lines = ["# Buffered spatial cross-validation", "",
             "Each number is a mean absolute error in metres. Each tile counts once per geometry.",
             "", "| Test columns | Gap | Harmonic | Network | Network wins |",
             "|---|---|---:|---:|---:|"]
    for band in [*range(BANDS), None]:
        for kind in ("holes", "strips"):
            group = [r for r in rows if r["geometry"] == kind
                     and (band is None or r["band"] == band)]
            label = "All" if band is None else f"{band * 2}–{band * 2 + 1}"
            a, b = np.array([(r["harmonic_m"], r["network_m"]) for r in group]).T
            lines.append(f"| {label} | {kind} | {a.mean():.2f} | {b.mean():.2f} "
                         f"| {(b < a).sum()}/{len(a)} |")
    lines.extend(["", "## Largest regressions", ""])
    for kind in ("holes", "strips"):
        worst = max((r for r in rows if r["geometry"] == kind),
                    key=lambda r: r["network_m"] - r["harmonic_m"])
        lines.append(f"- {kind.capitalize()} at row {worst['row']}, column {worst['column']} "
                     f"had harmonic MAE {worst['harmonic_m']:.2f} m "
                     f"and network MAE {worst['network_m']:.2f} m.")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results"))
    options = parser.parse_args()
    torch.set_num_threads(3)
    results = list(records(45))
    options.output.mkdir(parents=True, exist_ok=True)
    with (options.output / "tiles.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    report = summary(results)
    (options.output / "README.md").write_text(report, encoding="utf-8")
    print(report)
