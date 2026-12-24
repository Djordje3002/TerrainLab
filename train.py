"""Reproduce a complete experiment on CPU and export an offline viewer dataset."""
import argparse
import copy
import json
import numpy as np
import torch
from terrain import Repair, tiles, corrupt, prepare, scores, objective


def batch(y, seed, shift=False):
    mask = corrupt(y, seed, shift)
    return (y, mask, *prepare(y, mask))


@torch.no_grad()
def evaluate(model, data):
    y, mask, x, field, mean = data
    pred = model(x, field)
    return pred, {k: scores(v, y, mask) for k, v in
                  [('mean', mean.expand_as(y)), ('harmonic', field), ('network', pred)]}


def train(parts, epochs):
    val = batch(parts['validation'].repeat(3, 1, 1, 1), 77)
    model = Repair()
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    best, history = float('inf'), []
    for epoch in range(epochs):
        model.train()
        y = parts['train'].repeat(5, 1, 1, 1)
        y = y[torch.randperm(len(y))]
        y = torch.cat([a.rot90((epoch+i)%4, (2, 3)) for i, a in enumerate(y.chunk(4))])
        if epoch % 2:
            y = y.flip(3)
        y, m, x, base, _ = batch(y, epoch)
        for idx in torch.arange(len(y)).split(25):
            opt.zero_grad()
            loss = objective(model(x[idx], base[idx]), y[idx], m[idx])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            opt.step()
        schedule.step()
        model.eval()
        _, result = evaluate(model, val)
        error = result['network']['mae']
        history.append(round(error, 4))
        if error < best:
            state, best, selected = copy.deepcopy(model.state_dict()), error, epoch+1
        if epoch % 5 == 0:
            print(epoch+1, result, flush=True)
    model.load_state_dict(state)
    return model, history, selected


def tile_error(pred, y, mask):
    return np.array([float((p-t).abs()[m].mean()) for p, t, m in zip(pred, y, mask)])


def run(epochs=45):
    torch.set_num_threads(3)
    torch.manual_seed(42)
    parts = tiles()
    model, history, selected = train(parts, epochs)
    torch.save(model.state_dict(), 'repair.pt')
    cal = batch(parts['calibration'], 84)
    pred, _ = evaluate(model, cal)
    radius = float((pred-cal[0]).abs()[cal[1]].quantile(.9))
    report = dict(epochs=epochs, selected=selected, validation_mae=history,
                  radius_m=radius, tile_counts={k: len(v) for k, v in parts.items()})
    examples = []
    for tag in ('holes', 'strips'):
        test = batch(parts['test'], 97, tag == 'strips')
        y, m, x, base, _ = test
        pred, metrics = evaluate(model, test)
        delta = tile_error(pred, y, m)-tile_error(base, y, m)
        boots = np.random.default_rng(82).choice(delta, (3000, len(delta))).mean(1)
        metrics.update(coverage=float(((pred-y).abs()[m] <= radius).float().mean()),
                       paired_mae_delta=float(delta.mean()),
                       bootstrap_95=np.quantile(boots, [.025, .975]).tolist())
        report[tag] = metrics
        for i in range(len(y)):
            examples.append(dict(kind=tag, tile=i, **{
                key: arr[i].reshape(-1).round().int().tolist()
                for key, arr in dict(truth=y, mask=m.float(), harmonic=base, network=pred).items()}))
    print(report)
    with open('metrics.json', 'w') as f:
        json.dump(report, f, indent=2)
    with open('experiment.js', 'w') as f:
        f.write('const experiment = '+json.dumps(dict(metrics=report, cases=examples),
                                                   separators=(',', ':'))+';\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=45)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('epochs must be positive')
    run(args.epochs)
