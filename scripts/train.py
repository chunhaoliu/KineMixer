"""Train KineMixer or one of its controls with the settings of the paper and evaluate it on the test windows.

    python scripts/train.py --data data --dataset trajair --horizon 30 --seed 42
    python scripts/train.py --data data --dataset trajair --horizon 30 --seed 42 --noise 20         # noisy histories
    python scripts/train.py ... --inputs position | velocity | relative+velocity                    # input ablation
    python scripts/train.py ... --model TSMixer [--d-model 256]

AdamW, learning rate 1e-3, weight decay 1e-4, batch 128, gradient norm clipped at 1, cosine decay over at most 30 epochs,
early stopping after 8 epochs, MSE on standardized coordinates, single precision. The checkpoint with the lowest validation
ADE is kept. GPU training is not bitwise deterministic: a retrained model agrees with the released one up to the seed spread.
"""
import argparse, json, random, time
from pathlib import Path

import numpy as np
import torch

from common import DATASETS, HORIZONS, ROOT
from kinemixer.data import Windows
from kinemixer.metrics import aircraft_errors, distance, per_aircraft, predict
from kinemixer.models import INPUTS, build


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "data")
    p.add_argument("--dataset", choices=DATASETS, required=True)
    p.add_argument("--horizon", type=int, choices=HORIZONS, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model", choices=["KineMixer", "TSMixer"], default="KineMixer")
    p.add_argument("--inputs", choices=INPUTS, default="relative")
    p.add_argument("--channels", type=int, default=32)
    p.add_argument("--d-model", type=int, default=128)
    p.add_argument("--layers", type=int, default=3)
    p.add_argument("--noise", type=float, default=0., help="half of the histories get N(0, s) noise with s ~ U(0, NOISE) metres")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--patience", type=int, default=8)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output", type=Path, default=ROOT / "runs")
    a = p.parse_args()

    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    random.seed(a.seed); np.random.seed(a.seed); torch.manual_seed(a.seed)
    settings = dict(d_model=a.d_model, layers=a.layers)
    if a.model == "KineMixer":
        settings.update(inputs=a.inputs, channels=a.channels)
    model = build(a.model, a.horizon, **settings).to(a.device)
    train, val, test = (Windows(a.data / a.dataset, s) for s in ("train", "val", "test"))
    if a.model == "KineMixer":
        model.set_scales(*train.channel_scales())
    name = "_".join([a.dataset, f"H{a.horizon}", a.model, *(f"{k}{v}" for k, v in settings.items()), f"noise{a.noise:g}", f"s{a.seed}"])
    out = a.output / name
    out.mkdir(parents=True, exist_ok=True)

    points = torch.from_numpy(train.standardize(np.asarray(train.positions, np.float64))).to(a.device)
    start, steps = torch.from_numpy(train.start).to(a.device), torch.arange(60 + a.horizon, device=a.device)
    scale = torch.tensor(train.scale, dtype=torch.float32, device=a.device)
    val_history, val_target = val.history(), val.target(a.horizon)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    order, noise = torch.Generator().manual_seed(a.seed), torch.Generator(a.device).manual_seed(a.seed)
    best, stale, log = float("inf"), 0, []
    print(f"{name}: {sum(q.numel() for q in model.parameters()):,} parameters, {len(train):,} training windows", flush=True)
    for epoch in range(1, a.epochs + 1):
        begin, total = time.perf_counter(), torch.zeros((), device=a.device)
        model.train()
        for index in torch.randperm(len(train), generator=order).to(a.device).split(a.batch_size):
            z = points[start[index, None] + steps]
            x, y = z[:, :60], z[:, 60:]
            if a.noise:
                u = torch.rand((2, len(x), 1, 1), generator=noise, device=a.device)
                x = x + torch.randn(x.shape, generator=noise, device=a.device) * a.noise * u[0] * (u[1] < .5) / scale
            optimizer.zero_grad(set_to_none=True)
            loss = torch.nn.functional.mse_loss(model(x), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            total += loss.detach() * len(index)
        schedule.step()
        ade = float(distance(predict(model, val, val_history, a.device), val_target).mean())     # all validation points, clean histories
        log.append(dict(epoch=epoch, train_mse=float(total) / len(train), val_ADE=ade))
        print(f"epoch {epoch:2d}  train MSE {log[-1]['train_mse']:.5f}  val ADE {ade:7.2f} m{'  *' if ade < best else ''}  ({time.perf_counter() - begin:.0f} s)", flush=True)
        if ade < best:
            best, stale = ade, 0
            torch.save(model.state_dict(), out / "checkpoint.pt")
        else:
            stale += 1
            if stale >= a.patience:
                break

    model.load_state_dict(torch.load(out / "checkpoint.pt", map_location=a.device, weights_only=True))
    error, mask = distance(predict(model, test, test.history(), a.device), test.target(a.horizon)), test.target_mask(a.horizon)
    result = dict(ADE=float(aircraft_errors(*per_aircraft(error, mask, test.aircraft)).mean()),
                  FDE=float(aircraft_errors(*per_aircraft(error[:, -1:], mask[:, -1:], test.aircraft)).mean()))
    print(f"test, received points, aircraft-weighted: ADE {result['ADE']:.1f} m  FDE {result['FDE']:.1f} m")
    (out / "result.json").write_text(json.dumps(dict(settings=settings, noise=a.noise, seed=a.seed, test=result, log=log), indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
