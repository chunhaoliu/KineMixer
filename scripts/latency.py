"""Time of one forecast for one aircraft on one CPU thread (H = 30, median and 95th percentile). Needs an idle machine;
results/latency.json was measured with the process bound to one performance core and boost frequencies disabled.

    python scripts/latency.py
"""
import time

import numpy as np
import torch

from common import checkpoints, load


def main():
    torch.set_num_threads(1)
    models = {c["name"]: load(c).eval() for c in checkpoints("trajair", 30, ["KineMixer", "TSMixer", "TSMixer (d=256)"]) if c["seed"] == 42}
    x, times = torch.randn(1, 60, 3), {name: [] for name in models}
    with torch.inference_mode():
        for _ in range(5):                       # interleaved rounds: drift of the machine affects all models alike
            for name, model in models.items():
                for i in range(48):
                    begin = time.perf_counter()
                    model(x)
                    if i >= 8:
                        times[name].append(1000 * (time.perf_counter() - begin))
    for name, v in times.items():
        print(f"{name:18s} {sum(p.numel() for p in models[name].parameters()):7,d} parameters  {np.median(v):.3f} ms  (95%: {np.percentile(v, 95):.3f})")


if __name__ == "__main__":
    main()
