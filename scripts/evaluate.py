"""Evaluate the released checkpoints and the two extrapolation references on the test windows and compare with results/.

    python scripts/evaluate.py --data data [--names KineMixer] [--datasets nantes]
"""
import sys

import numpy as np

from common import ALL, Comparison, HORIZONS, INDEX, arguments, checkpoints, load
from kinemixer.data import Windows
from kinemixer.metrics import aircraft_errors, distance, per_aircraft, predict
from kinemixer.models import extrapolate


def main():
    p = arguments(__doc__)
    p.add_argument("--datasets", nargs="*", choices=ALL, default=ALL)
    a = p.parse_args()
    comparison, origin = Comparison("per_aircraft.npz"), Comparison("received_origin.npz")
    for dataset in a.datasets:
        test = Windows(a.data / dataset, "test")
        history = test.history()
        last = test.received[test.start + 59][:, None]      # the last history position was received
        for horizon in HORIZONS:
            truth, mask = test.target(horizon), test.target_mask(horizon)
            jobs = [(c["name"], c["seed"], lambda c=c: predict(load(c, a.device), test, history, a.device))
                    for c in checkpoints(dataset, horizon, a.names) if not c["noise_trained"]]
            jobs += [(e["name"], 0, lambda e=e: extrapolate(history, horizon, e["order"], e["window"]))
                     for e in INDEX["extrapolation"] if (e["dataset"], e["horizon"]) == (dataset, horizon) and (not a.names or e["name"] in a.names)]
            for name, seed, forecast in jobs:
                error = distance(forecast(), truth)
                ade, n = per_aircraft(error, mask, test.aircraft)
                fde, m = per_aircraft(error[:, -1:], mask[:, -1:], test.aircraft)
                released = comparison.released[f"{dataset}|{horizon}|{name}|{seed}"][:2]
                d = np.max(np.abs(np.stack([ade, fde]) - released) / np.maximum(released, 1.))
                key = f"{dataset}|{horizon}|{name}|{seed}"
                if key in origin.released:
                    d = max(d, origin.check(key, per_aircraft(error, mask & last, test.aircraft)[0][None]))
                comparison.worst = max(comparison.worst, d)
                print(f"{dataset:15s} H{horizon:<3d} {name:45s} seed {seed:<4d} ADE {aircraft_errors(ade, n).mean():7.1f}  "
                      f"FDE {aircraft_errors(fde, m).mean():7.1f}  difference {d:.0e}", flush=True)
    return comparison.finish()


if __name__ == "__main__":
    sys.exit(main())
