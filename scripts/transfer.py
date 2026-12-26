"""Released checkpoints trained on one dataset, applied to the test windows of the other without adaptation.

    python scripts/transfer.py --data data [--names KineMixer]

At H = 30 the windows are also split by coverage: a window is covered if its 60 positions lie within the 1st-99th percentile
range of the training positions of the source in every coordinate. Compares with results/transfer.npz.
"""
import sys

import numpy as np

from common import Comparison, DATASETS, HORIZONS, arguments, checkpoints, load
from kinemixer.data import Windows
from kinemixer.metrics import aircraft_errors, distance, per_aircraft, predict


def main():
    a = arguments(__doc__).parse_args()
    comparison = Comparison("transfer.npz")
    for source, target in (DATASETS, DATASETS[::-1]):
        test, origin = Windows(a.data / target, "test"), Windows(a.data / source, "train")
        history = test.history()
        train = np.concatenate([np.arange(s[0], s[0] + s[1]) for s in origin.segments if s[3] == 0])
        low, high = np.percentile(np.asarray(origin.positions[train], np.float64), [1, 99], axis=0)
        covered = ((history >= low) & (history <= high)).all(axis=(1, 2))
        print(f"{source} -> {target}: {covered.mean():.1%} of the windows covered")
        test.mean, test.scale = origin.mean, origin.scale        # inputs are standardized with the source statistics
        for horizon in HORIZONS:
            truth, mask = test.target(horizon), test.target_mask(horizon)
            for c in checkpoints(source, horizon, a.names):
                key = f"{source}|{horizon}|{c['name']}|{c['seed']}"
                if key not in comparison.released:
                    continue
                error = distance(predict(load(c, a.device), test, history, a.device), truth)
                parts = [np.ones_like(covered)] + ([covered, ~covered] if horizon == 30 else [])
                got = [per_aircraft(error, mask * q[:, None], test.aircraft) for q in parts]
                d = comparison.check(key, np.stack([s for s, _ in got])[:len(comparison.released[key])])
                print(f"{key}  ADE {' / '.join(f'{aircraft_errors(*g).mean():.1f}' for g in got)}  difference {d:.0e}", flush=True)
    return comparison.finish()


if __name__ == "__main__":
    sys.exit(main())
