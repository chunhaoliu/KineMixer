"""Released checkpoints on degraded histories: position noise, burst loss, combined conditions, age of the last report.

    python scripts/degraded.py --data data [--names KineMixer "KineMixer [noise]"]

Prints the aircraft-weighted ADE and compares every per-aircraft error sum with results/degraded.npz.
"""
import sys

import numpy as np

from common import Comparison, DATASETS, arguments, checkpoints, load
from kinemixer import reception
from kinemixer.data import Windows
from kinemixer.metrics import aircraft_errors, distance, per_aircraft, predict


def conditions(windows, horizon):
    """name -> (history, first scored lead, number of scored leads, windows); leads may differ per window."""
    clean, everything, zero = windows.history(), np.ones(len(windows), bool), np.zeros(len(windows), int)
    out = {}
    if horizon == 60:
        for name, (_, _, age) in reception.COMBINED.items():
            out[name] = reception.combined(clean, name), zero + age, zero + age, 30, everything
    out["clean"] = clean, zero, zero, horizon, everything
    for s in (5, 10, 20):
        out[f"noise{s}"] = reception.noise(clean, s), zero, zero, horizon, everything
    if horizon == 30:
        for burst in (1, 5, 10):
            for rate in (.1, .2, .3, .4, .5):
                out[f"loss{rate}_L{burst}"] = reception.burst_loss(clean, rate, burst), zero, zero, horizon, everything
    else:       # interpolated history up to the forecast time against the history that ends at the last received report
        age, usable = reception.report_age(windows)
        shift = np.where(usable, age, 0)
        aged = windows.at(windows.start - shift, 60)
        for name, (low, high) in reception.AGES.items():
            q = usable & (age >= low) & (age <= high)
            out["interpolated_" + name] = clean, zero, zero, 30, q
            out["last_report_" + name] = aged, shift, zero, 30, q
    return out


def main():
    a = arguments(__doc__).parse_args()
    comparison = Comparison("degraded.npz")
    for dataset in DATASETS:
        test = Windows(a.data / dataset, "test")
        rows = np.arange(len(test))[:, None]
        for horizon in (30, 60):
            names = [str(n) for n in comparison.released[f"conditions|{horizon}"]]
            cases = conditions(test, horizon)
            assert list(cases) == names
            truth, mask = test.target(horizon), test.target_mask(horizon)
            for c in checkpoints(dataset, horizon, a.names):
                key = f"{dataset}|{horizon}|{c['name']}|{c['seed']}"
                if key not in comparison.released:
                    continue
                model, sums, ade, cache = load(c, a.device), [], [], {}
                for name, (history, lead, target, length, q) in cases.items():
                    if id(history) not in cache:
                        cache[id(history)] = predict(model, test, history, a.device)
                    k = np.arange(length)
                    # forecasts from an aged report are read ``age`` seconds later; the combined conditions score the slice [age, age + 30)
                    forecast = cache[id(history)][rows, lead[:, None] + k]
                    e = distance(forecast, truth[rows, target[:, None] + k])
                    s, n = per_aircraft(e[q], mask[rows, target[:, None] + k][q], test.aircraft[q], test.aircraft.max() + 1)
                    sums.append(s)
                    ade.append(aircraft_errors(s, n).mean())
                d = comparison.check(key, np.stack(sums))
                print(f"{key}  difference {d:.0e}\n    " + "  ".join(f"{n} {v:.1f}" for n, v in zip(names, ade)), flush=True)
    return comparison.finish()


if __name__ == "__main__":
    sys.exit(main())
