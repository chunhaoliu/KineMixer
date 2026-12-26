"""Recompute Tables 3-8 and the counts quoted in the text from results/*.npz (no data, no GPU) and compare every cell
with results/paper_tables.json, the cells printed in the paper.

    python scripts/reproduce_tables.py

Errors are averaged over seeds, then over the received points of each aircraft, then over aircraft. A dagger (+ here) marks a
difference from KineMixer that is not significant (Wilcoxon over aircraft, Holm-corrected inside one column, p > 0.05).
"""
import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kinemixer.metrics import aircraft_errors, holm, p_value                      # noqa: E402

T, C = "trajair", "tartanaviation"
H, SEEDS, OURS = (10, 20, 30, 60), (42, 123, 456), "KineMixer"
R, X, G = (np.load(ROOT / "results" / f"{n}.npz") for n in ("per_aircraft", "transfer", "degraded"))
METRICS, KV = list(R["metrics"]), "KineMixer (relative position, velocity)"
PREDICTORS = ["WTFTP+ (selected)", "WTFTP+ (published)", "FlightBERT++", "M2FlightNet (selected)", "M2FlightNet (published rate)", "LightTDI", "IDEA-FastTEN"]


def source(name, dataset, horizon):
    """IDEA-FastTEN uses the input set with the lower validation error."""
    if name == "IDEA-FastTEN":
        return f"{name} (position, velocity)" if dataset == C and horizon < 60 else f"{name} (position)"
    return name


def errors(file, dataset, horizon, name, row, count_row=None):
    """Per-aircraft mean errors, averaged over the seeds."""
    keys = [f"{dataset}|{horizon}|{source(name, dataset, horizon)}|{s}" for s in ((0,) if name.startswith("Constant") else SEEDS)]
    return aircraft_errors(np.stack([file[k][row] for k in keys]), file[f"{dataset}|{horizon}|count"][row])


def column(get, names, family=None):
    """Printed cells of one column; ``family`` lists the comparisons that share the Holm correction (default: the rows)."""
    ours = get(OURS)
    q = holm({n: p_value(get(n), ours) for n in family or names})
    return {OURS: f"{ours.mean():.1f}"} | {n: f"{get(n).mean():.1f}" + "+" * (q.get(n, 0) > .05) for n in names}


def tables():
    main = lambda metric, rows, horizons: [column(lambda n: errors(R, d, h, n, METRICS.index(metric)), rows) for d in (T, C) for h in horizons]
    out = {"Table 3": main("ADE", PREDICTORS + ["Constant velocity", "Constant acceleration"], H)}
    out["Table 4"] = [column(lambda n: errors(R, d, h, n, METRICS.index(m)), PREDICTORS) for d in (T, C) for m in ("FDE", "ADE_turn45", "altitude") for h in (30, 60)]
    rows = [n for n in PREDICTORS if "rate" not in n] + ["TSMixer"]
    out["Table 5"] = [column(lambda n: errors(X, d, h, n, 0), rows, rows + ["KineMixer (position)"]) for d in (C, T) for h in H]
    out["Table 5"] += [{n: v.strip("+") for n, v in column(lambda n: errors(X, T, 30, n, k), rows).items()} for k in (1, 2)]
    out["Table 6"] = main("ADE", ["KineMixer (position)", "KineMixer (velocity)", KV, "KineMixer (relative position, velocity, three time scales)"], H)
    out["Table 7"] = main("ADE", ["DLinear", "PatchTST", "TimeMixer", "iTransformer", "TSMixer", "Transformer",
                                  "iTransformer (relative position, velocity)", "Transformer (relative position, velocity)"], H)
    clean = ["WTFTP+ (selected)", "TSMixer", OURS, KV]
    noisy = ["WTFTP+ (selected)", "M2FlightNet (selected)", "LightTDI", "IDEA-FastTEN (position)", "TSMixer", OURS, KV]
    out["Table 8"] = [{n: f"{degraded(d, h, n, k).mean():.1f}" for n in clean + [f"{n} [noise]" for n in noisy]}
                      for d in (T, C) for h, k in ((30, "clean"), (30, "noise5"), (30, "noise10"), (30, "noise20"), (60, "moderate"), (60, "severe"))]
    return {t: {n: [c[n] for c in columns] for n in columns[0]} for t, columns in out.items()}


def degraded(dataset, horizon, name, condition):
    return errors(G, dataset, horizon, name, [str(c) for c in G[f"conditions|{horizon}"]].index(condition))


def main():
    printed, wrong, cells = json.loads((ROOT / "results/paper_tables.json").read_text(encoding="utf-8")), 0, 0
    for table, rows in tables().items():
        print(f"\n{table}")
        assert set(rows) == set(printed[table]), set(rows) ^ set(printed[table])
        for name, values in rows.items():
            assert len(values) == len(printed[table][name])
            bad = [(a, b) for a, b in zip(values, printed[table][name]) if a != b]
            wrong, cells = wrong + len(bad), cells + len(values)
            print(f"  {name:60s}" + " ".join(f"{v:>7s}" for v in values) + (f"   PAPER DIFFERS {bad}" if bad else ""))

    p, gain = {}, {}
    for d in (T, C):
        for h in (30, 60):
            for k in (str(k) for k in G[f"conditions|{h}"] if "age" not in str(k)):
                for n in ("TSMixer", "WTFTP+ (selected)", "M2FlightNet (selected)", "LightTDI", "IDEA-FastTEN (position)"):
                    a, b = degraded(d, h, OURS + " [noise]", k), degraded(d, h, n + " [noise]", k)
                    p[d, h, k, n], gain[d, h, k, n] = p_value(a, b), a.mean() / b.mean() - 1
    corrected = {}
    for d in (T, C):
        for h in (30, 60):
            corrected |= holm({key: v for key, v in p.items() if key[:2] == (d, h)})
    print(f"\nTrained with noisy histories: KineMixer lower in {sum(v < 0 for v in gain.values())} of {len(gain)} comparisons, "
          f"{sum(gain[k] < 0 and corrected[k] <= .05 for k in gain)} significant")
    print(f"\n{cells - wrong} of {cells} printed cells reproduced")
    return int(wrong > 0)


if __name__ == "__main__":
    sys.exit(main())
