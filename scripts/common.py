"""Shared by the scripts: repository paths, the released checkpoints and comparison with the released results."""
import argparse, json, sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from kinemixer.models import build                 # noqa: E402

DATASETS, HORIZONS, SEEDS = ("trajair", "tartanaviation"), (10, 20, 30, 60), (42, 123, 456)   # transfer and degraded reception
ALL = (*DATASETS, "nantes")
INDEX = json.loads((ROOT / "checkpoints" / "index.json").read_text(encoding="utf-8"))


def arguments(doc):
    p = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=ROOT / "data", help="output folder of prepare_data.py")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--names", nargs="*", help="only these models (names as in checkpoints/index.json)")
    return p


def checkpoints(dataset, horizon, names=None):
    return [c for c in INDEX["checkpoints"] if (c["dataset"], c["horizon"]) == (dataset, horizon) and (not names or c["name"] in names)]


def load(c, device="cpu"):
    model = build(c["model"], c["horizon"], **c["settings"])
    model.load_state_dict(torch.load(ROOT / "checkpoints" / c["file"], map_location=device, weights_only=True))
    return model.to(device)


class Comparison:
    """Largest relative difference from the released per-aircraft error sums; a difference above 1e-3 fails."""

    def __init__(self, file):
        self.released, self.worst = np.load(ROOT / "results" / file), 0.

    def check(self, key, value):
        r = self.released[key]
        d = float(np.max(np.abs(value - r) / np.maximum(np.abs(r), 1.)))
        self.worst = max(self.worst, d)
        return d

    def finish(self):
        print(f"largest relative difference of a per-aircraft error sum from the released results: {self.worst:.1e}")
        return 0 if self.worst < 1e-3 else 1
