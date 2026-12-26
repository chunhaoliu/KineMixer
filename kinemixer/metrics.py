"""Aircraft-weighted errors on received target points, and the paired tests of the paper."""
import numpy as np
import torch
from scipy.stats import wilcoxon


@torch.inference_mode()
def predict(model, windows, history, device, chunk=4096):
    """Forecast [N, H, 3] in metres from a history [N, 60, 3] in metres."""
    model.eval()
    out = [model(torch.from_numpy(windows.standardize(history[i:i + chunk])).to(device)).double().cpu().numpy()
           for i in range(0, len(history), chunk)]
    return windows.to_metres(np.concatenate(out))


def distance(prediction, target):
    return np.linalg.norm(prediction - target, axis=-1)


def per_aircraft(error, mask, aircraft, n=None):
    """Sum of the errors and number of the scored points for every aircraft."""
    n = n or aircraft.max() + 1
    return np.bincount(aircraft, (error * mask).sum(1), n), np.bincount(aircraft, mask.sum(1).astype(float), n)


def aircraft_errors(sums, count):
    """Mean error of every aircraft with at least one scored point; ``sums`` may have a leading seed axis (averaged)."""
    sums = np.asarray(sums)
    sums = sums.mean(0) if sums.ndim == 2 else sums
    return sums[count > 0] / count[count > 0]


def p_value(a, b):
    """Two-sided Wilcoxon signed-rank test over aircraft."""
    return float(wilcoxon(a, b).pvalue)


def holm(p):
    """Holm-corrected p values of a dict."""
    out, worst = {}, 0.
    for i, k in enumerate(sorted(p, key=p.get)):
        worst = max(worst, min(1., p[k] * (len(p) - i)))
        out[k] = worst
    return out
