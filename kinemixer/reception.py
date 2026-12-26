"""Degraded histories of Section 5: position noise, burst loss, combined conditions and the age of the last report.

Every condition uses a fresh ``default_rng(2026)``, so all models and seeds see the same noise and loss.
"""
import numpy as np

SEED = 2026
COMBINED = dict(nominal=(0, 0., 0), moderate=(10, .2, 1), severe=(20, .4, 3))   # noise (m), loss rate, report age (s); mean burst 5
AGES = {"age0": (0, 0), "age1": (1, 1), "age2-3": (2, 3), "age4-10": (4, 10)}


def noise(history, sigma, rng=None):
    return history + (rng or np.random.default_rng(SEED)).normal(0., sigma, history.shape)


def burst_loss(history, rate, burst, rng=None):
    """Gilbert-Elliott loss of the first 59 reports, refilled by linear interpolation; the last report is always received."""
    rng = rng or np.random.default_rng(SEED)
    leave, enter = 1. / burst, rate / (burst * (1. - rate))
    state = rng.random(len(history)) < rate
    lost = np.empty((len(history), 59), dtype=bool)
    for t in range(59):
        lost[:, t] = state
        if t < 58:
            u = rng.random(len(history))
            state = np.where(state, u >= leave, u < enter)
    out, t = history.copy(), np.arange(60)
    for i in np.flatnonzero(lost.any(axis=1)):
        keep = np.r_[~lost[i], True]
        for k in range(3):
            out[i, :, k] = np.interp(t, t[keep], history[i, keep, k])
    return out


def combined(history, name):
    sigma, rate, _ = COMBINED[name]
    rng = np.random.default_rng(SEED)
    return burst_loss(noise(history, sigma, rng) if sigma else history, rate, 5, rng)


def report_age(windows):
    """Seconds since the last received report at the forecast time, and the windows that can be shifted back to it (age <= 10 s)."""
    received = windows.received.copy()
    first, length = windows.segments[:, 0], windows.segments[:, 1]
    received[first] = received[first + length - 1] = True      # segment ends are reports
    seen = received[windows.start[:, None] + np.arange(60)]
    age = np.where(seen.any(1), np.argmax(seen[:, ::-1], axis=1), 59)
    return age, (age <= 10) & (windows.start - age >= windows.segments[windows.segment, 0])
