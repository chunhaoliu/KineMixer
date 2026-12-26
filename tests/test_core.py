import json, tempfile, unittest
from pathlib import Path

import numpy as np
import torch

from kinemixer import metrics, reception
from kinemixer.data import Windows, split_code
from kinemixer.models import build, extrapolate

ROOT = Path(__file__).resolve().parents[1]


class Core(unittest.TestCase):
    def test_parameters(self):
        for horizon, n in ((10, 72633), (30, 73853), (60, 75683)):
            self.assertEqual(sum(p.numel() for p in build("KineMixer", horizon).parameters()), n)
        self.assertEqual(sum(p.numel() for p in build("TSMixer", 30).parameters()), 51171)

    def test_checkpoints_load(self):
        for c in json.loads((ROOT / "checkpoints/index.json").read_text(encoding="utf-8"))["checkpoints"]:
            model = build(c["model"], c["horizon"], **c["settings"])
            model.load_state_dict(torch.load(ROOT / "checkpoints" / c["file"], weights_only=True))
            self.assertEqual(sum(p.numel() for p in model.parameters()), c["parameters"])

    def test_extrapolation_is_exact_for_its_own_motion(self):
        t = np.arange(-59., 61.)[None, :, None]
        for order in (1, 2):
            path = 5. + 3. * t + (order == 2) * .2 * t ** 2 * np.ones((1, 1, 3))
            path = np.broadcast_to(path, (1, 120, 3))
            np.testing.assert_allclose(extrapolate(path[:, :60], 60, order, 20), path[:, 60:], atol=1e-6)

    def test_burst_loss(self):
        history = np.cumsum(np.random.default_rng(0).normal(size=(4000, 60, 3)), axis=1)
        out = reception.burst_loss(history, .3, 5)
        np.testing.assert_array_equal(out[:, -1], history[:, -1])
        self.assertAlmostEqual(float((out != history).any(-1)[:, 1:59].mean()), .3, delta=.02)

    def test_received_mask(self):
        rng = np.random.default_rng(1)
        reports = np.cumsum(rng.normal(30, 5, (60, 3)), axis=0)
        track = np.stack([np.interp(np.arange(0, 59.01, .5), np.arange(60), reports[:, k]) for k in range(3)], 1)     # every second point interpolated
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            np.save(folder / "positions.npy", track)
            np.save(folder / "segments.npy", np.array([[0, len(track), 7, 2, 0, 0]]))
            np.save(folder / "origins.npy", np.array([[0, 0, 2]]))
            (folder / "scaler.json").write_text(json.dumps(dict(mean=[0, 0, 0], scale=[1, 1, 1])))
            w = Windows(folder, "test")
            flag = w.received.copy()
            del w.positions, w
        self.assertFalse(flag[1::2].any())
        self.assertGreater(flag[2:-1:2].mean(), .95)

    def test_holm(self):
        q = metrics.holm(dict(a=.01, b=.04, c=.03))
        self.assertEqual({k: round(v, 3) for k, v in q.items()}, dict(a=.03, b=.06, c=.06))

    def test_split_is_fixed(self):
        self.assertEqual([split_code(i) for i in range(5)], [split_code(str(i)) for i in range(5)])


if __name__ == "__main__":
    unittest.main()
