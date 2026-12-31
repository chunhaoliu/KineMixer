"""Processed position data used in the paper: construction from the public sources and window access.

Protocol (Section 5): published processed XYZ in kilometres -> metres; per-aircraft one-second segments,
cut at time gaps and at gross jumps (>300 m horizontal or >100 m vertical in one second); segments shorter
than 120 points are discarded. Windows of 60 observed + 60 future points start every 15 points; identical
windows of the same aircraft are removed. Aircraft are assigned to train/val/test (70/15/15) by a fixed
SHA-256 rule. Normalization uses the per-axis mean and standard deviation of the training points.
All horizons share the same window origins. The Nantes data are built from raw reports by build_nantes.
"""
import collections, hashlib, io, json, re, zipfile, zlib
from pathlib import Path

import numpy as np

SPLITS = ("train", "val", "test")
HISTORY, MAX_FUTURE, STRIDE = 60, 60, 15
WINDOW = HISTORY + MAX_FUTURE


def split_code(aircraft_id):
    u = int.from_bytes(hashlib.sha256(("TVT-aircraft-split-42|" + str(aircraft_id)).encode()).digest()[:8], "big") / 2**64
    return 0 if u < .70 else 1 if u < .85 else 2


def _sources(name, source):
    """Yield the raw files in the order used for the paper build."""
    if name == "trajair":       # directory of the TrajAir '111_days' processed text files
        for p in sorted(Path(source).rglob("*.txt")):
            payload = p.read_bytes()
            yield np.loadtxt(io.StringIO(payload.decode("utf-8")), dtype=np.float64, ndmin=2) if payload.strip() else None
    else:                       # TartanAviation KBTP processed.zip
        with zipfile.ZipFile(source) as z:
            for member in z.infolist():
                payload = z.read(member.filename)
                if not payload.strip():
                    yield None
                    continue
                text = io.TextIOWrapper(io.BytesIO(payload), encoding="utf-8", newline=None)
                yield np.loadtxt(text, dtype=np.float64, ndmin=2, delimiter=",")


def build(name, source, output):
    """Write positions.npy, segments.npy, origins.npy and scaler.json for one source."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    points, segments, origins, seen = [], [], [], set()
    total, counts = 0, collections.Counter()
    train_sum, train_sq, train_n = np.zeros(3), np.zeros(3), 0
    for source_index, a in enumerate(_sources(name, source)):
        if a is None:
            continue
        for aid_value in np.unique(a[:, 1]):
            aid = int(aid_value)
            t = a[a[:, 1] == aid_value]
            t = t[np.argsort(t[:, 0], kind="stable")]
            dt = np.diff(t[:, 0])
            xyz = t[:, 2:5] * 1000.
            horizontal = np.linalg.norm(np.diff(xyz[:, :2], axis=0), axis=1)
            vertical = np.abs(np.diff(xyz[:, 2]))
            breaks = (dt != 1) | (horizontal > 300.) | (vertical > 100.)
            bounds = np.r_[0, np.flatnonzero(breaks) + 1, len(t)]
            for lo, hi in zip(bounds[:-1], bounds[1:]):
                length = int(hi - lo)
                if length < WINDOW:
                    continue
                seg = xyz[lo:hi].astype(np.float32)
                code = split_code(aid)
                segments.append((total, length, aid, code, source_index, int(t[lo, 0])))
                points.append(seg)
                if code == 0:
                    q = seg.astype(np.float64)
                    train_sum += q.sum(axis=0)
                    train_sq += (q * q).sum(axis=0)
                    train_n += length
                for offset in range(0, length - WINDOW + 1, STRIDE):
                    key = hashlib.sha256(str(aid).encode() + b"|" + seg[offset:offset + WINDOW].tobytes()).digest()
                    if key in seen:
                        continue
                    seen.add(key)
                    origins.append((total + offset, len(segments) - 1, code))
                    counts[SPLITS[code]] += 1
                total += length
    np.save(output / "positions.npy", np.concatenate(points), allow_pickle=False)
    np.save(output / "segments.npy", np.asarray(segments, dtype=np.int64), allow_pickle=False)
    np.save(output / "origins.npy", np.asarray(origins, dtype=np.int64), allow_pickle=False)
    mean = train_sum / train_n
    var = np.maximum(train_sq / train_n - mean * mean, 0.)
    scale = np.sqrt(var)
    scale[scale < 1e-8] = 1.
    scaler = dict(mean=mean.tolist(), var=var.tolist(), scale=scale.tolist(), n_samples_seen=train_n,
                  n_features_in=3, split="train", fit_scope="retained source points, not repeated overlapping windows")
    (output / "scaler.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")
    return dict(points=total, segments=len(segments), windows=dict(counts))


def _nantes_reports(archive, longitude=-1.6107, latitude=47.153, runway=27.5, radius=25000., ceiling=3000.):
    """Yield (aircraft address, time, x, y, z) of the airborne reports of 2023 near the airport. The SQL dump is read as text."""
    inflate, tail, table, aircraft = zlib.decompressobj(31), b"", b"", {}
    pattern = re.compile(rb"^\d+\t(\d+)\t(2023[^\t]*)\+00\t([0-9A-F]{66})\t[^\t\n]*\t[^\t\n]*\t(?!t$)[^\t\n]+$", re.M)
    a = np.radians(runway)
    with open(archive, "rb") as handle:
        while block := handle.read(1 << 22):
            text = tail + inflate.decompress(block)
            end = text.rfind(b"\n") + 1
            text, tail = text[:end], text[end:]
            if table != b"public.positions":
                for line in text.split(b"\n"):
                    if line.startswith(b"COPY "):
                        table = line.split()[1]
                    elif table == b"public.flights" and b"\t" in line:
                        row = line.split(b"\t")
                        aircraft[row[0]] = -1 if row[1] == b"\\N" else int(row[1], 16)
            rows = [r for r in pattern.findall(text) if aircraft[r[0]] >= 0]      # only position rows have this form
            if not rows:
                continue
            q = np.frombuffer(bytes.fromhex(b"".join(r[2][18:] for r in rows).decode()), "<f8").reshape(-1, 3)
            east, north = (q[:, 0] - longitude) * 111320 * np.cos(np.radians(latitude)), (q[:, 1] - latitude) * 111195
            x, y = east * np.sin(a) + north * np.cos(a), -east * np.cos(a) + north * np.sin(a)      # x along runway 03/21
            keep = np.flatnonzero((np.hypot(x, y) < radius) & (q[:, 2] < ceiling) & np.isfinite(q).all(axis=1))
            if len(keep):
                stamp = np.array([rows[i][1] for i in keep]).astype("U26").astype("datetime64[us]")
                yield np.array([aircraft[rows[i][0]] for i in keep]), stamp.astype("i8") / 1e6, np.c_[x[keep], y[keep], q[keep, 2]]
    if not inflate.eof:
        raise ValueError("the archive is incomplete")


def build_nantes(archive, output, max_gap=30):
    """Nantes Atlantique, 2023, from the public archive of raw reports (nantes_2020_2023.sql.gz).

    Reports are averaged in each second and seconds without a report are filled linearly; tracks are cut at gaps above 30 s and at
    the same jumps as above. A segment starts and ends with a received second. received.npy marks the seconds with a report.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    aircraft, time, points = (np.concatenate(part) for part in zip(*_nantes_reports(archive)))
    order = np.lexsort((time, aircraft))
    aircraft, time, points = aircraft[order], time[order], points[order]
    second = np.floor(time).astype(np.int64)
    first = np.r_[True, (np.diff(aircraft) != 0) | (np.diff(second) != 0)]
    group = np.cumsum(first) - 1
    points = np.stack([np.bincount(group, points[:, i]) for i in range(3)], axis=1) / np.bincount(group)[:, None]
    aircraft, second = aircraft[first], second[first]
    positions, received, segments, origins, seen, total = [], [], [], [], set(), 0
    counts = collections.Counter()
    cuts = np.flatnonzero((np.diff(aircraft) != 0) | (np.diff(second) > max_gap)) + 1
    for source_index, index in enumerate(np.split(np.arange(len(second)), cuts)):
        clock = np.arange(second[index[0]], second[index[-1]] + 1)
        track = np.stack([np.interp(clock, second[index], points[index, i]) for i in range(3)], axis=1)
        flag, step, aid = np.isin(clock, second[index]), np.diff(track, axis=0), int(aircraft[index[0]])
        jumps = np.flatnonzero((np.linalg.norm(step[:, :2], axis=1) > 300) | (np.abs(step[:, 2]) > 100)) + 1
        bounds, code = np.r_[0, jumps, len(clock)], split_code(aid)
        for lo, hi in zip(bounds[:-1], bounds[1:]):
            inside = np.flatnonzero(flag[lo:hi])
            if not len(inside):
                continue
            lo, hi = lo + inside[0], lo + inside[-1] + 1
            if hi - lo < WINDOW:
                continue
            seg = track[lo:hi].astype(np.float32)
            segments.append((total, int(hi - lo), aid, code, source_index, int(clock[lo])))
            positions.append(seg)
            received.append(flag[lo:hi])
            for offset in range(0, hi - lo - WINDOW + 1, STRIDE):
                key = hashlib.sha256(str(aid).encode() + b"|" + seg[offset:offset + WINDOW].tobytes()).digest()
                if key in seen:
                    continue
                seen.add(key)
                origins.append((total + offset, len(segments) - 1, code))
                counts[SPLITS[code]] += 1
            total += int(hi - lo)
    positions, segments = np.concatenate(positions), np.asarray(segments, dtype=np.int64)
    np.save(output / "positions.npy", positions, allow_pickle=False)
    np.save(output / "received.npy", np.concatenate(received), allow_pickle=False)
    np.save(output / "segments.npy", segments, allow_pickle=False)
    np.save(output / "origins.npy", np.asarray(origins, dtype=np.int64), allow_pickle=False)
    train = positions[np.repeat(segments[:, 3], segments[:, 1]) == 0].astype(np.float64)
    mean, var = train.mean(axis=0), train.var(axis=0)
    scaler = dict(mean=mean.tolist(), var=var.tolist(), scale=np.sqrt(var).tolist(), n_samples_seen=len(train), n_features_in=3,
                  split="train", fit_scope="retained source points, not repeated overlapping windows")
    (output / "scaler.json").write_text(json.dumps(scaler, indent=2), encoding="utf-8")
    return dict(points=total, segments=len(segments), windows=dict(counts))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Windows:
    """Windows of one split, in metres: history [N, 60, 3], target [N, H, 3], received-target mask [N, H], aircraft index [N]."""

    def __init__(self, directory, split):
        directory = Path(directory)
        self.positions = np.load(directory / "positions.npy", mmap_mode="r")
        self.segments = np.load(directory / "segments.npy")
        scaler = json.loads((directory / "scaler.json").read_text(encoding="utf-8"))
        self.mean, self.scale = np.asarray(scaler["mean"]), np.asarray(scaler["scale"])
        origins = np.load(directory / "origins.npy")
        origins = origins[origins[:, 2] == SPLITS.index(split)]
        self.start, self.segment = origins[:, 0], origins[:, 1]
        self.aircraft = np.unique(self.segments[self.segment, 2], return_inverse=True)[1]
        self._received = np.load(directory / "received.npy") if (directory / "received.npy").exists() else None      # Nantes: known

    def __len__(self):
        return len(self.start)

    def at(self, first, length):
        """Positions of ``length`` seconds from the absolute indices ``first``."""
        return np.asarray(self.positions[first[:, None] + np.arange(length)], dtype=np.float64)

    def history(self):
        return self.at(self.start, HISTORY)

    def target(self, horizon):
        return self.at(self.start + HISTORY, horizon)

    @property
    def received(self):
        """One flag per position of the source: received report (True) or value interpolated upstream (False).

        The published 1 Hz tracks are linearly interpolated between reports, so an interpolated point has no horizontal
        second difference. A point counts as received if |second difference| > 0.05 m in x or y, or if the aircraft is
        (almost) standing still. Segment ends cannot be judged and are False here. For Nantes the flags of the build are used.
        """
        if self._received is None:
            xy = np.asarray(self.positions[:, :2], dtype=np.float64)
            step = np.linalg.norm(np.diff(xy, axis=0), axis=1)
            flag = np.zeros(len(xy), dtype=bool)
            flag[1:-1] = (np.abs(xy[2:] - 2 * xy[1:-1] + xy[:-2]).max(axis=1) > .05) | (np.maximum(step[1:], step[:-1]) < 1.)
            flag[self.segments[:, 0]] = flag[self.segments[:, 0] + self.segments[:, 1] - 1] = False
            self._received = flag
        return self._received

    def target_mask(self, horizon):
        return self.received[self.start[:, None] + HISTORY + np.arange(horizon)]

    def standardize(self, metres):
        return ((metres - self.mean) / self.scale).astype(np.float32)

    def to_metres(self, standardized):
        return standardized.astype(np.float64) * self.scale + self.mean

    def channel_scales(self, chunk=4096):
        """Standard deviations of the relative position and of the one-second velocity over all histories (standardized)."""
        total, square = np.zeros((2, 3)), np.zeros((2, 3))
        for i in range(0, len(self), chunk):
            x = self.standardize(self.at(self.start[i:i + chunk], HISTORY)).astype(np.float64)
            for k, z in enumerate((x - x[:, -1:], np.diff(x, axis=1))):
                total[k] += z.sum(axis=(0, 1))
                square[k] += (z * z).sum(axis=(0, 1))
        count = len(self) * np.array([[HISTORY], [HISTORY - 1]])
        return np.sqrt(square / count - (total / count) ** 2)
