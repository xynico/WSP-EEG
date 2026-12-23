"""Prepare 3-shot, left-vs-right hand motor imagery with held-out sessions/runs."""
import json
import re
from collections import Counter
from hashlib import sha256

import numpy as np
from scipy.io import loadmat
from scipy.signal import resample_poly

from download import ROOT, MAT_DIRS, PHYS_DIR, SUBJECTS, RUNS, digest

CHANNELS = ("C3", "Cz", "C4", "FC3", "FC4", "CP3", "CP4", "CPz")
GRAZ_A = ("Fz FC3 FC1 FCz FC2 FC4 C5 C3 C1 Cz C2 C4 C6 CP3 CP1 CPz CP2 CP4 "
          "P1 Pz P2 POz EOG1 EOG2 EOG3").split()
GRAZ_B = "C3 Cz C4 EOG1 EOG2 EOG3".split()


def epoch(eeg, cue_sample, fs):
    """Crop a closed-open [0.5,3.5) s interval, then resample in isolation."""
    left = int(cue_sample) + fs // 2
    window = eeg[:, left:left + fs * 3]
    if left < 0 or window.shape[1] != 3 * fs or not np.isfinite(window).all():
        return None
    return resample_poly(window, 256, fs, axis=-1, padtype="line").astype(np.float32)


def graz(subject, prefix, stats):
    source = ROOT / "raw" / MAT_DIRS[prefix]
    montage, delay = (GRAZ_A, 2) if prefix == "A" else (GRAZ_B, 3)
    indices = [montage.index(c) for c in (CHANNELS if prefix == "A" else CHANNELS[:3])]
    for split in ("T", "E"):
        path = source / f"{prefix}{subject:02d}{split}.mat"
        entries = loadmat(path, squeeze_me=True, struct_as_record=False)["data"]
        for run, data in enumerate(np.atleast_1d(entries), 1):
            if not data.trial.size:  # non-task recording
                continue
            assert data.fs == 250 and data.X.shape[1] == len(montage)
            assert list(data.classes[:2]) == ["left hand", "right hand"]
            assert np.all(np.diff(data.trial.astype(int)) > 0)
            assert np.isin(data.artifacts, [0, 1]).all()
            eeg = data.X[:, indices].T
            for onset, label, bad in zip(data.trial, data.y, data.artifacts, strict=True):
                if int(label) not in (1, 2):
                    continue
                stats[f"{split}_targets"] += 1
                if bad:
                    stats[f"{split}_artifact"] += 1
                    continue
                cue = int(onset) - 1 + delay * 250
                x = epoch(eeg, cue, 250)
                if x is None:
                    stats[f"{split}_invalid"] += 1
                    continue
                yield x, int(label) - 1, split == "T", f"{path.name}#{run}", cue


def physionet(subject, stats):
    """Read the 64 + 1 EDF+C layout specific to EEGMMIDB 1.0.0."""
    for run in RUNS:
        path = ROOT / "raw" / PHYS_DIR / f"S{subject:03d}R{run:02d}.edf"
        raw = path.read_bytes()
        ns, nr = int(raw[252:256]), int(raw[236:244])
        assert ns == 65 and float(raw[244:252]) == 1 and raw[192:197] == b"EDF+C"

        def fields(offset, size, cast=str):
            start = 256 + ns * offset
            return [cast(raw[i:i + size].decode("ascii").strip())
                    for i in range(start, start + size * ns, size)]

        names = [v.lower().rstrip(".") for v in fields(0, 16)]
        channels = [names.index(name.lower()) for name in CHANNELS]
        n = fields(216, 8, int)
        assert names[-1] == "edf annotations" and n[:64] == [160] * 64
        assert fields(96, 8)[:64] == ["uV"] * 64
        records = np.frombuffer(raw, dtype="<i2", offset=int(raw[184:192])).reshape(nr, sum(n))
        annotations = records[:, -n[-1]:].tobytes()
        samples = records[:, :-n[-1]].reshape(nr, 64, 160)
        eeg = samples[:, channels, :].transpose(1, 0, 2).reshape(len(channels), -1)
        pmin, pmax, dmin, dmax = [np.asarray(fields(i, 8, float))[channels, None]
                                  for i in (104, 112, 120, 128)]
        eeg = pmin + (eeg - dmin) * ((pmax - pmin) / (dmax - dmin))
        events = re.findall(rb"\+([\d.]+)\x15([\d.]+)\x14T([12])\x14", annotations)
        assert len(events) == 15 and np.all(np.diff([float(e[0]) for e in events]) > 0)
        part = "T" if run == 4 else "E"
        for onset, duration, label in events:
            stats[f"{part}_targets"] += 1
            cue = round(float(onset) * 160)
            x = epoch(eeg, cue, 160)
            if float(duration) < 3.5 or x is None:
                stats[f"{part}_invalid"] += 1
                continue
            yield x, int(label) - 1, run == 4, path.name, cue


def prepare(subject, prefix):
    stats = Counter()
    dataset = MAT_DIRS.get(prefix, PHYS_DIR)
    rows = list(physionet(subject, stats) if prefix == "P" else graz(subject, prefix, stats))
    x, y, train, source, cue = (np.asarray(col) for col in zip(*rows))
    channels = np.array(CHANNELS if prefix != "B" else CHANNELS[:3])
    cal = np.zeros(len(y), dtype=bool)
    for label in (0, 1):
        cal[np.flatnonzero(train & (y == label))[:3]] = True
    assert np.array_equal(np.bincount(y[cal]), [3, 3])
    assert len(set(source[cal])) == 1 and set(source[cal]).isdisjoint(source[~train])
    assert not np.any(train & cal & (np.arange(len(y)) > np.flatnonzero(~train)[0]))
    keep = cal | ~train
    assert set(y[~train]) == {0, 1} and x.shape == (len(y), len(channels), 768)
    assert np.isfinite(x).all() and np.all(np.ptp(x, axis=2) > 0)
    assert len({sha256(z.tobytes()).digest() for z in x}) == len(y)
    dest = ROOT / "prepared" / dataset / f"S{subject:02d}.npz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, x=x[keep], y=y[keep], cal=cal[keep], channels=channels,
                        source=source[keep], cue_sample=cue[keep], fs=256,
                        original_fs=160 if prefix == "P" else 250)
    stats["unused_clean_T"] = int((train & ~cal).sum())
    summary = dict(dataset=dataset, subject=subject, calibration=np.bincount(y[cal]).tolist(),
                   test=np.bincount(y[~train]).tolist(), **stats, sha256=digest(dest))
    print(dataset, subject, summary["calibration"], summary["test"], flush=True)
    return summary


if __name__ == "__main__":
    for row in json.loads((ROOT / "sources.json").read_text(encoding="utf8")):
        if digest(ROOT / "raw" / row["file"]) != row["sha256"]:
            raise ValueError("Raw file changed: " + row["file"])
    info = [prepare(i, p) for p in ("P", "A", "B") for i in SUBJECTS]
    (ROOT / "quality.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf8")
