"""CPU replay of the 12JFPM v3 original 1 s split, plus spatial and template ablations."""
from pathlib import Path
import csv
import hashlib
import json
import os
import sys

sys.dont_write_bytecode = True
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
OUT = Path(__file__).resolve().parent
BASE = OUT.parents[1] / "12JFPM"
sys.path.insert(0, str(BASE))

import numpy as np
from scipy.io import loadmat
from decoder import START
from freeze import check
from v2_model import flat, refs, transform
from v3_model import compile_model, fit, load, mask, score

N = 256
Y = np.tile(np.arange(12), 12)
REPEATS = 16
REPLAY = {"direct": "WSP", "white": "white", "formula": "formula"}


def verify_and_read():
    """Read existing seals only. Do not create or update any source files."""
    check()
    for path in ["v3/lock_0.json"]:
        seal = json.loads((BASE / path).read_text())
        for name, digest in seal["sha256"].items():
            if hashlib.sha256((BASE / name).read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"File differs from {path}: {name}")
    original = {m: np.full((10, 144), -1, dtype=int) for m in REPLAY.values()}
    with (BASE / "v3/original.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["method"] not in REPLAY or row["window"] != "1":
                continue
            assert row["fold"] == "0" and row["subject"] == row["donor"]
            s = int(row["subject"]) - 1
            t = (int(row["block"]) - 4) * 12 + int(row["true_class"]) - 1
            target = original[REPLAY[row["method"]]]
            assert 0 <= t < 144 and target[s, t] == -1
            target[s, t] = int(row["predicted_class"]) - 1
    for mat in original.values():
        assert np.all((mat >= 0) & (mat < 12))
    return original


def normalize_head(x):
    return x / np.linalg.norm(x, axis=(-2, -1), keepdims=True)


def eig3(h):
    # Two unrounded summary matrices, exactly as in v3_cards before printing.
    groups = (h[0], h[1:].mean(axis=0))
    heads = []
    for mat in groups:
        values, vectors = np.linalg.eigh(mat)
        w = vectors[:, np.argsort(-np.abs(values))[:3]].T
        w *= np.sign(w[np.arange(3), np.abs(w).argmax(axis=1)])[:, None]
        np.testing.assert_allclose(w @ w.T, np.eye(3), atol=1.e-12)
        heads.append(w)
    return normalize_head(np.stack(heads))


def rotations(head, rng):
    # Independent Haar SO(8) right rotations of both 3 x 8 groups.
    q, r = np.linalg.qr(rng.standard_normal((REPEATS, 2, 8, 8)))
    q *= np.sign(np.diagonal(r, axis1=-2, axis2=-1))[..., None, :]
    q[..., -1] *= np.sign(np.linalg.det(q))[..., None]
    shifted = head @ q
    # Preserving AA' preserves every singular value and the row Gram matrix.
    np.testing.assert_allclose(shifted @ shifted.swapaxes(-1, -2),
                               np.repeat((head @ head.swapaxes(-1, -2))[None], REPEATS, axis=0),
                               atol=1.e-12)
    return shifted


def run_one(s, head, original, gaussian, rotate):
    raw = loadmat(BASE / "data" / f"s{s}.mat", variable_names=["eeg"])["eeg"]
    x = raw[:, :, START:START+N, :].transpose(3, 0, 1, 2).copy()
    bands = transform(x.reshape(180, 8, N)).reshape(5, 15, 12, 8, N)
    cal = bands[:, np.arange(3)]
    test = bands[:, np.arange(3, 15)].reshape(5, 144, 8, N)
    state = fit(cal)
    p, _, h = state

    def predict(a=head, st=state, mode="direct"):
        return score(test, compile_model(st, a, mode)).argmax(axis=1)

    pred = {label: predict(mode=m)[None, :] for m, label in REPLAY.items()}
    for label in REPLAY.values():
        np.testing.assert_array_equal(pred[label][0], original[label][s-1])

    avg = cal.mean(axis=1)
    # Remove the extra harmonic projection only; retain the whitened waveform.
    pred["no_projection"] = predict(st=(p, p[:, None] @ avg, h))[None, :]
    # The first band's positive scalar fusion weight cannot change argmax.
    layers, templates = compile_model(state, head)
    band_one = flat((layers[0] @ test[0]) * mask(N)) @ templates[0].T
    pred["band1_only"] = band_one.argmax(axis=1)[None, :]
    # Apply the same frozen head to unwhitened data on both sides of the match.
    q = refs(N)
    mem = avg + 4 * ((avg @ q) @ q.swapaxes(-1, -2))
    identity = np.broadcast_to(np.eye(8), p.shape)
    pred["no_whitening"] = predict(st=(identity, mem, h))[None, :]
    for k in (1, 2):
        pred[f"WSP_rows_{k}"] = predict(head[:, :k])[None, :]
    pred["eig3"] = predict(eig3(h))[None, :]
    rand = normalize_head(gaussian.standard_normal((REPEATS, 2, 3, 8)))
    pred["random"] = np.stack([predict(a) for a in rand])
    pred["spectral_rotation"] = np.stack([predict(a) for a in rotations(head, rotate)])
    return pred


def write(name, rows):
    with (OUT / name).open("w", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerows(rows)


def main():
    original = verify_and_read()
    heads = load(0)
    gaussian, rotate = np.random.default_rng(2027), np.random.default_rng(2028)
    people = []
    draws = [["subject", "method", "draw", "correct", "trials", "accuracy_pct"]]
    for s, head in enumerate(heads, 1):
        pred = run_one(s, head, original, gaussian, rotate)
        results = {}
        for m, predictions in pred.items():
            counts = (predictions == Y).sum(axis=1)
            results[m] = 100 * counts.mean() / len(Y)
            for draw, count in enumerate(counts, 1):
                draws.append([s, m, draw, count, len(Y), 100 * count / len(Y)])
        people.append(results)
    methods = list(people[0])
    x = np.array([[p[m] for m in methods] for p in people])
    write("subjects.csv", [["subject", *methods]] + [[i, *row] for i, row in enumerate(x, 1)])
    write("draws.csv", draws)
    rows = [["method", "mean_pct", "sd_pp", "WSP_minus_method_pp",
             "WSP_wins", "ties", "WSP_losses", "draws_per_subject"]]
    for name, values in zip(methods, x.T):
        d = x[:, 0] - values
        n = REPEATS if name in ("random", "spectral_rotation") else 1
        rows.append([name, values.mean(), values.std(ddof=1), d.mean(), (d>1.e-9).sum(),
                     (np.abs(d)<=1.e-9).sum(), (d < -1.e-9).sum(), n])
    write("summary.csv", rows)
    print("Verified 1440 predictions each for WSP, white, formula.")
    for method, mean, sd, delta, wins, ties, losses, n in rows[1:]:
        print(f"{method:20} {mean:8.4f}  SD {sd:7.4f}  WSP minus {delta:+8.4f}"
              f"  W/T/L {wins}/{ties}/{losses}")


if __name__ == "__main__":
    main()
