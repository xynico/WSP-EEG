"""Exact one-to-one permutation test of subject identity in v3, original 1 s split."""
from pathlib import Path
from itertools import islice, permutations
from math import factorial
import csv
import hashlib
import json
import numpy as np

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parents[1] / "12JFPM" / "v3" / "original.csv"
N, TRIALS = 10, 144
LABELS = [f"S{i+1}" for i in range(N)]


def save_csv(name, header, rows):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


def read_counts():
    # Every test participant must have exactly the same trials across all donors.
    hits = np.full((N, N, 12, 12), -1, dtype=np.int8)
    with SOURCE.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if r["window"] != "1" or r["method"] not in ("direct", "swap"):
                continue
            s, d, b, y, p = (int(r[k]) for k in
                             ("subject", "donor", "block", "true_class", "predicted_class"))
            assert r["fold"] == "0" and (s == d) == (r["method"] == "direct")
            assert 1 <= s <= N and 1 <= d <= N and 4 <= b <= 15
            assert 1 <= y <= 12 and 1 <= p <= 12
            key = s-1, d-1, b-4, y-1
            assert hits[key] == -1, ("Duplicate prediction", key)
            hits[key] = int(y == p)
    assert not (hits == -1).any(), "Incomplete trial grid"
    return hits.sum(axis=(2, 3))


def exact_histogram(counts):
    # Enumerate each bijection once. Integer hits give exact comparisons even for ties.
    histogram = np.zeros(N * TRIALS + 1, dtype=np.int64)
    assignments = permutations(range(N))
    while batch := list(islice(assignments, 65536)):
        selected = np.asarray(batch, dtype=np.int8)
        totals = counts[np.arange(N), selected].sum(axis=1)
        histogram += np.bincount(totals, minlength=len(histogram))
    assert histogram.sum() == factorial(N)
    assert histogram @ np.arange(len(histogram)) == factorial(N-1) * counts.sum()
    return histogram


def main():
    counts = read_counts()
    matrix = counts * 100. / TRIALS
    save_csv("matrix.csv", ["recipient", *LABELS],
             ([s, *row] for s, row in zip(LABELS, matrix)))
    own = counts.diagonal()
    wins = (counts < own[:, None]).sum(1)
    losses = (counts > own[:, None]).sum(1)
    ties = N - 1 - wins - losses
    swap = (counts.sum(1) - own) * 100. / ((N-1) * TRIALS)
    ranks = losses + 1
    midranks = ranks + ties / 2
    save_csv("ranks.csv",
             ["recipient", "self_pct", "swap_mean_pct", "gain_pp", "self_rank",
              "self_midrank", "self_wins", "self_ties", "self_losses"],
             zip(LABELS, matrix.diagonal(), swap, matrix.diagonal()-swap,
                 ranks, midranks, wins, ties, losses))
    hist = exact_histogram(counts)
    save_csv("permutation_histogram.csv", ["total_correct", "assignments"],
             ((k, hist[k]) for k in np.flatnonzero(hist)))
    obs = int(own.sum())
    at_least = int(hist[obs:].sum())
    stats = dict(
        source="12JFPM/v3/original.csv", sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        window_s=1, trials_per_pair=TRIALS, recipients=N,
        observed_correct=obs, observed_trials=N*TRIALS, observed_mean_pct=100*obs/(N*TRIALS),
        mean_swap_pct=float(swap.mean()), mean_gain_pp=float((matrix.diagonal()-swap).mean()),
        null_mean_pct=float(matrix.mean()), permutations=factorial(N),
        strictly_higher=int(hist[obs+1:].sum()), equal=int(hist[obs]),
        at_least=at_least, exact_one_sided_p=at_least/factorial(N),
        best_assignment_correct=int(np.flatnonzero(hist)[-1]),
        identity_rank=1+int(hist[obs+1:].sum()),
        self_unique_best=int(((ranks == 1) & (ties == 0)).sum()),
        self_tied_best=int(((ranks == 1) & (ties > 0)).sum()),
        self_not_best=int((ranks > 1).sum()), mean_self_midrank=float(midranks.mean()),
        self_better_than_other_mean=int((matrix.diagonal() > swap).sum()),
        pairwise_wins=int(wins.sum()), pairwise_ties=int(ties.sum()), pairwise_losses=int(losses.sum()))
    text = json.dumps(stats, indent=2)
    (OUT / "matching.json").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
