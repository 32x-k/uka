"""Score full-vocabulary Glimmer logits with paired, stratified block intervals."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

FULL_SHA = "cbb10a210e649b0b76a5b1708d99893fa7bb94c7b54fad36a7b9475cb53d68ad"
VOCAB = 202048
LABELS = ("IB", "II", "PB", "ZB", "ZI")


def load_ids(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != FULL_SHA:
        raise ValueError("unexpected full.ids digest")
    x = np.loadtxt(path, dtype=np.int32)
    if x.shape != (22, 513) or x.min() < 0 or x.max() >= VOCAB:
        raise ValueError("invalid ID blocks")
    return x[:, 1:].reshape(-1)


def score(reference, candidate, labels):
    if (reference.shape != candidate.shape or reference.ndim != 2 or
            len(reference) != len(labels) or not len(labels) or
            labels.min() < 0 or labels.max() >= reference.shape[1]):
        raise ValueError("invalid logit or label shape")

    def logp(logits):
        if not np.isfinite(logits).all():
            raise ValueError("nonfinite logits")
        x = logits.astype(np.float64)
        x -= x.max(axis=1, keepdims=True)
        return x - np.log(np.exp(x).sum(axis=1, keepdims=True))

    p = logp(reference)
    q = p if candidate is reference else logp(candidate)
    i = np.arange(len(labels))
    ref_nll, nll = -p[i, labels], -q[i, labels]
    kl = (np.exp(p) * (p - q)).sum(axis=1)
    if kl.min() < -1e-10:
        raise ValueError("negative KL")
    return np.column_stack((nll, q.argmax(1) == p.argmax(1), kl, nll - ref_nll))


def intervals(rows):
    blocks = rows.reshape(22, 512, 4).mean(axis=1)
    rng = np.random.default_rng(42)
    wiki = rng.integers(0, 16, (10000, 16))
    code = rng.integers(16, 22, (10000, 6))
    result = {}
    for name, values, index in (("wiki", blocks[:16], wiki), ("code", blocks[16:], code),
                                ("all", blocks, np.hstack((wiki, code)))):
        draws = blocks[index].mean(axis=1)
        estimates = np.vstack((values.mean(axis=0), np.quantile(draws, [.025, .975], axis=0)))
        result[name] = dict(zip(("nll", "top1", "kl", "delta_nll"), estimates.T.tolist()))
        result[name]["ppl"] = np.exp(estimates[:, 0]).tolist()
    return result


def evaluate(ids, folder, label):
    y = load_ids(ids)

    def read(key):
        path = folder / (key + ".f32")
        if path.stat().st_size != len(y) * VOCAB * 4:
            raise ValueError(f"incorrect byte count in {path}")
        return np.memmap(path, dtype="<f4", mode="r", shape=(len(y), VOCAB))

    ref = read("IB")
    target = ref if label == "IB" else read(label)

    def batch(i):
        s = slice(i, i + 16)
        a = ref[s]
        return score(a, a if ref is target else target[s], y[s])

    with ThreadPoolExecutor(4) as pool:
        rows = np.vstack(list(pool.map(batch, range(0, len(y), 16))))
    if rows.shape != (11264, 4) or not np.isfinite(rows).all():
        raise ValueError("incomplete scores")
    result = intervals(rows)
    with (folder / (label + ".csv")).open("x") as f:
        np.savetxt(f, rows, delimiter=",", header="nll,match,kl,delta_nll")
    with (folder / (label + ".json")).open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
    print(label, result["all"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ids", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("label", choices=LABELS)
    args = parser.parse_args()
    evaluate(args.ids, args.folder, args.label)
