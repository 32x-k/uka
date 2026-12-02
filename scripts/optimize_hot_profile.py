#!/usr/bin/env python3
"""Co-occurrence / cold-wait-aware hot-expert profile optimizer for uka.

Reads an --expert-trace CSV plus the current qwen38_hot.bin (flat uint64
[n_layers * n_experts] frequency counts, row-major by layer), and writes a new
profile that blends:

  * original historical frequency (p_orig)
  * decode-time selection frequency observed in the trace (p_sel)
  * a cold-wait-reduction score (p_credit): for every trace step, each cold
    expert earns credit proportional to the latency it removes if promoted
    (18 us per cold expert + the 35 us sync constant, split across the cold
    set so experts that are the *last* 1-2 cold experts of a step earn the
    full/shared sync bonus).  Co-occurring cold pairs therefore pull each
    other into the hot set together.

Per-layer counts are renormalized to the original per-layer total, so the
engine's own latency-aware slot allocator re-derives layer_n_hot from the
blended distribution exactly as it does for the raw profile.
"""
import argparse, csv, math, sys
import numpy as np

SYNC_US = 35.0    # 8060S cross-device sync stall when c > 0
EXPERT_US = 18.0  # incremental cost per cold expert on the 8060S path
HOT_US = 4.0      # per-expert cost on the R9700 path


def layer_lat(ph, K):
    """Exact replica of engine.cpp's binomial critical-path expectation."""
    ph = min(max(ph, 0.0), 1.0)
    pc = 1.0 - ph
    e = 0.0
    pc_pow = 1.0
    for c in range(K + 1):
        pr = math.comb(K, c) * pc_pow * ph ** (K - c)
        t_r = (K - c) * HOT_US
        t_8 = (SYNC_US + c * EXPERT_US) if c > 0 else 0.0
        e += pr * max(t_r, t_8)
        pc_pow *= pc
    return e


def alloc_layer_n_hot(counts, hot_per_layer, K):
    """Replica of engine.cpp's greedy marginal-latency slot allocation."""
    n_layers, n_exp = counts.shape
    cum = np.zeros((n_layers, n_exp + 1))
    for l in range(n_layers):
        sc = np.sort(counts[l])[::-1].astype(float)
        tot = sc.sum()
        if tot <= 0.0:
            tot = 1.0
        acc = 0.0
        for r in range(n_exp):
            acc += sc[r] / tot
            cum[l][r + 1] = min(1.0, acc)
    nh = np.zeros(n_layers, dtype=int)
    gain = np.array([layer_lat(cum[l][0], K) - layer_lat(cum[l][1], K)
                     for l in range(n_layers)])
    for _ in range(n_layers * hot_per_layer):
        bl = int(np.argmax(gain))
        nh[bl] += 1
        gain[bl] = (layer_lat(cum[bl][nh[bl]], K) - layer_lat(cum[bl][nh[bl] + 1], K)
                    if nh[bl] < n_exp else -1e18)
    return nh, cum


def hot_sets(counts, nh):
    return [set(np.argsort(-counts[l], kind="stable")[:nh[l]])
            for l in range(counts.shape[0])]


def eval_trace(dec_rows, counts, nh, K):
    hot = hot_sets(counts, nh)
    kcs = []
    covered = 0
    for l, eids in dec_rows:
        c = sum(1 for e in eids if e not in hot[l])
        kcs.append(c)
        covered += K - c
    n = len(dec_rows)
    return {
        "coverage": covered / (n * K),
        "mean_cold": float(np.mean(kcs)),
        "stall_free": sum(1 for x in kcs if x == 0) / n,
        "exp_lat_us": float(np.mean([SYNC_US + x * EXPERT_US if x else (K - x) * HOT_US
                                     for x in kcs])),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trace", default="/tmp/calib_trace.csv")
    ap.add_argument("--orig", default="/tmp/qwen38_hot.bin.orig")
    ap.add_argument("--out", required=True,
                    help="output profile path — never defaults to a shared "
                         "file; pass the learned sink "
                         "(qwen38_hot.learned.bin) or an explicit new path")
    ap.add_argument("--n-layers", type=int, default=48)
    ap.add_argument("--n-experts", type=int, default=512)
    ap.add_argument("--hot-per-layer", type=int, default=165)
    ap.add_argument("--k-used", type=int, default=10)
    ap.add_argument("--w-orig", type=float, default=0.20,
                    help="blend weight for historical counts")
    ap.add_argument("--w-sel", type=float, default=0.70,
                    help="blend weight for trace selection frequency")
    ap.add_argument("--w-credit", type=float, default=0.10,
                    help="blend weight for cold-wait elimination credit")
    ap.add_argument("--prefill-weight", type=float, default=0.0,
                    help="scale factor applied to prefill/verify rows (0=ignore)")
    ap.add_argument("--sync-us", type=float, default=SYNC_US)
    ap.add_argument("--expert-us", type=float, default=EXPERT_US)
    args = ap.parse_args()

    orig = np.fromfile(args.orig, dtype="<u8").astype(np.float64)
    n = args.n_layers * args.n_experts
    if orig.size != n:
        sys.exit(f"orig profile has {orig.size} counts, expected {n}")
    orig = orig.reshape(args.n_layers, args.n_experts)

    sel = np.zeros_like(orig)
    credit = np.zeros_like(orig)
    pair_cooccur = {}
    dec_rows, dec_sel_rows = [], []
    w_pref = args.prefill_weight

    with open(args.trace) as f:
        for r in csv.reader(f):
            if not r or r[0] == "mode":
                continue
            mode, l = r[0], int(r[3])
            eids = [int(x) for x in r[8].split(";") if x]
            if mode == "decode":
                dec_sel_rows.append((l, eids))
            elif w_pref > 0.0 and mode in ("prefill", "verify"):
                dec_sel_rows.append((l, eids))
            if mode != "decode":
                continue
            dec_rows.append((l, eids))
            for e in eids:
                sel[l][e] += 1.0

    if not dec_rows:
        sys.exit("no decode rows in trace")

    # Reconstruct baseline placement to identify the cold set of every step.
    K = args.k_used
    nh0, _ = alloc_layer_n_hot(orig, args.hot_per_layer, K)
    hot0 = hot_sets(orig, nh0)
    for l, eids in dec_rows:
        cold = [e for e in eids if e not in hot0[l]]
        c = len(cold)
        if c == 0:
            continue
        for e in cold:
            w = args.expert_us
            if c == 1:
                w += args.sync_us            # last cold expert owns the whole stall
            elif c == 2:
                w += args.sync_us / 2.0      # shared sync: promote the pair together
            credit[l][e] += w
        if c == 2:
            pair = tuple(sorted(cold))
            pair_cooccur[pair] = pair_cooccur.get(pair, 0) + 1

    # Blend per-layer probability shares, then rescale to original counts.
    def share(x):
        s = x.sum(axis=1, keepdims=True)
        s[s == 0] = 1.0
        return x / s

    q = (args.w_orig * share(orig) + args.w_sel * share(sel)
         + args.w_credit * share(credit))
    q /= q.sum(axis=1, keepdims=True)
    new = np.round(q * orig.sum(axis=1, keepdims=True)).astype("<u8")

    nh1, _ = alloc_layer_n_hot(new.astype(np.float64), args.hot_per_layer, K)
    m0 = eval_trace(dec_rows, orig, nh0, K)
    m1 = eval_trace(dec_rows, new.astype(np.float64), nh1, K)

    moved = 0
    hot1 = hot_sets(new.astype(np.float64), nh1)
    for l in range(args.n_layers):
        moved += len(hot1[l] - hot0[l])

    print(f"baseline placement : nh {nh0.min()}-{nh0.max()} | "
          f"cov {100*m0['coverage']:.1f}% | mean cold {m0['mean_cold']:.2f} | "
          f"stall-free {100*m0['stall_free']:.1f}% | E[lat] {m0['exp_lat_us']:.0f}us")
    print(f"new placement      : nh {nh1.min()}-{nh1.max()} | "
          f"cov {100*m1['coverage']:.1f}% | mean cold {m1['mean_cold']:.2f} | "
          f"stall-free {100*m1['stall_free']:.1f}% | E[lat] {m1['exp_lat_us']:.0f}us")
    print(f"hot-set churn      : {moved} experts promoted across all layers")
    if pair_cooccur:
        top = sorted(pair_cooccur.items(), key=lambda kv: -kv[1])[:8]
        print("top cold pairs     : " + ", ".join(
            f"L?({a},{b})x{n}" for (a, b), n in top))

    new.tofile(args.out)
    print(f"wrote {args.out} ({new.size} u64 counts)")


if __name__ == "__main__":
    main()
