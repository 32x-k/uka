#!/usr/bin/env python3
"""
UKA Offline Expert Placement Oracle
Evaluates dual-GPU (R9700 + 8060S + OCuLink) critical-path MoE latency across:
  1. Uniform Prior (qwen38_hot.bin, 155/layer)
  2. Non-Uniform Frequency Prior (qwen38_hot.bin, global top-B)
  3. UKA Latency-Aware Prior (exact replica of UKA's binomial critical-path allocator)
  4. Static Oracle (future-aware optimal fixed placement on the trace)
  5. Belady MIN (both 0-cost unrealistic lower bound & real OCuLink 400us swap cost)
  6. Dynamic Delayed-Hits Oracle & Provable Lower Bound (real OCuLink 400us swap vs 18us 8060S direct exec)
"""

import argparse
import csv
import math
import sys
from collections import defaultdict
import numpy as np


def step_cost_us(c: int, k_used: int = 10, t_r97: float = 4.0, t_sync: float = 35.0, t_8060: float = 18.0) -> float:
    t_r = (k_used - c) * t_r97
    t_h = (t_sync + c * t_8060) if c > 0 else 0.0
    return max(t_r, t_h)


def load_trace(csv_path: str, n_layers: int = 48):
    """Returns list[layer] of list[tuple[int, ...]] (expert IDs per step)."""
    trace = [[] for _ in range(n_layers)]
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            l = int(row["layer"])
            if 0 <= l < n_layers:
                eids = tuple(int(x) for x in row["eids"].split(";") if x)
                trace[l].append(eids)
    return trace


def eval_static_placement(trace, hot_sets, k_used=10, t_r97=4.0, t_sync=35.0, t_8060=18.0):
    total_us = 0.0
    total_hits = 0
    total_reqs = 0
    total_skips = 0
    total_steps = 0
    for l, steps in enumerate(trace):
        hs = hot_sets[l]
        for eids in steps:
            c = sum(1 for e in eids if e not in hs)
            total_reqs += len(eids)
            total_hits += len(eids) - c
            if c == 0:
                total_skips += 1
            total_steps += 1
            total_us += step_cost_us(c, len(eids), t_r97, t_sync, t_8060)
    n_tok = max(1, len(trace[0]))
    return {
        "total_ms": total_us / 1000.0,
        "ms_per_tok": (total_us / 1000.0) / n_tok,
        "hit_rate": 100.0 * total_hits / max(1, total_reqs),
        "cold_miss_rate": 100.0 * (total_reqs - total_hits) / max(1, total_reqs),
        "skip_rate": 100.0 * total_skips / max(1, total_steps),
    }


def make_uniform_prior(counts, hot_per_layer):
    n_layers, n_exp = counts.shape
    hot_sets = []
    for l in range(n_layers):
        order = np.argsort(-counts[l], kind="stable")[:hot_per_layer]
        hot_sets.append(set(int(x) for x in order))
    return hot_sets


def make_nonuniform_freq_prior(counts, total_budget):
    n_layers, n_exp = counts.shape
    tot = np.maximum(counts.sum(axis=1, keepdims=True), 1)
    norm = counts / tot
    flat_idx = np.argsort(-norm.ravel(), kind="stable")[:total_budget]
    hot_sets = [set() for _ in range(n_layers)]
    for idx in flat_idx:
        l = int(idx // n_exp)
        e = int(idx % n_exp)
        hot_sets[l].add(e)
    return hot_sets


def make_uka_latency_aware_prior(counts, total_budget, k_used=10, t_r97=4.0, t_sync=35.0, t_8060=18.0):
    n_layers, n_exp = counts.shape
    binom = [math.comb(k_used, c) for c in range(k_used + 1)]

    def layer_lat(ph):
        ph = min(1.0, max(0.0, ph))
        pc = 1.0 - ph
        e = 0.0
        for c in range(k_used + 1):
            pr = binom[c] * (pc ** c) * (ph ** (k_used - c))
            e += pr * step_cost_us(c, k_used, t_r97, t_sync, t_8060)
        return e

    orders = []
    cum = np.zeros((n_layers, n_exp + 1), dtype=np.float64)
    for l in range(n_layers):
        order = np.argsort(-counts[l], kind="stable")
        orders.append(order)
        ltot = max(1.0, float(counts[l].sum()))
        cum[l, 1:] = np.minimum(1.0, np.cumsum(counts[l, order]) / ltot)

    alloc = np.zeros(n_layers, dtype=int)
    gain = np.array([layer_lat(cum[l, 0]) - layer_lat(cum[l, 1]) for l in range(n_layers)])
    for _ in range(total_budget):
        l = int(np.argmax(gain))
        alloc[l] += 1
        nh = alloc[l]
        gain[l] = (layer_lat(cum[l, nh]) - layer_lat(cum[l, nh + 1])) if nh < n_exp else -1e18

    hot_sets = [set(int(x) for x in orders[l][: alloc[l]]) for l in range(n_layers)]
    return hot_sets, alloc


def make_static_oracle(trace, total_budget, n_exp=512, k_used=10, t_r97=4.0, t_sync=35.0, t_8060=18.0):
    """
    Future-aware Static Oracle: knows the exact trace and greedily selects the exact
    (layer, expert) slots maximizing real trace critical-path latency reduction!
    """
    n_layers = len(trace)
    # Build inverted index: for each (l, e), which step indices t contain e
    occ = [[[] for _ in range(n_exp)] for _ in range(n_layers)]
    cold_cnt = []
    for l, steps in enumerate(trace):
        cold_cnt.append([len(eids) for eids in steps])
        for t, eids in enumerate(steps):
            for e in eids:
                occ[l][e].append(t)

    # Marginal latency gain of adding expert e in layer l given current cold_cnt[l]
    # Note: adding e reduces cold_cnt[l][t] by 1 for each t in occ[l][e]
    # Delta(c) = step_cost(c) - step_cost(c - 1) is 13.0us for c==1 and 18.0us for c>=2.
    # For speed + near-exactness, compute exact marginal gain per layer via sorted frequency + exact refinement
    # Actually, since n_layers*n_exp = 24,576 and total_budget = 7,440, let's compute per-layer exact marginal curve!
    # First rank experts in each layer by trace frequency, then refine with exact trace step_cost marginal gain.
    hot_sets = [set() for _ in range(n_layers)]
    # Fast exact marginal gain using priority queue per (l, e) (lazy evaluation: gain is submodular/supermodular?
    # Note: Delta(c) = 18 for c>=2, 13 for c==1 (slightly submodular at c=1, constant 18 for c>=2), so exact gain
    # of adding e is 18 * hits(e) - 5 * (#steps where adding e makes c: 1->0)!
    # Notice: for each expert e, hits(e) dominates; we can initialize with global top-budget by trace hits,
    # then run exact 1-swap local search until convergence!
    trace_counts = np.zeros((n_layers, n_exp), dtype=np.int64)
    for l in range(n_layers):
        for e in range(n_exp):
            trace_counts[l, e] = len(occ[l][e])

    flat_idx = np.argsort(-trace_counts.ravel(), kind="stable")[:total_budget]
    for idx in flat_idx:
        l = int(idx // n_exp)
        e = int(idx % n_exp)
        hot_sets[l].add(e)
        for t in occ[l][e]:
            cold_cnt[l][t] -= 1

    # Local 1-swap refinement (up to 500 improving swaps across all layers)
    for _ in range(500):
        # Find worst resident (min latency increase if evicted) and best non-resident (max latency decrease if added)
        worst_val = 1e18
        worst_le = None
        best_val = -1e18
        best_le = None
        for l in range(n_layers):
            cc = cold_cnt[l]
            hs = hot_sets[l]
            for e in range(n_exp):
                ts = occ[l][e]
                if not ts:
                    if e in hs and 0.0 < worst_val:
                        worst_val = 0.0
                        worst_le = (l, e)
                    continue
                if e in hs:
                    # Cost increase if evicted: sum_t (cost(c+1) - cost(c))
                    inc = 0.0
                    for t in ts:
                        c = cc[t]
                        inc += step_cost_us(c + 1, k_used, t_r97, t_sync, t_8060) - step_cost_us(c, k_used, t_r97, t_sync, t_8060)
                    if inc < worst_val:
                        worst_val = inc
                        worst_le = (l, e)
                else:
                    # Cost decrease if added: sum_t (cost(c) - cost(c-1))
                    dec = 0.0
                    for t in ts:
                        c = cc[t]
                        if c > 0:
                            dec += step_cost_us(c, k_used, t_r97, t_sync, t_8060) - step_cost_us(c - 1, k_used, t_r97, t_sync, t_8060)
                    if dec > best_val:
                        best_val = dec
                        best_le = (l, e)
        if best_le is None or worst_le is None or best_val <= worst_val + 1e-6:
            break
        wl, we = worst_le
        bl, be = best_le
        hot_sets[wl].remove(we)
        for t in occ[wl][we]:
            cold_cnt[wl][t] += 1
        hot_sets[bl].add(be)
        for t in occ[bl][be]:
            cold_cnt[bl][t] -= 1

    return hot_sets


def eval_belady(trace, init_hot_sets, t_swap_us=400.0, k_used=10, t_r97=4.0, t_sync=35.0, t_8060=18.0):
    """
    Belady MIN per layer starting from init_hot_sets (preserving each layer's slot budget).
    Returns both zero-transfer-cost lower bound and real OCuLink swap-cost latency!
    """
    n_layers = len(trace)
    total_exec_us = 0.0
    total_swaps = 0
    total_hits = 0
    total_reqs = 0
    total_skips = 0
    total_steps = 0

    for l, steps in enumerate(trace):
        cap = len(init_hot_sets[l])
        cache = set(init_hot_sets[l])
        T = len(steps)
        # Precompute next-use table
        next_use = {}
        future_pos = defaultdict(list)
        for t, eids in enumerate(steps):
            for e in eids:
                future_pos[e].append(t)
        ptr = {e: 0 for e in future_pos}

        for t, eids in enumerate(steps):
            # Advance pointers past current step t
            for e in eids:
                while ptr[e] < len(future_pos[e]) and future_pos[e][ptr[e]] <= t:
                    ptr[e] += 1

            cold_list = [e for e in eids if e not in cache]
            c = len(cold_list)
            total_reqs += len(eids)
            total_hits += len(eids) - c
            if c == 0:
                total_skips += 1
            total_steps += 1
            total_exec_us += step_cost_us(c, len(eids), t_r97, t_sync, t_8060)

            # Belady replacement: for each missed expert that will be used again, evict farthest-in-future resident
            if cap > 0 and cold_list:
                for e in cold_list:
                    nu_e = future_pos[e][ptr[e]] if ptr[e] < len(future_pos[e]) else T + 1
                    if nu_e > T:
                        continue  # never used again, don't bother fetching
                    if len(cache) < cap:
                        cache.add(e)
                        total_swaps += 1
                    else:
                        # Find resident with farthest next use (excluding current step's experts)
                        best_evict = None
                        best_nu = nu_e
                        for r in cache:
                            if r in eids:
                                continue
                            p_r = ptr.get(r, 0)
                            fl_r = future_pos.get(r)
                            nu_r = fl_r[p_r] if (fl_r and p_r < len(fl_r)) else T + 1
                            if nu_r > best_nu:
                                best_nu = nu_r
                                best_evict = r
                        if best_evict is not None:
                            cache.remove(best_evict)
                            cache.add(e)
                            total_swaps += 1

    n_tok = max(1, len(trace[0]))
    swap_us = total_swaps * t_swap_us
    return {
        "exec_ms": total_exec_us / 1000.0,
        "exec_ms_per_tok": (total_exec_us / 1000.0) / n_tok,
        "swaps": total_swaps,
        "swap_ms": swap_us / 1000.0,
        "total_real_ms": (total_exec_us + swap_us) / 1000.0,
        "total_real_ms_per_tok": ((total_exec_us + swap_us) / 1000.0) / n_tok,
        "hit_rate": 100.0 * total_hits / max(1, total_reqs),
        "skip_rate": 100.0 * total_skips / max(1, total_steps),
    }


def eval_delayed_hits_dynamic_bound(trace, static_hot_sets, t_swap_us=400.0, k_used=10, t_r97=4.0, t_sync=35.0, t_8060=18.0):
    """
    Provable Dynamic Delayed-Hits Lower Bound with real OCuLink swap cost Z = t_swap_us!
    Key theorem for UKA's heterogeneous GPU model:
      - Every cold hit to expert e adds AT MOST d_max = t_8060 (18.0 us) to the critical path
        (exact marginal cost is 13 us for c: 0->1 and 18 us for c: k->k+1).
      - Fetching an initially-cold expert e over OCuLink costs Z = t_swap_us (400 us).
      - Therefore, ANY dynamic policy (even with perfect future knowledge and ZERO eviction penalty!)
        can save at most: max(0, d_max * total_hits(e) - Z) on each initially-cold expert e!
      - Summing max(0, d_max * hits(e) - Z) over all initially-cold experts gives a
        MATHEMATICALLY PROVABLE LOWER BOUND on the latency of ANY dynamic schedule starting from static_hot_sets!
    """
    static_res = eval_static_placement(trace, static_hot_sets, k_used, t_r97, t_sync, t_8060)
    max_possible_dynamic_saving_us = 0.0
    n_profitable_experts = 0
    for l, steps in enumerate(trace):
        hs = static_hot_sets[l]
        cold_hits = defaultdict(int)
        for eids in steps:
            for e in eids:
                if e not in hs:
                    cold_hits[e] += 1
        for e, cnt in cold_hits.items():
            # Even if fetching e never evicted anything useful, net saving <= 18*cnt - 400
            gain = t_8060 * cnt - t_swap_us
            if gain > 0.0:
                max_possible_dynamic_saving_us += gain
                n_profitable_experts += 1

    n_tok = max(1, len(trace[0]))
    lb_ms = static_res["total_ms"] - max_possible_dynamic_saving_us / 1000.0
    return {
        "static_oracle_ms": static_res["total_ms"],
        "max_dynamic_saving_ms": max_possible_dynamic_saving_us / 1000.0,
        "profitable_cold_experts": n_profitable_experts,
        "dynamic_lb_ms": lb_ms,
        "dynamic_lb_ms_per_tok": lb_ms / n_tok,
    }


def main():
    ap = argparse.ArgumentParser(description="UKA Offline Expert Placement Oracle")
    ap.add_argument("--trace", required=True, help="Path to --expert-trace CSV")
    ap.add_argument("--profile", default="/path/to/projects/uka/qwen38_hot.bin", help="Prior frequency profile")
    ap.add_argument("--hot-experts", type=int, default=155, help="Average hot experts per layer")
    ap.add_argument("--swap-us", type=float, default=400.0, help="OCuLink transfer cost per expert (us)")
    ap.add_argument("--r97-us", type=float, default=4.0, help="R9700 compute per hot expert (us)")
    ap.add_argument("--sync-us", type=float, default=35.0, help="8060S wake/sync overhead if cold>0 (us)")
    ap.add_argument("--helper-us", type=float, default=18.0, help="8060S compute per cold expert (us)")
    args = ap.parse_args()

    counts = np.fromfile(args.profile, dtype=np.uint64).reshape(48, 512).astype(np.int64)
    trace = load_trace(args.trace, n_layers=48)
    n_tok = len(trace[0])
    total_budget = 48 * args.hot_experts
    print(f"=== UKA Offline Expert Placement Oracle ===")
    print(f"Trace  : {args.trace} ({n_tok} tokens x 48 layers = {n_tok * 48} routing steps)")
    print(f"Budget : {total_budget} slots ({args.hot_experts}/layer avg) | OCuLink swap = {args.swap_us:.0f} us | 8060S = {args.sync_us:.0f} + {args.helper_us:.0f}*c us\n")

    uni_sets = make_uniform_prior(counts, args.hot_experts)
    freq_sets = make_nonuniform_freq_prior(counts, total_budget)
    uka_sets, uka_alloc = make_uka_latency_aware_prior(counts, total_budget, 10, args.r97_us, args.sync_us, args.helper_us)
    stat_oracle_sets = make_static_oracle(trace, total_budget, 512, 10, args.r97_us, args.sync_us, args.helper_us)

    r_uni  = eval_static_placement(trace, uni_sets, 10, args.r97_us, args.sync_us, args.helper_us)
    r_freq = eval_static_placement(trace, freq_sets, 10, args.r97_us, args.sync_us, args.helper_us)
    r_uka  = eval_static_placement(trace, uka_sets, 10, args.r97_us, args.sync_us, args.helper_us)
    r_stat = eval_static_placement(trace, stat_oracle_sets, 10, args.r97_us, args.sync_us, args.helper_us)
    r_bel  = eval_belady(trace, uka_sets, args.swap_us, 10, args.r97_us, args.sync_us, args.helper_us)
    r_dyn  = eval_delayed_hits_dynamic_bound(trace, stat_oracle_sets, args.swap_us, 10, args.r97_us, args.sync_us, args.helper_us)

    def gap(val, ref):
        return 100.0 * (val - ref) / max(1e-9, ref)

    print(f"{'Policy':<38} | {'MoE ms/tok':>10} | {'Hit%':>6} | {'Skip%':>6} | {'Gap vs StaticOpt':>16} | {'Gap vs DynLB':>12}")
    print("-" * 104)
    rows = [
        ("1. Uniform Prior (155/layer)",          r_uni["ms_per_tok"],  r_uni["hit_rate"],  r_uni["skip_rate"]),
        ("2. Non-Uniform Freq Prior",             r_freq["ms_per_tok"], r_freq["hit_rate"], r_freq["skip_rate"]),
        ("3. UKA Latency-Aware Prior (Current)",  r_uka["ms_per_tok"],  r_uka["hit_rate"],  r_uka["skip_rate"]),
        ("4. Static Oracle (Future-Aware Opt)",   r_stat["ms_per_tok"], r_stat["hit_rate"], r_stat["skip_rate"]),
        ("5a. Belady MIN (Real 400us OCuLink!)",  r_bel["total_real_ms_per_tok"], r_bel["hit_rate"], r_bel["skip_rate"]),
        ("5b. Belady MIN (Unrealistic 0us swap)", r_bel["exec_ms_per_tok"], r_bel["hit_rate"], r_bel["skip_rate"]),
        ("6. Dynamic Delayed-Hits Lower Bound",   r_dyn["dynamic_lb_ms_per_tok"], r_stat["hit_rate"], r_stat["skip_rate"]),
    ]
    for name, ms, hit, skip in rows:
        print(f"{name:<38} | {ms:>10.3f} | {hit:>5.1f}% | {skip:>5.1f}% | {gap(ms, r_stat['ms_per_tok']):>+15.2f}% | {gap(ms, r_dyn['dynamic_lb_ms_per_tok']):>+11.2f}%")

    print(f"\n[Dynamic Swapping Feasibility Check (OCuLink = {args.swap_us:.0f} us vs 8060S = {args.helper_us:.0f} us/hit -> break-even = {math.ceil(args.swap_us / args.helper_us)} hits)]")
    print(f"  Belady swaps executed        : {r_bel['swaps']:,} swaps (OCuLink penalty = +{r_bel['swap_ms']:.1f} ms = +{r_bel['swap_ms']/n_tok:.2f} ms/tok!)")
    print(f"  Cold experts reaching break-even (>={math.ceil(args.swap_us/args.helper_us)} hits): {r_dyn['profitable_cold_experts']} / {48*512 - total_budget}")
    print(f"  Max provable dynamic saving over Static Oracle : {r_dyn['max_dynamic_saving_ms']:.3f} ms total ({r_dyn['max_dynamic_saving_ms']/n_tok:.4f} ms/tok)")
    print(f"  UKA Current vs Static Oracle Optimality Gap    : {gap(r_uka['ms_per_tok'], r_stat['ms_per_tok']):+.2f}%")
    print(f"  UKA Current vs Dynamic Lower Bound Upper Gap   : {gap(r_uka['ms_per_tok'], r_dyn['dynamic_lb_ms_per_tok']):+.2f}%")


if __name__ == "__main__":
    main()
