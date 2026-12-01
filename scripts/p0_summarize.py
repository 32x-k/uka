"""Validate and summarize P0 collection logs as JSON."""
import argparse
from collections import Counter
import csv
import json
import math
from pathlib import Path
import re
from statistics import mean, median

ARCHES = ("gfx1201", "gfx1151")
DOMAINS = ("code", "ja", "en")
GLOBAL_M = (1, 4, 6, 8)
LOCAL_M = (1, 2, 4, 6, 8, 16)
LAYERS = 48
EXPERTS = 512
TOP_K = 10


def records(path, tag):
    with path.open() as stream:
        for line in stream:
            if line.startswith(tag + " "):
                yield line.split()[1:]


def routing(path, requested):
    trace = []
    current = []
    for pos, layer, m, k, *ids in records(path, "P0_ROUTE"):
        pos, layer, m, k = map(int, (pos, layer, m, k))
        ids = list(map(int, ids))
        if (layer != len(current) or k != TOP_K or not 1 <= m <= requested
                or len(ids) != m * k or any(not 0 <= x < EXPERTS for x in ids)
                or any(len(set(ids[i:i + k])) != k for i in range(0, len(ids), k))):
            raise ValueError(f"invalid router record in {path}: {pos=}, {layer=}, {m=}")
        if current and (pos, m) != current[0][:2]:
            raise ValueError(f"inconsistent verify round in {path}")
        counts = Counter(ids)
        multiplicity = Counter(counts.values())
        current.append((pos, m, len(counts), [multiplicity[i] for i in range(1, 5)]
                        + [sum(n for i, n in multiplicity.items() if i >= 5)]))
        if len(current) == LAYERS:
            trace.extend(current)
            current = []
    if current or not trace:
        raise ValueError(f"partial or missing trace in {path}")
    return trace


def summarize_routes(rows):
    hist = [sum(col) for col in zip(*(r[3] for r in rows))]
    pairs = sum(m * TOP_K for _, m, _, _ in rows)
    unique = sum(hist)
    counts = [r[2] for r in rows]
    return dict(layer_samples=len(rows), rounds=len(rows) // LAYERS, pairs=pairs,
                unique_mean=mean(counts), unique_min=min(counts), unique_max=max(counts),
                overlap_ratio=1 - unique / pairs, local_m_counts=hist,
                local_m_fractions=[n / unique for n in hist])


def gemm(work):
    rows = []
    for arch in ARCHES:
        for device, shape, kernel, m, n, k, bits_x2, size, us, bw in records(
                work / f"gemm-{arch}.log", "GEMM"):
            if device != arch or not all(math.isfinite(float(x)) and float(x) > 0 for x in (us, bw)):
                raise ValueError("invalid GEMM sample")
            rows.append(dict(arch=device, projection=shape, kernel=kernel, local_m=int(m),
                             n=int(n), k=int(k), bpw=int(bits_x2) / 2, weight_bytes=int(size),
                             mean_us=float(us), effective_gbps=float(bw)))
        projections = {row["projection"] for row in rows if row["arch"] == arch}
        expected = {(p, "gemv_f16", m) for p in projections for m in LOCAL_M if m <= 8}
        expected |= {(p, "wmma", m) for p in projections for m in (8, 16)}
        actual = [(r["projection"], r["kernel"], r["local_m"]) for r in rows if r["arch"] == arch]
        if len(projections) != 5 or set(actual) != expected or len(actual) != len(expected):
            raise ValueError(f"incomplete or duplicate GEMM matrix for {arch}")
    return rows


def transfers(work):
    path = work / "rtt.log"
    peer = [dict(start=src, other=dst, can_access=[int(a), int(b)], enable_status=[int(c), int(d)])
            for src, dst, a, b, c, d in records(path, "PEER")]
    rows = [dict(start=src, other=dst, method=method, m=int(m), outbound_bytes=int(send),
                 return_bytes=int(recv), p50_us=float(p50), p95_us=float(p95),
                 effective_gbps=float(bw))
            for src, dst, method, m, send, recv, p50, p95, bw in records(path, "RTT")]
    if {(p["start"], p["other"]) for p in peer} != {ARCHES, ARCHES[::-1]} or len(peer) != 2:
        raise ValueError("missing peer capability records")
    expected = set()
    for p in peer:
        methods = ["host_staged"]
        if all(p["can_access"]) and not any(p["enable_status"]):
            methods.append("peer")
        expected.update((p["start"], p["other"], method, m, 5120 * m, factor * 5120 * m)
                        for method in methods for m in range(1, 17) for factor in (1, 2))
    keys = ("start", "other", "method", "m", "outbound_bytes", "return_bytes")
    if {tuple(r[k] for k in keys) for r in rows} != expected or len(rows) != len(expected):
        raise ValueError("incomplete or duplicate RTT matrix")
    if any(not 0 < r["p50_us"] <= r["p95_us"] < math.inf or not 0 < r["effective_gbps"] < math.inf
           for r in rows):
        raise ValueError("invalid RTT sample")
    return peer, rows


def counters(work, raw=False):
    measured = []
    arches = ("gfx1201",) if raw else ARCHES
    for arch in arches:
        directory = f"counters-raw-{arch}" if raw else f"counters-{arch}"
        files = list((work / directory).rglob("*_counter_collection.csv"))
        if len(files) != 1:
            raise ValueError(f"expected a single profiler capture for {arch}, got {len(files)}")
        values = {}
        resources = {}
        with files[0].open(newline="") as handle:
            for row in csv.DictReader(handle):
                kernel = row["Kernel_Name"]
                if not kernel.startswith(("uka::", "void uka::")):
                    continue
                key = (kernel, row["Counter_Name"])
                values.setdefault(key, []).append(float(row["Counter_Value"]))
                resources[kernel] = dict(
                    vgpr=int(row["VGPR_Count"]), sgpr=int(row["SGPR_Count"]),
                    lds_bytes=int(row["LDS_Block_Size"]), scratch_bytes=int(row["Scratch_Size"]),
                )
        expected = {"SQ_WAVES_sum", "VALUInsts", "L2CacheHit", "LDSBankConflict"}
        if raw:
            expected = {"SQ_WAVES_sum", "SQ_INSTS_VALU", "SQ_INSTS_LDS"}
        if not values or any({c for k, c in values if k == kernel} != expected for kernel in resources):
            raise ValueError(f"incomplete profiler counters for {arch}")
        for (kernel, counter), samples in sorted(values.items()):
            if len(samples) != 3 or not all(map(math.isfinite, samples)):
                raise ValueError(f"unexpected profiler samples for {arch} {kernel} {counter}")
            measured.append(dict(arch=arch, kernel=kernel, counter=counter, samples=len(samples),
                                 median=median(samples), minimum=min(samples), maximum=max(samples),
                                 **resources[kernel]))
    return measured


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--routing-job", required=True)
    parser.add_argument("--micro-job", required=True)
    parser.add_argument("--counters-job", required=True)
    parser.add_argument("--raw-counters-job")
    args = parser.parse_args()
    peers, rtt = transfers(args.work)
    result = dict(base_commit="c3757bb", model="Qwen3.8-Flash-Next-exl3", kv="int8",
                  temperature=0, hot_uniform=True, hot_experts_per_layer=400,
                  tokens_requested=64, gemm_iterations=500, rtt_iterations=500,
                  jobs=dict(routing=args.routing_job, micro=args.micro_job, counters=args.counters_job),
                  gemm=gemm(args.work), peer_capabilities=peers, rtt=rtt,
                  counters=counters(args.work), routing=[])
    if args.raw_counters_job:
        result["jobs"]["raw_counters"] = args.raw_counters_job
        result["raw_counters"] = counters(args.work, raw=True)
    placements = set()
    for m in GLOBAL_M:
        pooled = []
        for domain in DOMAINS:
            path = args.work / f"route-{domain}-{m}.log"
            log = path.read_text()
            placement = re.search(r"placement fingerprint=([a-f0-9]+)", log)
            prompt = re.search(r"Prompt tokens: (\d+)", log)
            if not placement or not prompt:
                raise ValueError(f"missing run metadata in {path}")
            placements.add(placement[1])
            if m == 1 and "EXL3 M=1 decode graphs enabled" not in log:
                raise ValueError(f"M=1 decode graph did not activate in {path}")
            trace = routing(path, m)
            stdout = path.with_suffix(".out").read_text()
            decode = re.search(r"Decode\s*:\s*(\d+) tok", stdout)
            rounds = re.search(r"DForkTree: (\d+) steps, accepted (\d+)/(\d+) drafts", stdout)
            if not decode or (m > 1 and not rounds):
                raise ValueError(f"missing generation summary in {path.with_suffix('.out')}")
            expected_rounds = int(rounds[1]) if rounds else int(decode[1]) - 1
            if len(trace) != expected_rounds * LAYERS:
                raise ValueError(f"missing routing rounds in {path}")
            rows = [r for r in trace if r[1] == m]
            if not rows:
                raise ValueError(f"no rounds with requested width in {path}")
            pooled.extend(rows)
            actual = Counter(r[1] for r in trace[::LAYERS])
            result["routing"].append(dict(domain=domain, global_m=m,
                                          prompt_tokens=int(prompt[1]), placement=placement[1],
                                          generated_tokens=int(decode[1]), traced_rounds_by_actual_m=actual,
                                          accepted_drafts=int(rounds[2]) if rounds else None,
                                          proposed_drafts=int(rounds[3]) if rounds else None,
                                          **summarize_routes(rows)))
        result["routing"].append(dict(domain="all", global_m=m, **summarize_routes(pooled)))
    if len(placements) != 1:
        raise ValueError("routing runs used different hot placements")
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
