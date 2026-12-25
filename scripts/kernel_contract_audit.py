"""Compare one AMDGPU symbol per file. Exit 0 = no observed difference,
1 = difference, 2 = inconclusive input or tool error. Never grants parity.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

LABEL = re.compile(r"^\s*(?:[0-9a-fA-F]+\s+<(.+)>|([.$\w]+)):\s*$")
OP = re.compile(r"^\s*(?:[\da-fA-F]+:\s+)?((?:v_|ds_|s_)[\w.]+)\b")
WATCH = re.compile(r"(?:v_(?:pk_|dual_|s_)?|s_)(?:fma|mad|mac|dot|wmma|mfma|add|sub|mul|"
                   r"max|min|cvt|exp|ldexp|rnd|log|rsq|rcp|permlane|perm|readlane|writelane)|"
                   r"ds_(?:b?permute|swizzle|read|write|load|store)|s_barrier")
LIMITS = ("UNVERIFIED: hardware parity required for operand dataflow, dynamic "
          "reduction order, FP modes, NaNs, signed zero, rounding, Hadamard, "
          "kernel output bits and greedy 256/256")


def read(path, tool):
    data = path.read_bytes()
    if not data.startswith(b'\x7fELF'):
        return data.decode()
    result = subprocess.run([tool, '-d', str(path.resolve())], check=True,
                            text=True, capture_output=True, timeout=120)
    if result.stderr.strip():
        raise ValueError(result.stderr)
    return result.stdout


def trace(source, symbol):
    active = symbol is None
    found = False
    ops = []
    for line in source.splitlines():
        line = line.split('//')[0].split(';')[0].strip()
        label = LABEL.fullmatch(line)
        if label:
            name = label[1] or label[2]
            if name.startswith('.L') or '+0x' in name:
                continue
            if symbol is not None:
                active = name == symbol
                if active and found:
                    raise ValueError(f'ambiguous symbol {symbol}')
                found |= active
            elif found:
                raise ValueError('multiple symbols, specify --symbol')
            else:
                found = True
            continue
        if not active:
            continue
        # LLVM prints both operations of a VOPD instruction on one line.
        for part in line.split('::'):
            match = OP.match(part)
            if not match or not (WATCH.match(match[1]) or 'dpp' in part):
                continue
            if re.match(r'[vs]_(?:add|sub|mul).*_[iu]\d+', match[1]) and 'dpp' not in part:
                continue
            # Register allocation alone may cause a difference.
            ops.append(' '.join(part[match.start(1):].split()))
    if not ops:
        raise ValueError(f'no monitored instructions for {symbol or "input"}')
    return ops


def first_difference(a, b):
    if a == b:
        return None
    i = next((i for i, pair in enumerate(zip(a, b)) if pair[0] != pair[1]),
             min(len(a), len(b)))
    return dict(index=i, reference=a[i:i+1], candidate=b[i:i+1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('candidate', type=Path)
    parser.add_argument('--symbol', help='exact reference label (defaults to whole single-symbol file)')
    parser.add_argument('--candidate-symbol', help='defaults to --symbol')
    parser.add_argument('--objdump', default='llvm-objdump')
    args = parser.parse_args()
    try:
        a = trace(read(args.reference, args.objdump), args.symbol)
        b = trace(read(args.candidate, args.objdump), args.candidate_symbol or args.symbol)
    except (ValueError, OSError, subprocess.SubprocessError) as exc:
        parser.error(f'{exc}. {LIMITS}')
    ref_ops = [x.split()[0] for x in a]
    cand_ops = [x.split()[0] for x in b]
    print(json.dumps(dict(reference=Counter(ref_ops), candidate=Counter(cand_ops),
                          first_difference=first_difference(a, b),
                          first_opcode_difference=first_difference(ref_ops, cand_ops),
                          limitations=LIMITS), indent=2))
    return int(a != b)


if __name__ == '__main__':
    raise SystemExit(main())
