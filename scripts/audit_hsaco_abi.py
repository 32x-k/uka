#!/usr/bin/env python3
"""Inventory UKA's standalone HSACOs with llvm-readelf and PyYAML."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess

import yaml


ROOT = Path(__file__).resolve().parents[1]
TARGETS = {"gfx1151": 0x4A, "gfx1201": 0x4E}
METADATA_SUBARCHS = {"gfx1151": "amdgpu11.51", "gfx1201": "amdgpu12.01"}
KINDS = {"by_value", "global_buffer"}
DYNAMIC_TAGS = {"NULL", "SYMTAB", "SYMENT", "STRTAB", "STRSZ", "HASH", "GNU_HASH"}
SYMBOL = re.compile(
    r"^[ 	]*\d+:[ 	]+([a-fA-F0-9]+)[ 	]+(\d+)[ 	]+(\w+)[ 	]+"
    r"\w+[ 	]+\w+[ 	]+(\w+)[ 	]+(\S+)", re.M
)


def compile_hsaco(source, target, path, hipcc, bundler):
    bundle = path.with_suffix(".bundle")
    commands = [
        [hipcc, "--genco", "-std=c++23", "-O3", "-DNDEBUG", "-fno-exceptions",
         "-Wno-unused-value", "-Wno-unused-result", "-Iinclude",
         "-DUKA_RDNA4_NT_WEIGHTS=1", "-DUKA_RDNA4_NT_QSA_KV=1",
         f"--offload-arch={target}", "-mcode-object-version=5",
         str(source.relative_to(ROOT)), "-o", str(bundle)],
        [bundler, "-unbundle", "-type=o", f"-targets=hipv4-amdgcn-amd-amdhsa--{target}",
         f"-input={bundle}", f"-output={path}"],
    ]
    with path.with_suffix(".build.log").open("w") as log:
        for command in commands:
            subprocess.run(command, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)


def audit(path, target, readelf):
    data = path.read_bytes()
    raw = subprocess.run(
        [readelf, "-WhSsrnd", str(path)], check=True, capture_output=True, text=True
    )
    path.with_suffix(".readelf.log").write_text(raw.stdout + raw.stderr)
    if raw.stderr:
        raise ValueError(f"{path}: llvm-readelf emitted diagnostics")
    preamble, marker, notes = raw.stdout.partition("NT_AMDGPU_METADATA (AMDGPU Metadata)")
    if not marker or marker in notes:
        raise ValueError(f"{path}: expected one AMDGPU metadata note")
    note = yaml.safe_load(notes[notes.index("---"):notes.index("...") + 3])
    kernels = note["amdhsa.kernels"]
    if not kernels:
        raise ValueError(f"{path}: empty kernel inventory")

    symbols = {}
    undefined = set()
    for address, size, kind, section, name in SYMBOL.findall(preamble):
        if section == "UND":
            undefined.add(name)
        else:
            symbols.setdefault(name, set()).add((int(address, 16), int(size), kind, section))
    descriptors = {name for name in symbols if name.endswith(".kd")}
    if descriptors != {k[".symbol"] for k in kernels} or len(descriptors) != len(kernels):
        raise ValueError(f"{path}: descriptor and metadata inventories differ")

    abi = data[8]
    flags = int.from_bytes(data[48:52], "little")
    elf_ok = (data[:8] == b"\x7fELF\x02\x01\x01\x40"
              and data[16:20] == b"\x03\x00\xe0\x00")
    relocations = re.findall(r"^(?:Relocation section |.*\bR_AMDGPU_\w+).*$", preamble, re.M)
    no_relocations = "There are no relocations in this file." in preamble
    dynamic_tags = set(re.findall(r"^\s+0x[\da-f]+\s+\((\w+)\)", preamble, re.M))
    needed = re.findall(r"\(NEEDED\)\s+.*?\[(.*?)\]", preamble)
    unknown_tags = dynamic_tags - DYNAMIC_TAGS
    object_checks = {
        "amdgpu_hsa_elf64_le_dyn": elf_ok,
        "cov5": abi == 3,
        "exact_target": flags == TARGETS[target] and
        note.get("amdhsa.target") in {
            f"amdgcn-amd-amdhsa-unknown-{target}",
            f"{METADATA_SUBARCHS[target]}-amd-amdhsa-unknown-{target}",
        },
        "metadata_v1_2": note["amdhsa.version"] == [1, 2],
        "no_relocations": no_relocations and not relocations,
        "no_external_dependencies": not (undefined or needed or "NEEDED" in dynamic_tags),
        "supported_dynamic_tags": not unknown_tags,
    }

    inventory = []
    for kernel in kernels:
        name = kernel[".name"]
        descriptor = kernel[".symbol"]
        args = sorted(kernel.get(".args", []), key=lambda arg: arg[".offset"])
        kernarg_size = kernel[".kernarg_segment_size"]
        alignment = kernel[".kernarg_segment_align"]
        hidden = [arg for arg in args if arg[".value_kind"].startswith("hidden_")]
        supported_args = kernarg_size >= 0 and (bool(args) or kernarg_size == 0)
        end = 0
        for arg in args:
            offset, size, kind = arg[".offset"], arg[".size"], arg[".value_kind"]
            supported_args &= (end <= offset and size > 0 and offset + size <= kernarg_size
                               and kind in KINDS and
                               (kind != "global_buffer" or (size == 8 and offset % 8 == 0
                                                            and alignment >= 8)))
            end = offset + size

        address, size, kind, section = next(iter(symbols[descriptor]))
        lds = kernel[".group_segment_fixed_size"]
        private = kernel[".private_segment_fixed_size"]
        dynamic_stack = kernel.get(".uses_dynamic_stack", False)
        checks = {
            "valid_descriptor": len(symbols[descriptor]) == 1 and kind == "OBJECT"
            and size == 64 and address % 64 == 0 and section.isdecimal(),
            "supported_kernargs": supported_args,
            "kernarg_alignment": alignment > 0 and alignment & (alignment - 1) == 0,
            "wave32": kernel[".wavefront_size"] == 32,
            "fixed_lds_limit": 0 <= lds <= 65536,
            "no_scratch": private == 0 and dynamic_stack is False,
            "no_register_spills": kernel[".sgpr_spill_count"] == kernel[".vgpr_spill_count"] == 0,
        }
        inventory.append({
            **{key.removeprefix("."): value for key, value in kernel.items()},
            "hidden_kernargs": hidden,
            "descriptor_address": address,
            "rejections": [key for key, passed in (object_checks | checks).items() if not passed],
        })
    return {
        "file": path.name, "sha256": sha256(data).hexdigest(), "target": target,
        "elf_abi_version": abi, "code_object_version": {3: 5, 4: 6}.get(abi),
        "elf_flags": flags, "metadata_version": note["amdhsa.version"],
        "relocations": relocations, "dynamic_tags": sorted(dynamic_tags),
        "unsupported_dynamic_tags": sorted(unknown_tags), "dt_needed": needed,
        "undefined_symbols": sorted(undefined), "checks": object_checks,
        "kernels": sorted(inventory, key=lambda kernel: kernel["symbol"]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("hsaco_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--readelf", default="llvm-readelf")
    parser.add_argument("--build", action="store_true", help="compile both targets before audit")
    parser.add_argument("--hipcc", default="hipcc")
    parser.add_argument("--bundler", default="clang-offload-bundler")
    args = parser.parse_args()
    directory = args.hsaco_dir.resolve()
    if args.build:
        directory.mkdir(parents=True, exist_ok=True)
    objects = []
    for source in sorted((ROOT / "src/kernels").glob("*.hip")):
        for target in TARGETS:
            path = directory / f"{source.stem}.{target}.cov5.hsaco"
            if args.build:
                compile_hsaco(source, target, path, args.hipcc, args.bundler)
            objects.append({"source": str(source.relative_to(ROOT)),
                            **audit(path, target, args.readelf)})
    if not objects:
        parser.error("no UKA HIP sources found")
    contract = {
        "elf": "ELF64 little-endian ET_DYN EM_AMDGPU AMD HSA OSABI",
        "code_object_version": 5, "elf_abi_version": 3, "metadata_version": [1, 2],
        "exact_elf_flags_by_target": TARGETS,
        "allowed_dynamic_tags": sorted(DYNAMIC_TAGS),
        "allowed_relocations": [], "allowed_external_dependencies": [],
        "kernel_descriptor": "Unique defined OBJECT from metadata .symbol, 64 bytes and aligned to 64 bytes",
        "allowed_kernarg_kinds": sorted(KINDS),
        "kernarg_layout": "Power-of-two alignment, ordered nonoverlapping in-bounds arguments, "
                          "8-byte pointers at aligned offsets, no hidden args",
        "fixed_private_segment_bytes": 0, "dynamic_stack": False, "register_spills": 0,
        "wavefront_size": 32, "max_fixed_group_segment_bytes": 65536,
    }
    args.output.write_text(json.dumps({"strict_hsaco_allowlist": contract, "objects": objects},
                                      indent=2) + "\n")
    rejected = sum(bool(k["rejections"]) for obj in objects for k in obj["kernels"])
    count = sum(len(obj["kernels"]) for obj in objects)
    print(f"{len(objects)} objects, {count} kernels, {rejected} outside the strict allowlist")


if __name__ == "__main__":
    main()
