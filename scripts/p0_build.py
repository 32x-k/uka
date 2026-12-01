"""Build the P0 tools against an existing CMake/Ninja uka build."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess

ROOT = Path(__file__).resolve().parents[1]

TRACE = r"""
static void p0_route(int pos, int layer, int m, int k, const int32_t* ids) {
    std::fprintf(stderr, "P0_ROUTE %d %d %d %d", pos, layer, m, k);
    for (int i = 0; i < m * k; ++i) std::fprintf(stderr, " %d", ids[i]);
    std::fputc('\n', stderr);
}
"""


def instrument(source):
    # Both buffers are CPU-visible at existing application synchronization points.
    history = "const auto* ids = s_m1_router_history_ + size_t(l) * k_used;"
    tree_start = source.index("bool UkaEngine::verify_tree_exl3(")
    sync = "hipEventSynchronize(ev_primary_);"
    tree_sync = source.index(sync, source.index("kernels::launch_router_top10_batch", tree_start))
    tree_sync += len(sync)
    source = source[:tree_sync] + """
        p0_route(spec.base_pos, l, N, k_used, vs_rids_);
""" + source[tree_sync:]
    if source.count(history) != 1:
        raise ValueError("unexpected decode router history site")
    return source.replace(
        history, history + "\n            p0_route(cur_pos_, l, 1, k_used, ids);"
    ).replace("bool UkaEngine::forward_token(", TRACE + "\nbool UkaEngine::forward_token(", 1)


def run(*argv, cwd):
    subprocess.run(["rtk", "bypass", *map(str, argv)], check=True, cwd=cwd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    build = work / "build"
    work.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(work)
    compiler = "/opt/rocm/bin/hipcc"
    run("cmake", "-S", ROOT, "-B", build, "-G", "Ninja",
        f"-DCMAKE_CXX_COMPILER={compiler}", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON", cwd=ROOT)
    run("cmake", "--build", build, "--target", "uka", "-j", "8", cwd=ROOT)

    engine = ROOT / "src/engine.cpp"
    shadow = work / "p0_engine.cpp"
    shadow.write_text(instrument(engine.read_text()))
    commands = json.loads((build / "compile_commands.json").read_text())
    entry = next(item for item in commands if Path(item["file"]) == engine)
    argv = shlex.split(entry["command"])
    obj = work / "p0_engine.o"
    argv[argv.index("-o") + 1] = str(obj)
    argv[argv.index("-c") + 1] = str(shadow)
    run(*argv, cwd=entry["directory"])
    library = build / "libuka_core.a"
    run(compiler, build / "CMakeFiles/uka.dir/src/main.cpp.o", obj, library,
        "-lpthread", "-ljson-c", "-o", work / "p0-uka", cwd=ROOT)
    micro = work / "p0_microbench.o"
    run(compiler, "-O3", "-std=c++23", "-Iinclude", "-c", ROOT / "scripts/p0_microbench.cpp",
        "-o", micro, cwd=ROOT)
    run(compiler, micro, library, "-ljson-c", "-o", work / "p0-micro", cwd=ROOT)


if __name__ == "__main__":
    main()
