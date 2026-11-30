# Agent report format (mandatory)

Every sub-agent completion report uses this shape. Anything else is treated
as unverified until proven otherwise — orchestrator must not relay numbers
that lack evidence.

## Required sections

1. **Changed** — commit id(s) on the task branch; `git status` must be clean.
   If nothing is committed, report the task as *in progress*, never as done.
2. **Evidence** — for every test run: the exact command and its output tail.
   For every GPU number: the `gpu-run` job ID and the log path
   (`.gpu-run/<ID>.log`). A benchmark number without a job ID is not a result.
   Include the environment (`UKA_*` switches) that were active for each run.
3. **Not verified** — explicit list of what was not checked
   (e.g. "no GPU run", "only CPU tests", "did not compare vs baseline").

## Rules for numbers

- Never report a speed/throughput/acceptance number without its evidence
  (job ID + log path, or test output for CPU checks).
- Never report work as complete when the branch has no commit or a dirty tree.
- Baseline comparisons must name the baseline (commit / file) and the tool
  used (`uka_strict_bench.py`, `uka_check.py`, manual diff).
