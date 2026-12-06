# Repository Rules for Agents & Contributors

## 1. Git Author / Committer Identity
- Always commit using the repository owner's identity:
  - `user.name = 32x-k`
  - `user.email = 59412454+32x-k@users.noreply.github.com`
- Do **NOT** use AI agent identities (e.g., `Codex`, `Devin`, `*@openai.com`, `*@cognition.ai`, `*@localhost`) as Git author/committer.
- `Co-authored-by` trailers are **allowed and encouraged** whenever external code is quoted, adapted, or co-authored by another contributor.

## 2. No Machine-Local Absolute Paths in Tracked Files
- Do **NOT** hardcode machine-local absolute paths (such as `/home/<user>/...` or `/path/to/work/...`) in any tracked source files, scripts, tests, or public documentation.
- Use relative paths, environment variables (e.g., `UKA_MODEL_DIR`, `UKA_WORK_DIR`, `$HOME`), or generic placeholders (e.g., `/path/to/models/...`) instead.
- Internal working specs and machine-local notes belong under `docs/internal/` (gitignored).

## 3. Baseline & Release Hygiene
- Never run `--write-baseline`, `--i-am-human`, or `scripts/uka_baseline_approve.py` without explicit human instruction.
- Never merge to `main` without explicit user approval.
- Keep `strict_lossless` (bit-exact greedy token parity) and profiler-free verification mandatory for all performance changes.
