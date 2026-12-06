#!/usr/bin/env python3
"""Check that a test process must exit cleanly for the CPU gate to pass."""

import os
from pathlib import Path
import signal
import tempfile

import uka_check


def main() -> None:
    cases = (
        ("success", "raise SystemExit(0)", "PASS", 0, False),
        ("nonzero", "raise SystemExit(3)", "FAIL", 3, False),
        ("signal", "os.kill(os.getpid(), signal.SIGTERM)", "FAIL", -signal.SIGTERM, False),
        ("timeout", "signal.pause()", "FAIL", -1, True),
    )
    with tempfile.TemporaryDirectory(prefix="signal-check-") as tmp:
        build = Path(tmp)
        env, _ = uka_check.stripped_env({})
        for name, action, status, rc, timed_out in cases:
            stub = build / f"uka-{name}-test"
            stub.write_text(
                "#!/usr/bin/env python3\nimport os, signal\n"
                f"print('PASS', flush=True)\n{action}\n",
                encoding="utf-8",
            )
            stub.chmod(0o755)
            suite, results = uka_check.run_tests(build, [stub.name], 1, False, env)
            result, = results
            actual = (suite["status"], result["status"], result["rc"], result["timed_out"])
            assert actual == (status, status, rc, timed_out), (name, result)
            assert "PASS" in result["tail"], (name, result)
            assert not list(build.glob(f"{stub.name}-*")), (name, os.listdir(build))
            print(f"{name}: {status}, rc={rc}, timed_out={timed_out}")


if __name__ == "__main__":
    main()
