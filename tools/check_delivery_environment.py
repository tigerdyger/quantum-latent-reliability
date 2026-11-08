"""Run both test suites and save a fresh, source-bound reproduction receipt."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def validation_hashes():
    files = [*sorted((ROOT / "tests").glob("*.py")), Path(__file__).resolve(),
             ROOT / "work/topic-a-pilot-20261025/pilot.py",
             ROOT / "work/topic-a-pilot-20261025/test_pilot.py",
             ROOT / "work/topic-a-feasibility-20261025/numerical_preflight.py"]
    return {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


def check(output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    receipt = {"purpose": "delivery_environment_and_reproduction_pretest",
               "status": "running", "final_test_used": False,
               "created_at_utc": datetime.now(timezone.utc).isoformat(),
               "python_executable": sys.executable, "source_root": str(ROOT)}

    def save():
        temporary = output / "receipt.pending.json"
        temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        temporary.replace(output / "pretest.json")

    save()
    try:
        from tools.run_stage7 import source_hashes

        receipt["source_hashes"] = source_hashes()
        receipt["validation_source_hashes"] = validation_hashes()
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        for key in ("PYTHONPATH", "PYTHONHOME"):
            env.pop(key, None)
        suites = (
            ("current_suite", ["-m", "unittest", "discover", "-s", "tests", "-v"]),
            ("pilot_regression", ["-m", "unittest", "discover", "-s",
                                  "work/topic-a-pilot-20261025", "-p", "test_pilot.py", "-v"]),
        )
        for name, args in suites:
            command = [sys.executable, *args]
            started = time.monotonic()
            log = output / f"{name}.log"
            with log.open("w") as stream:
                result = subprocess.run(command, cwd=ROOT, env=env, stdout=stream,
                                        stderr=subprocess.STDOUT, check=False)
            receipt[name] = {"command": shlex.join(command), "exit_code": result.returncode,
                             "seconds": time.monotonic() - started, "log": log.name,
                             "sha256": hashlib.sha256(log.read_bytes()).hexdigest()}
            save()
            if result.returncode:
                raise RuntimeError(f"{name} failed; see {log}")
        if (source_hashes() != receipt["source_hashes"]
                or validation_hashes() != receipt["validation_source_hashes"]):
            raise RuntimeError("source changed while tests were running")
        receipt.update(status="passed", source_unchanged=True)
        save()
    except BaseException as exc:
        receipt.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        save()
        raise
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = check(args.output)
    print(json.dumps({"status": receipt["status"], "receipt": str(args.output / "pretest.json")}))


if __name__ == "__main__":
    main()
