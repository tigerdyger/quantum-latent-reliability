"""Check source-only stage-5 input reconstruction in a disposable checkout.

Uses the existing pinned interpreter, not a newly installed environment.
No training, final-point generation, or copying of ignored data/weights.
"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    files = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"], cwd=ROOT
    ).decode().split("\0")
    files = sorted(set(name for name in files if name))
    forbidden = [name for name in files if Path(name).suffix in (".pt", ".npz", ".zip")
                 or name.startswith(("data/", ".venv/", "work/.stage5-plot-venv/"))]
    if forbidden:
        raise ValueError(f"Data/weights/environment entered source export: {forbidden}")
    result = {"purpose": "stage5_source_export_input_reproduction", "status": "started",
              "file_count": len(files), "existing_interpreter": sys.executable,
              "source_export_bytes": sum((ROOT / p).stat().st_size for p in files),
              "final_test_used": False, "full_training_rerun": False,
              "new_environment_installed": False}
    with tempfile.TemporaryDirectory(prefix="qlr-stage5-source-audit-") as temp:
        checkout = Path(temp)
        for name in files:
            target = checkout / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, target)
        generated = checkout / "data/reproduced-development"
        command = [sys.executable, "tools/build_stage4_data.py", "--protocol",
                   "work/stage5-validation-20261031/development-generation-protocol.json",
                   "--output", str(generated)]
        with (OUTPUT / "source-export.log").open("x") as log:
            subprocess.run(command, cwd=checkout, check=True, stdout=log, stderr=subprocess.STDOUT)
            code = (
                "import json; from tools.run_stage5 import verify_inputs; "
                "p,r,a,d,f=verify_inputs('work/stage4-frozen-v1.0',"
                "'work/stage4d-audit-20261031/stop-rule-erratum.json',"
                "'data/reproduced-development'); "
                "print(json.dumps({'status':f['status'],'run_count':len(r),'dataset_id':d['dataset_id']}))"
            )
            subprocess.run([sys.executable, "-c", code], cwd=checkout, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        result["reconstructed_files"] = {}
        for name in ("protocol.json", "arrays.npz", "manifest.json"):
            original = ROOT / "data/development-stage4c-20261031" / name
            copy = generated / name
            if copy.read_bytes() != original.read_bytes():
                raise ValueError(f"Reconstructed bytes differ: {name}")
            result["reconstructed_files"][name] = {"identical": True, "sha256": digest(copy)}
        for label, command in (
            ("source-export-unit-tests", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]),
            ("source-export-pilot-tests", [sys.executable, "-m", "unittest", "discover", "-s",
                                           "work/topic-a-pilot-20261025", "-p", "test_pilot.py", "-v"]),
        ):
            with (OUTPUT / f"{label}.log").open("x") as log:
                subprocess.run(command, cwd=checkout, check=True, stdout=log, stderr=subprocess.STDOUT)
    result.update(status="verified", temporary_checkout_removed=True,
                  script_sha256=digest(__file__))
    with (OUTPUT / "source-export-verification.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
