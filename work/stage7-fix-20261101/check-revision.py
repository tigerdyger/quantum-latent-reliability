"""Check explicit repair provenance and restore the original runtime read-only.

No final evaluation, data generation, training, or fitting is invoked here.
The temporary tree includes the E01-pinned active draft required by stage 5.
"""
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.check_stage4d import digest, read_json
from quantum_latent.protocol import write_json
from tools.run_stage7 import verify_seal


def main():
    directory = Path(__file__).resolve().parent
    output = directory / "revision-verification.json"
    if output.exists():
        raise FileExistsError(output)
    seal_path = ROOT / "work/stage7-frozen-20261101/seal.json"
    revision_path = directory / "revision.json"
    seal, _, _ = verify_seal(seal_path, verification_revision=revision_path)
    try:
        verify_seal(seal_path)
    except ValueError as error:
        if "sealed source changed" not in str(error):
            raise
        default_error = str(error)
    else:
        raise AssertionError("The original seal must reject the repaired working tree")

    with tempfile.TemporaryDirectory(prefix="stage7-original-runtime-") as name:
        replay = Path(name).resolve()
        shutil.copytree(seal_path.parent / "source", replay, dirs_exist_ok=True)
        correction = read_json(seal["paths"]["erratum"])["corrected_active_draft"]
        source, target = ROOT / correction["path"], replay / correction["path"]
        if digest(source) != correction["sha256"]:
            raise ValueError("E01 active draft changed")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        code = (
            "import sys,json; sys.path.insert(0,sys.argv[1]); "
            "from tools.run_stage7 import verify_seal,ROOT; "
            "seal,_,_=verify_seal(sys.argv[2]); "
            "print(json.dumps({'status':'verified_original_runtime',"
            "'runtime_root':str(ROOT),'source_count':len(seal['source_sha256'])}))"
        )
        command = [sys.executable, "-c", code, str(replay), str(seal_path)]
        result = subprocess.run(command, cwd=replay, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stderr)
        restored = json.loads(result.stdout)
        if restored["runtime_root"] != str(replay):
            raise AssertionError("Historical verification imported the current tree")
    receipt = {"purpose": "stage7_post_final_revision_boundary_verification", "status": "passed",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "revision_sha256": digest(revision_path), "original_seal_sha256": digest(seal_path),
        "script_sha256": digest(__file__), "default_current_source_gate": default_error,
        "explicit_revision_gate": "passed", "restored_original_runtime": restored,
        "historical_check_command": command, "historical_check_exit_code": result.returncode,
        "new_final_evaluation": False, "training_or_refitting": False}
    write_json(output, receipt)
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
