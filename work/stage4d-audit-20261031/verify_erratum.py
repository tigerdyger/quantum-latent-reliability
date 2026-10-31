"""Verify the prose-only E01 correction separately from the immutable freeze.

Run from any directory with the project's fixed Python environment. No files,
data banks, or training artifacts are created or changed by this check.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from quantum_latent.freeze import verify_freeze
from quantum_latent.protocol import development_spec, planned_runs


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    folder = Path(__file__).resolve().parent
    erratum_path = folder / "stop-rule-erratum.json"
    erratum = json.loads(erratum_path.read_text())
    require(erratum["id"] == "stage4-v1.0-E01"
            and erratum["scope"] == "documentation_only", "unexpected erratum")
    documents = {}
    for key in ("applies_to", "original_draft", "original_manifest",
                "corrected_active_draft"):
        record = erratum[key]
        raw = (ROOT / record["path"]).read_bytes()
        require(hashlib.sha256(raw).hexdigest() == record["sha256"],
                f"{key} hash mismatch")
        documents[key] = json.loads(raw)
    require(erratum["json_pointer"] == "/distribution_evaluation/stop_rule",
            "unexpected correction path")
    old, new = documents["original_draft"], documents["corrected_active_draft"]
    require(old["distribution_evaluation"]["stop_rule"] == erratum["old"],
            "old draft text mismatch")
    require(documents["applies_to"]["distribution_evaluation"]["stop_rule"]
            == erratum["old"], "old frozen protocol text mismatch")
    expected = deepcopy(old)
    expected["distribution_evaluation"]["stop_rule"] = erratum["new"]
    require(erratum["old"] != erratum["new"] and expected == new,
            "the active draft must change exactly the stated prose field")
    require(planned_runs(old) == planned_runs(new), "run inventory changed")
    require(development_spec(old) == development_spec(new), "data design changed")
    # This checks all registered frozen bytes and the current 18 runtime files.
    frozen = verify_freeze(ROOT / "work/stage4-frozen-v1.0")
    print(json.dumps({
        "status": "verified", "erratum_id": erratum["id"],
        "erratum_sha256": hashlib.sha256(erratum_path.read_bytes()).hexdigest(),
        "changed_json_paths": [erratum["json_pointer"]],
        "frozen_bundle_unchanged": True, "runtime_unchanged": True,
        "planned_runs_unchanged": True, "development_spec_unchanged": True,
        "freeze_verification": frozen,
        "training_rerun": False, "final_test_used": False,
    }, indent=2))


if __name__ == "__main__":
    main()
