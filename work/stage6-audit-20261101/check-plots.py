"""Rebuild the Stage-6 plot in a temporary directory using the plotting runtime."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
OUTPUT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    original = ROOT / "work/stage6-main-20261101/figures"
    with tempfile.TemporaryDirectory(prefix="qlr-stage6-plot-audit-") as temp:
        generated = Path(temp) / "figures"
        command = [sys.executable, str(ROOT / "tools/plot_stage6.py"), "--summary",
                   str(ROOT / "work/stage6-main-20261101/summary"), "--output", str(generated)]
        completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, check=True)
        expected = (original / "warmup-comparison.png").read_bytes()
        actual = (generated / "warmup-comparison.png").read_bytes()
        if expected != actual:
            raise AssertionError("Recreated PNG differs from the archived PNG")
        old_manifest = json.loads((original / "manifest.json").read_text())
        new_manifest = json.loads((generated / "manifest.json").read_text())
        stable_fields = ("inputs", "plot_script", "environment", "paired_training_seeds", "epochs",
                         "required_contrast_groups", "complete_contrast_groups", "missing_seed_values",
                         "summary_status", "interpretation")
        for name in stable_fields:
            if old_manifest[name] != new_manifest[name]:
                raise AssertionError(f"Recreated plot manifest field differs: {name}")
        result = {"purpose": "stage6_saved_plot_reproduction", "status": "verified",
                  "png_byte_identical": True, "png_sha256": digest(original / "warmup-comparison.png"),
                  "stable_manifest_fields": list(stable_fields), "temporary_output_removed": True,
                  "script_sha256": digest(__file__), "plot_script_sha256": digest(ROOT / "tools/plot_stage6.py"),
                  "runtime": sys.executable, "stdout": completed.stdout,
                  "limits": "Existing plotting environment; PNG bytes and stable manifest fields checked. SVG bytes not compared because metadata and element IDs can vary.",
                  "final_test_used": False}
    with (OUTPUT / "plots-verification.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps({k: result[k] for k in ("status", "png_byte_identical", "png_sha256")}))


if __name__ == "__main__":
    main()
