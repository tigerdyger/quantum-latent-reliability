"""Regenerate figures in a temporary folder and compare saved PNG bytes."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.plot_stage5 import create_plots


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    base = ROOT / "work/stage5-main-20261031"
    original = json.loads((base / "figures/manifest.json").read_text())
    for item in original["inputs"].values():
        assert digest(item["path"]) == item["sha256"]
    assert digest(ROOT / "tools/plot_stage5.py") == original["plot_script"]["sha256"]
    for name, checksum in original["outputs_sha256"].items():
        assert digest(base / "figures" / name) == checksum
    comparisons = {}
    with tempfile.TemporaryDirectory(prefix="qlr-stage5-plot-review-") as temp:
        output = Path(temp) / "figures"
        generated = create_plots(base / "run-01", base / "summary", output)
        assert generated["status"] == "complete"
        for name in ("training-curves.png", "three-axes.png", "physical-targets.png"):
            equal = (output / name).read_bytes() == (base / "figures" / name).read_bytes()
            assert equal, name
            comparisons[name] = {"identical": equal, "sha256": digest(output / name)}
    result = {"status": "verified", "purpose": "stage5_saved_figure_reproduction",
              "png_comparisons": comparisons, "original_svg_hashes_verified": True,
              "temporary_figures_removed": True, "script_sha256": digest(__file__),
              "limits": "Same plotting environment; SVG generation metadata may vary; no model evaluation."}
    with (Path(__file__).parent / "plots-verification.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
