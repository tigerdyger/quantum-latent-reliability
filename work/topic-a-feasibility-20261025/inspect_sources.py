"""Read pinned public source files for research; do not execute author code."""
import argparse
import hashlib
import json
from pathlib import Path
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent
REPO = "PaulinDS/Representation-learning-of-quantum-data-with-probabilistic-VAE"


def get(url):
    with urlopen(Request(url, headers={"User-Agent": "SC4001ReadOnlyFeasibility/0.1"}), timeout=20) as response:
        data = response.read(4_000_001)
    if len(data) > 4_000_000:
        raise ValueError("Response exceeds inspection limit")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cell", type=int, action="append", default=[])
    parser.add_argument("--qdisc", action="store_true")
    args = parser.parse_args()
    repo = "qic-ibk/qdisc" if args.qdisc else REPO
    saved = ROOT / ("qdisc_source_audit.json" if args.qdisc else "source_audit.json")
    ref = json.loads(saved.read_text())["revision"] if saved.exists() else "main"
    commit = json.loads(get(f"https://api.github.com/repos/{repo}/commits/{ref}"))
    revision = commit["sha"]
    listing = json.loads(get(f"https://api.github.com/repos/{repo}/contents?ref={revision}"))
    evidence = {"repo": repo, "revision": revision, "commit_date": commit["commit"]["committer"]["date"],
                "root_entries": [item["name"] for item in listing], "executed_author_code": False, "files": []}
    filenames = (["README.md", "LICENSE", "pyproject.toml", "qdisc/nn/core.py", "qdisc/vae/core.py"]
                 if args.qdisc else ["README.md", "VAE_spins_NNNTFIM.ipynb", "modified_nk_ARNN.py"])
    for filename in filenames:
        url = f"https://raw.githubusercontent.com/{repo}/{revision}/{filename}"
        data = get(url)
        item = {"path": filename, "url": url, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}
        print("FILE", filename, "REVISION", revision)
        if filename.endswith("ipynb"):
            notebook = json.loads(data)
            cells = ["".join(cell.get("source", [])) for cell in notebook["cells"] if cell["cell_type"] == "code"]
            item["code_cells"] = len(cells)
            item["code_lines"] = sum(len(cell.splitlines()) for cell in cells)
            for index, cell in enumerate(cells):
                if index in args.cell:
                    print(f"CELL {index}\n{cell}")
                elif not args.cell:
                    signatures = [line for line in cell.splitlines() if line.startswith(("class ", "def "))]
                    print(f"CELL {index}: {len(cell.splitlines())} lines; " + " | ".join(signatures or cell.splitlines()[:2]))
        else:
            if filename.endswith(("md", "toml")):
                print(data.decode())
            elif args.qdisc:
                source = data.decode()
                print("LINES", len(source.splitlines()))
                for index, line in enumerate(source.splitlines(), 1):
                    if line.startswith(("class ", "def ", "import ", "from ")):
                        print(index, line)
                print("Apache license header present:", "Apache License" in source[:1000])
            else:
                print("Apache license header present:", b"Apache License" in data[:1000])
        evidence["files"].append(item)
    saved.write_text(json.dumps(evidence, indent=2) + "\n")


if __name__ == "__main__":
    main()
