"""Freeze an accepted development protocol or verify an existing freeze bundle."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum_latent.freeze import create_freeze, verify_freeze


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--acceptance", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    inputs = (args.protocol, args.data, args.acceptance, args.output)
    if args.verify is not None:
        if any(value is not None for value in inputs):
            parser.error("--verify cannot be combined with creation arguments")
        result = verify_freeze(args.verify)
    else:
        if any(value is None for value in inputs):
            parser.error("creation requires --protocol, --data, --acceptance and a new --output")
        result = create_freeze(*inputs)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
