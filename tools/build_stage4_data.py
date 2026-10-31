"""Create or verify the reviewed development banks; never generate final points."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from quantum_latent.protocol import save_development_banks, verify_development_banks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--verify", type=Path)
    args = parser.parse_args(argv)
    if args.verify is not None:
        if args.protocol is not None or args.output is not None:
            parser.error("--verify cannot be combined with generation arguments")
        result = verify_development_banks(args.verify)
    else:
        if args.protocol is None or args.output is None:
            parser.error("generation requires --protocol and a new --output")
        result = save_development_banks(args.protocol, args.output)
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
