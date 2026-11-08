"""Export model configurations for report Table 1 from the frozen protocol."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path


LABELS = {
    "factorized_w32": "Factorized VAE",
    "short_w32": "Short-prefix VAE",
    "full_w32": "Full-prefix VAE",
    "ar_w32": "AR without latent",
    "factorized_w60": "Factorized VAE",
    "short_w43": "Short-prefix VAE",
}
PANELS = {
    "same_width": ["factorized_w32", "short_w32", "full_w32", "ar_w32"],
    "matched_effective": ["factorized_w60", "short_w43", "full_w32"],
}
CAPTION = "**Table 1. Model configurations and comparison panels for eight-site snapshots.**"
NOTES = (
    "All VAEs use a two-hidden-layer encoder of width 32 and a two-dimensional latent; "
    "the AR model has no encoder. Decoder width is the number of hidden units in each "
    "site-specific MLP. W denotes the same-width comparison; M denotes approximate "
    "matching of structural effective parameter counts. The full-prefix configuration "
    "uses the same runs in both panels. Effective counts exclude permanently masked "
    "snapshot-input weights; allocated counts include them. Counts include biases and "
    "the encoder where present. Matching changes decoder width and leaves the "
    "models' connectivity different. AR is a separate no-latent reference."
)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build(protocol):
    if (protocol["version"] != "1.0" or protocol["physics"]["n"] != 8
            or protocol["approval_and_gates"]["protocol_frozen"] is not True
            or protocol["comparison_panels"] != PANELS):
        raise ValueError("requires the frozen eight-site v1.0 comparison")
    models = protocol["models"]
    if [m["id"] for m in models] != list(LABELS):
        raise ValueError("model inventory or order differs from Table 1")
    lines = [CAPTION, "",
             "| Model | Context k | Latent dimensions | Decoder width | Effective | Allocated | Panel |",
             "| --- | ---: | ---: | ---: | ---: | ---: | :---: |"]
    records = []
    for model in models:
        identity = model["id"]
        k, d, e, w = (model[key] for key in
                       ("context", "latent_dim", "encoder_width", "decoder_width"))
        if any(type(v) is not int for v in (k, d, e, w)) or not (0 <= k < 8 and d >= 0 and e > 0 and w > 0):
            raise ValueError("invalid model dimensions")
        if e != 32 or d != (0 if identity == "ar_w32" else 2):
            raise ValueError("encoder or latent dimensions differ from the reported architecture")
        encoder = (8 * e + e + e * e + e + e * 2 * d + 2 * d) if d else 0
        active_prefix = sum(min(i, k) for i in range(8))
        decoder_allocated = 8 * (8 + d + 2) * w + 8
        decoder_effective = (active_prefix + 8 * (d + 2)) * w + 8
        counts = dict(allocated=encoder + decoder_allocated,
                      effective=encoder + decoder_effective,
                      encoder_allocated=encoder, encoder_effective=encoder,
                      decoder_allocated=decoder_allocated, decoder_effective=decoder_effective)
        if counts != model["parameter_counts"]:
            raise ValueError(f"analytic counts disagree with the protocol: {identity}")
        panel = ", ".join(label for key, label in (("same_width", "W"), ("matched_effective", "M"))
                          if identity in PANELS[key])
        records.append(dict(model_id=identity, context=k, latent_dim=d, encoder_width=e if d else 0,
                            decoder_width=w, active_prefix_inputs=active_prefix, **counts, panel=panel))
        lines.append(f"| {LABELS[identity]} | {k} | {d} | {w} | {counts['effective']:,} | "
                     f"{counts['allocated']:,} | {panel} |")
    return "\n".join(lines + ["", NOTES, ""]), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=Path("work/stage4-frozen-v1.0/protocol-v1.0.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    text, records = build(json.loads(args.protocol.read_text()))
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "table1.md").write_text(text)
    with (args.output / "source-configurations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    manifest = dict(purpose="stage8c_table1", source_sha256={str(args.protocol): digest(args.protocol)},
                    script_sha256=digest(__file__), rows=6,
                    parameter_count_check="All six analytic count fields match each frozen configuration.",
                    artifacts_sha256={name: digest(args.output / name)
                                      for name in ("table1.md", "source-configurations.csv")})
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "rows": 6, "count_check": "passed"}))


if __name__ == "__main__":
    main()
