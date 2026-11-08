"""Build and verify a local coursework ZIP from an explicit reviewed manifest."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import zipfile

ROOT = Path(__file__).resolve().parents[1]
ZIP_TIMESTAMP = (2026, 11, 8, 0, 0, 0)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def relative_name(value):
    path = PurePosixPath(value)
    if (not value or "\\" in value or path.is_absolute()
            or any(part in ("", ".", "..") for part in value.split("/"))):
        raise ValueError(f"expected a relative file path: {value}")
    return path


def build(manifest_path, output):
    manifest_raw = Path(manifest_path).read_bytes()
    manifest = json.loads(manifest_raw)
    rows = manifest["files"]
    if not rows or len(rows) != manifest["file_count"]:
        raise ValueError("manifest file count mismatch")
    contents, seen = [], set()
    for row in rows:
        relative_name(row["destination"])
        folded = row["destination"].casefold()
        if folded in seen:
            raise ValueError("duplicate or case-colliding ZIP path")
        seen.add(folded)
        source = ROOT / relative_name(row["source"])
        if source.is_symlink() or not source.resolve().is_relative_to(ROOT):
            raise ValueError("source leaves the project or is a symbolic link")
        data = source.read_bytes()
        if len(data) != row["bytes"] or digest(data) != row["sha256"]:
            raise ValueError(f"source changed since review: {row['source']}")
        contents.append((row, data))
    if sum(len(data) for _, data in contents) != manifest["uncompressed_bytes"]:
        raise ValueError("manifest byte count mismatch")

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "SC4001_Group183.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zipped:
        for row, data in sorted(contents, key=lambda item: item[0]["destination"]):
            info = zipfile.ZipInfo(row["destination"], date_time=ZIP_TIMESTAMP)
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            zipped.writestr(info, data, compresslevel=9)

    extracted = output / "extracted"
    extracted.mkdir()
    with zipfile.ZipFile(archive) as zipped:
        if zipped.testzip() is not None:
            raise ValueError("ZIP CRC check failed")
        if sorted(zipped.namelist()) != sorted(row["destination"] for row in rows):
            raise ValueError("archive file inventory mismatch")
        zipped.extractall(extracted)
    for row in rows:
        data = (extracted / row["destination"]).read_bytes()
        if len(data) != row["bytes"] or digest(data) != row["sha256"]:
            raise ValueError(f"extracted file mismatch: {row['destination']}")
    if len([p for p in extracted.rglob("*") if p.is_file()]) != len(rows):
        raise ValueError("unexpected extracted file")
    receipt = {"status": "verified", "archive": str(archive.resolve()),
               "archive_bytes": archive.stat().st_size,
               "archive_sha256": digest(archive.read_bytes()),
               "manifest_sha256": digest(manifest_raw),
               "file_count": len(rows), "uncompressed_bytes": manifest["uncompressed_bytes"],
               "zip_timestamp": list(ZIP_TIMESTAMP), "crc_check": "passed",
               "extracted_files_match_manifest": True, "uploaded": False,
               "files": rows}
    (output / "package-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.manifest, args.output)
    print(json.dumps({key: value for key, value in result.items() if key != "files"}, indent=2))


if __name__ == "__main__":
    main()
