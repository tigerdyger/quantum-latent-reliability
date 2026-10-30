from __future__ import annotations

import csv
import errno
import hashlib
import fcntl
import json
import os
import re
import subprocess
import tempfile
import warnings
from collections.abc import Container, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Final

RUN_ID_PATTERN: Final = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
MAX_RUN_ID_LENGTH: Final = 128
SHA256_PATTERN: Final = re.compile(r"[0-9a-f]{64}")

# ENOTSUP and EOPNOTSUPP are the same value on Linux but not everywhere.
DIRECTORY_FSYNC_UNSUPPORTED: Final = frozenset(
    {errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP}
)


class PublicationWaitWarning(UserWarning):
    """Another process holds the publication lock and this one is waiting.

    Waiting is correct -- failing fast is what produced bogus conflict reports --
    but an unannounced indefinite wait is indistinguishable from a hang, so the
    wait is surfaced rather than silent.
    """


def acquire_publication_lock(descriptor: int, subject: str, *, shared: bool) -> None:
    """Take a publication lock, announcing the wait if one is needed.

    The lock has no timeout on purpose: the alternative to waiting is failing a
    run that would have succeeded a moment later. What a timeout would really
    buy is visibility, and that is what the warning provides.
    """
    mode = fcntl.LOCK_SH if shared else fcntl.LOCK_EX
    try:
        fcntl.flock(descriptor, mode | fcntl.LOCK_NB)
        return
    except BlockingIOError:
        pass
    warnings.warn(
        f"waiting for another process to finish publishing {subject}; this run "
        "continues as soon as that publisher finishes, exits, or is killed",
        PublicationWaitWarning,
        stacklevel=3,
    )
    fcntl.flock(descriptor, mode)


def sha256_path(path: Path) -> str:
    """SHA-256 of a file. Two stage modules and five test modules each spelled this inline."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stable_json_dumps(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def stable_json_hash(value: object) -> str:
    return hashlib.sha256(stable_json_dumps(value).encode("utf-8")).hexdigest()


def require_sha256(
    value: object,
    label: str,
    *,
    allow_empty: bool = False,
) -> str:
    if allow_empty and value == "":
        return ""
    if not isinstance(value, str) or not SHA256_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def require_int(value: object, label: str, *, minimum: int = 0) -> int:
    """Reject non-integers and out-of-range integers.

    bool is excluded explicitly: it is a subclass of int, so True would
    otherwise satisfy a "positive integer" contract.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        if minimum == 0:
            expected = "a non-negative integer"
        elif minimum == 1:
            expected = "a positive integer"
        else:
            expected = f"an integer no smaller than {minimum}"
        raise ValueError(f"{label} must be {expected}")
    return value


def require_member(
    value: object,
    allowed: Container[object],
    label: str,
    *,
    allow_empty: bool = False,
) -> object:
    if allow_empty and value == "":
        return value
    if value not in allowed:
        raise ValueError(f"unsupported {label}: {value!r}")
    return value


def require_mapping(record: Mapping[str, object], field: str) -> Mapping[str, object]:
    """Return ``record[field]`` when it is a mapping, else fail closed."""
    value = record.get(field)
    if not isinstance(value, Mapping):
        raise ValueError(f"{field} must be an object")
    return value


def json_record_bytes(record: Mapping[str, object]) -> bytes:
    """Serialise one record to the bytes every published JSON artefact uses."""
    return (
        json.dumps(dict(record), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    ).encode("utf-8")


def jsonl_record_bytes(records: Iterable[Mapping[str, object]]) -> bytes:
    """Serialise records to the compact one-object-per-line bytes the stages publish.

    Eleven modules carried this across three spellings. They are not interchangeable: the
    dict(row) form serialises this package's MappingProxyType rows, and the bare-row form
    raises "Object of type mappingproxy is not JSON serializable". dict() is kept because it
    produces identical bytes for a plain dict and works for both -- the bare form only ever
    worked because those modules happened to hold plain dicts.
    """
    return b"".join(
        (stable_json_dumps(dict(record)) + "\n").encode("utf-8") for record in records
    )


def artifact_digest(payload: bytes, count: int) -> dict[str, object]:
    """The integrity block every published artefact carries."""
    return {
        "sha256": hashlib.sha256(payload).hexdigest(),
        "byte_count": len(payload),
        "record_count": count,
    }


def bounded_read(path: Path, *, max_bytes: int) -> bytes:
    """Read one regular file, refusing symlinks and anything over ``max_bytes``.

    The cap is a parameter because it is not one number: the stage modules choose between 16, 32,
    64, 128 and 256 MiB according to what their input is allowed to be.
    """
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"input must be a regular file: {path}")
    with path.open("rb") as handle:
        payload = handle.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError(f"input exceeds {max_bytes} bytes: {path}")
    return payload


def validate_run_id(run_id: str) -> None:
    """Enforce the single run_id contract shared by every pipeline stage.

    Stages used to disagree here: this module accepted at most 80 characters
    while the download stage accepted 128 and discovery imposed no limit, so a
    long run_id could create download artifacts that extraction then refused to
    publish against. The widest previously accepted bound wins, because
    narrowing it would orphan run directories and download logs already on disk.
    """
    if (
        not isinstance(run_id, str)
        or len(run_id) > MAX_RUN_ID_LENGTH
        or not RUN_ID_PATTERN.fullmatch(run_id)
    ):
        raise ValueError(
            "run_id must be at most 128 characters, start with an ASCII "
            "alphanumeric character, and contain only ASCII alphanumerics, dot, "
            "underscore, or hyphen"
        )


def atomic_create_link(path: Path, payload: bytes) -> None:
    """Create ``path`` exactly once, or raise FileExistsError.

    Callers order dependent files by calling this in sequence, so the directory
    entries have to be durable in that order too: fsyncing only the file
    contents would let a crash reorder the links and expose a half-published
    pair.
    """
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        dir=path.parent,
    )
    temporary = Path(temporary_name)
    try:
        try:
            handle = os.fdopen(descriptor, "wb")
        except BaseException:
            os.close(descriptor)
            raise
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def _fsync_directory(directory: Path) -> None:
    """Persist the directory entry where the filesystem supports it.

    Fsyncing the directory is what keeps dependent files ordered on disk across
    a crash. Some network and virtualised filesystems reject the call outright;
    there the ordering guarantee is simply unavailable, and refusing to write at
    all would be a worse outcome than writing without it. Real I/O failures
    still propagate.
    """
    descriptor = os.open(directory, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    except OSError as exc:
        if exc.errno not in DIRECTORY_FSYNC_UNSUPPORTED:
            raise
    finally:
        os.close(descriptor)


def write_csv_atomic(
    path: Path,
    fields: Sequence[str],
    rows: Iterable[Mapping[str, str]],
    *,
    lineterminator: str,
    extrasaction: str = "raise",
) -> None:
    """Replace ``path`` with a CSV of ``rows``, or leave it untouched.

    ``lineterminator`` has no default on purpose. csv.DictWriter defaults to
    CRLF, and the two callers here disagree: download logs are CRLF and
    discovery logs are LF. Both formats are already on disk and read back by
    later stages, so picking a default would silently rewrite one of them.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    temporary = Path(temporary_name)
    try:
        try:
            handle = os.fdopen(descriptor, "w", newline="", encoding="utf-8")
        except BaseException:
            os.close(descriptor)
            raise
        with handle:
            writer = csv.DictWriter(
                handle,
                fieldnames=fields,
                extrasaction=extrasaction,
                lineterminator=lineterminator,
            )
            writer.writeheader()
            writer.writerows(rows)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def write_new_bytes(path: Path, payload: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(payload)
        handle.flush()
        os.fsync(handle.fileno())


def source_identity(declared_revision: str) -> dict[str, object]:
    """Return source-bound provenance while preserving the caller's declaration."""
    if (
        not isinstance(declared_revision, str)
        or not declared_revision.strip()
        or declared_revision != declared_revision.strip()
    ):
        raise ValueError("source_revision must be a non-empty stripped string")

    package_root = Path(__file__).resolve().parent
    digest = hashlib.sha256()
    for path in sorted(package_root.rglob("*.py")):
        relative = path.relative_to(package_root).as_posix().encode("utf-8")
        digest.update(len(relative).to_bytes(4, "big"))
        digest.update(relative)
        payload = path.read_bytes()
        digest.update(len(payload).to_bytes(8, "big"))
        digest.update(payload)
    tree_sha256 = digest.hexdigest()

    repository = next(
        (parent for parent in package_root.parents if (parent / ".git").exists()),
        None,
    )
    revision = f"tree-sha256:{tree_sha256}"
    dirty: bool | None = None
    if repository is not None:
        try:
            revision = subprocess.run(
                ["git", "-C", str(repository), "rev-parse", "HEAD"],
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
            dirty = bool(
                subprocess.run(
                    ["git", "-C", str(repository), "status", "--porcelain"],
                    check=True,
                    capture_output=True,
                    text=True,
                ).stdout
            )
        except (OSError, subprocess.SubprocessError):
            revision = f"tree-sha256:{tree_sha256}"
            dirty = None

    return {
        "code_revision": revision,
        "source_tree_sha256": tree_sha256,
        "checkout_dirty": dirty,
        "declared_code_revision": declared_revision,
    }


def release_reservation(descriptor: int) -> None:
    try:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def _reservation_lock_path(output_dir: Path) -> Path:
    return output_dir.parent / f".{output_dir.name}.publishing"


def reserve_output_path(output_dir: Path) -> int:
    """Reserve one output name, blocking only a publisher of that same name.

    The lock is deliberately scoped to this output rather than to its parent:
    the parent is the shared results root, so locking it would serialise
    unrelated runs and report them as reservation conflicts. It also blocks
    rather than failing fast, so a caller racing for the same name waits and
    then gets the accurate "already exists" verdict instead of a spurious one.
    The OS releases the lock if the owner dies, so no reservation ever needs
    manual clearing; the leftover lock file itself carries no meaning. A staging
    directory can still survive a kill, since its cleanup runs in an except
    block -- that debris is inert because publishing renames staging into place
    rather than building the output in situ.
    """
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(
        _reservation_lock_path(output_dir), os.O_CREAT | os.O_RDWR, 0o600
    )
    try:
        acquire_publication_lock(
            descriptor, f"run directory {output_dir}", shared=False
        )
        if output_dir.exists():
            raise ValueError(f"output directory already exists: {output_dir}")
    except BaseException:
        release_reservation(descriptor)
        raise
    return descriptor


def prepare_output_publish(output_dir: Path) -> tuple[Path, int]:
    """Reserve an output path and create staging, rolling back either failure."""
    reservation = reserve_output_path(output_dir)
    try:
        temporary = Path(
            tempfile.mkdtemp(prefix=f".{output_dir.name}.", dir=output_dir.parent)
        )
    except Exception:
        release_reservation(reservation)
        raise
    return temporary, reservation
