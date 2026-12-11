"""Verify every payload listed in the Code and Data Supplement manifest."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path, PurePosixPath


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "MANIFEST.sha256"
LINE_PATTERN = re.compile(r"(?P<digest>[0-9a-f]{64})  (?P<name>.+)")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def safe_relative_name(name: str) -> bool:
    path = PurePosixPath(name)
    return (
        bool(name)
        and "\\" not in name
        and not path.is_absolute()
        and ".." not in path.parts
        and ":" not in path.parts[0]
    )


def main() -> None:
    if not MANIFEST.is_file():
        raise SystemExit(f"FAIL: missing manifest: {MANIFEST}")

    expected: dict[str, str] = {}
    for line_number, line in enumerate(
        MANIFEST.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        match = LINE_PATTERN.fullmatch(line)
        if match is None:
            raise SystemExit(
                f"FAIL: malformed manifest line {line_number}"
            )
        name = match.group("name")
        if not safe_relative_name(name):
            raise SystemExit(
                f"FAIL: unsafe manifest path on line {line_number}: {name!r}"
            )
        if name in expected:
            raise SystemExit(f"FAIL: duplicate manifest entry: {name}")
        expected[name] = match.group("digest")

    failures: list[str] = []
    for name, wanted in sorted(expected.items()):
        path = ROOT.joinpath(*PurePosixPath(name).parts)
        if not path.is_file():
            failures.append(f"missing: {name}")
            continue
        observed = sha256(path)
        if observed != wanted:
            failures.append(
                f"hash mismatch: {name} "
                f"(wanted {wanted}, observed {observed})"
            )

    if failures:
        for failure in failures:
            print(f"FAIL: {failure}")
        raise SystemExit(1)

    print(f"Verified {len(expected)} manifested files.")
    print("PASS: every manifested file matches its SHA-256 digest")


if __name__ == "__main__":
    main()
