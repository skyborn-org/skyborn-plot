#!/usr/bin/env python3
"""Strip ELF shared libraries inside wheel archives and refresh RECORD digests."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import io
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import zipfile

sys.dont_write_bytecode = True


def _find_strip_binary() -> str:
    """Locate `strip` or fall back to `llvm-strip`."""
    strip_bin = shutil.which("strip") or shutil.which("llvm-strip")
    if strip_bin is None:
        raise RuntimeError("neither 'strip' nor 'llvm-strip' is available")
    return strip_bin


def _is_shared_library(name: str) -> bool:
    """Return True for ELF shared-library wheel members."""
    return name.endswith(".so") or ".so." in pathlib.PurePosixPath(name).name


def _record_digest(data: bytes) -> str:
    """Format a PEP 376 URL-safe base64 SHA-256 digest without padding."""
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode("ascii")
    return f"sha256={digest}"


def _clone_zip_info(info: zipfile.ZipInfo) -> zipfile.ZipInfo:
    """Copy stable entry metadata while dropping stale CRC/size/data-descriptor flags."""
    cloned = zipfile.ZipInfo(filename=info.filename, date_time=info.date_time)
    cloned.compress_type = info.compress_type
    cloned.comment = info.comment
    cloned.extra = info.extra
    cloned.create_system = info.create_system
    cloned.create_version = info.create_version
    cloned.extract_version = info.extract_version
    cloned.external_attr = info.external_attr
    cloned.internal_attr = info.internal_attr
    return cloned


def strip_wheel(wheel_path: pathlib.Path, *, strip_bin: str | None = None) -> tuple[int, int, int]:
    """Strip shared libraries inside `wheel_path` atomically and update its RECORD file.

    Returns ``(stripped_count, before_bytes, after_bytes)``.
    """
    if not wheel_path.is_file():
        raise FileNotFoundError(f"wheel not found: {wheel_path}")
    resolved_strip = strip_bin if strip_bin is not None else _find_strip_binary()
    before_bytes = wheel_path.stat().st_size
    orig_mode = wheel_path.stat().st_mode & 0o777

    with tempfile.TemporaryDirectory(prefix="wheel_strip_") as scratch:
        scratch_dir = pathlib.Path(scratch)
        tmp_wheel = wheel_path.with_name(f".{wheel_path.name}.strip.tmp")
        try:
            stripped_count = 0
            record_info: zipfile.ZipInfo | None = None
            record_rows: list[list[str]] = []
            existing_rows: dict[str, list[str]] = {}

            with zipfile.ZipFile(wheel_path, "r") as zf_in:
                infos = zf_in.infolist()
                record_matches = [info for info in infos if info.filename.endswith(".dist-info/RECORD")]
                if len(record_matches) != 1:
                    raise ValueError(
                        f"expected exactly 1 .dist-info/RECORD in {wheel_path.name}, "
                        f"found {len(record_matches)}"
                    )
                record_info = record_matches[0]
                raw_record = zf_in.read(record_info.filename).decode("utf-8")
                for row in csv.reader(io.StringIO(raw_record)):
                    if row:
                        existing_rows[row[0]] = row

                with zipfile.ZipFile(tmp_wheel, "w") as zf_out:
                    for info in infos:
                        if info.filename == record_info.filename:
                            continue
                        if info.is_dir():
                            zf_out.writestr(_clone_zip_info(info), b"")
                            continue

                        data = zf_in.read(info.filename)
                        if _is_shared_library(info.filename):
                            so_tmp = scratch_dir / f"entry_{stripped_count}.so"
                            so_tmp.write_bytes(data)
                            proc = subprocess.run(
                                [resolved_strip, "--strip-unneeded", str(so_tmp)],
                                text=True,
                                capture_output=True,
                                check=False,
                            )
                            if proc.returncode != 0:
                                detail = proc.stderr.strip() or "strip failed"
                                raise RuntimeError(
                                    f"{pathlib.Path(resolved_strip).name} failed on "
                                    f"{info.filename} (exit={proc.returncode}: {detail})"
                                )
                            data = so_tmp.read_bytes()
                            stripped_count += 1
                            record_rows.append([info.filename, _record_digest(data), str(len(data))])
                        elif info.filename in existing_rows:
                            record_rows.append(existing_rows[info.filename])
                        else:
                            record_rows.append([info.filename, _record_digest(data), str(len(data))])

                        zf_out.writestr(_clone_zip_info(info), data)

                    if stripped_count == 0:
                        raise ValueError(f"no shared libraries found in {wheel_path.name}")
                    record_rows.append([record_info.filename, "", ""])
                    buf = io.StringIO()
                    writer = csv.writer(buf, lineterminator="\n")
                    writer.writerows(record_rows)
                    zf_out.writestr(_clone_zip_info(record_info), buf.getvalue().encode("utf-8"))

            os.chmod(tmp_wheel, orig_mode)
            os.replace(tmp_wheel, wheel_path)
        finally:
            if tmp_wheel.exists():
                tmp_wheel.unlink()

    after_bytes = wheel_path.stat().st_size
    return stripped_count, before_bytes, after_bytes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wheels", nargs="+", type=pathlib.Path, help="Wheel archive(s) to strip.")
    args = parser.parse_args(argv)

    try:
        strip_bin = _find_strip_binary()
        for wheel_path in args.wheels:
            count, before_bytes, after_bytes = strip_wheel(wheel_path, strip_bin=strip_bin)
            print(
                f"Stripped {wheel_path.name}: {count} shared lib(s) "
                f"({before_bytes:,} -> {after_bytes:,} bytes)"
            )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
