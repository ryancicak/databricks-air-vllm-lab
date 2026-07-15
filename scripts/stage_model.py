#!/usr/bin/env python3
"""Validate a pinned model snapshot and upload it to a UC Volume."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import pathlib
import sys
import time
from typing import Any

from databricks.sdk import WorkspaceClient
from databricks.sdk.errors import NotFound


def volume_path(value: str) -> tuple[str, str, str]:
    parts = value.split("/")
    if (
        "\\" in value
        or "\x00" in value
        or any(ord(character) < 32 for character in value)
        or len(parts) < 5
        or parts[:2] != ["", "Volumes"]
        or any(part in ("", ".", "..") for part in parts[2:])
    ):
        raise argparse.ArgumentTypeError(
            "destination must start with /Volumes/<catalog>/<schema>/<volume>"
        )
    return parts[2], parts[3], parts[4]


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(16 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(path: pathlib.Path) -> dict[str, Any]:
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(manifest.get("files"), dict) or not manifest["files"]:
        raise RuntimeError("manifest must contain a non-empty files object")
    return manifest


def validate_local_snapshot(source: pathlib.Path, manifest: dict[str, Any]) -> int:
    expected_files = set(manifest["files"])
    actual_files = {
        str(path.relative_to(source))
        for path in source.rglob("*")
        if path.is_file() and path.relative_to(source).parts[0] != ".cache"
    }
    missing = sorted(expected_files - actual_files)
    unexpected = sorted(actual_files - expected_files)
    if missing or unexpected:
        raise RuntimeError(
            f"local inventory mismatch: missing={missing}, unexpected={unexpected}"
        )

    total = 0
    for relative, expected in manifest["files"].items():
        local = source / relative
        size = local.stat().st_size
        total += size
        if size != expected["size"]:
            raise RuntimeError(
                f"size mismatch for {relative}: {size} != {expected['size']}"
            )
        actual_hash = sha256_file(local)
        if actual_hash != expected["sha256"]:
            raise RuntimeError(
                f"SHA-256 mismatch for {relative}: {actual_hash} != {expected['sha256']}"
            )
        print(f"LOCAL_VALID={relative}:{size}:{actual_hash}", flush=True)
    return total


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=pathlib.Path)
    parser.add_argument("--manifest", required=True, type=pathlib.Path)
    parser.add_argument("--destination", required=True)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--parallelism", type=int, default=8)
    args = parser.parse_args()

    if not args.source.is_dir():
        parser.error("--source must be a local directory")
    if not args.manifest.is_file():
        parser.error("--manifest must be a local file")
    if not 1 <= args.parallelism <= 64:
        parser.error("--parallelism must be between 1 and 64")

    sdk_version = importlib.metadata.version("databricks-sdk")
    numeric_version = tuple(int(part) for part in sdk_version.split(".")[:2])
    if numeric_version < (0, 72):
        raise RuntimeError(
            f"databricks-sdk 0.72.0 or newer is required, found {sdk_version}"
        )

    catalog, schema, volume = volume_path(args.destination)
    destination = args.destination.rstrip("/")
    manifest = load_manifest(args.manifest)
    started = time.monotonic()
    expected_total = validate_local_snapshot(args.source, manifest)

    workspace = WorkspaceClient(profile=args.profile)
    volume_info = workspace.volumes.read(f"{catalog}.{schema}.{volume}")
    workspace.files.create_directory(destination)
    print(
        f"DESTINATION_READY={destination}:{volume_info.volume_type.value}:sdk-{sdk_version}",
        flush=True,
    )

    for relative, expected in manifest["files"].items():
        local = args.source / relative
        remote = f"{destination}/{relative}"
        try:
            current_size = workspace.files.get_metadata(remote).content_length
        except NotFound:
            current_size = None

        if current_size is not None:
            if current_size == expected["size"]:
                print(f"REMOTE_SIZE_VALID_SKIP={relative}:{current_size}", flush=True)
                continue
            raise RuntimeError(
                f"refusing to overwrite {relative}: remote size {current_size}, "
                f"expected {expected['size']}"
            )

        print(f"UPLOAD_STARTED={relative}:{expected['size']}", flush=True)
        workspace.files.upload_from(
            remote,
            str(local),
            overwrite=False,
            use_parallel=True,
            parallelism=args.parallelism,
        )
        remote_size = workspace.files.get_metadata(remote).content_length
        if remote_size != expected["size"]:
            raise RuntimeError(
                f"remote size mismatch for {relative}: {remote_size} != {expected['size']}"
            )
        print(f"UPLOAD_COMPLETE={relative}:{remote_size}", flush=True)

    remote_total = sum(
        workspace.files.get_metadata(f"{destination}/{name}").content_length
        for name in manifest["files"]
    )
    if remote_total != expected_total:
        raise RuntimeError(
            f"remote byte total {remote_total} != local total {expected_total}"
        )
    print(
        "STAGING_COMPLETE="
        + json.dumps(
            {
                "repo_id": manifest["repo_id"],
                "revision": manifest["revision"],
                "file_count": len(manifest["files"]),
                "bytes": remote_total,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "note": "Remote content hashes are recomputed by the AIR runtime before load.",
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"STAGING_FAILED={type(exc).__name__}:{exc}", file=sys.stderr)
        raise
