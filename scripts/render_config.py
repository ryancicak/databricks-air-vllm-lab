#!/usr/bin/env python3
"""Render the local AIR test template with validated UC Volume paths."""

from __future__ import annotations

import argparse
import pathlib
import re


def volume_path(value: str, label: str) -> str:
    if not re.fullmatch(
        r"/Volumes/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.@/-]+)?",
        value,
    ):
        raise SystemExit(f"{label} must be an absolute UC Volume path")
    if any(part in (".", "..") for part in pathlib.PurePosixPath(value).parts):
        raise SystemExit(f"{label} must not contain relative path components")
    return value.rstrip("/")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--result-dir", required=True)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing rendered output file",
    )
    args = parser.parse_args()

    root = pathlib.Path(__file__).resolve().parent.parent
    replacements = {
        "__ABSOLUTE_CODE_ROOT__": str(root),
        "__MODEL_DIR__": volume_path(args.model_dir, "--model-dir"),
        "__RESULT_DIR__": volume_path(args.result_dir, "--result-dir"),
    }
    rendered = (
        root / "config" / "qwen3vl-32b-h100-zero-egress.template.yaml"
    ).read_text(encoding="utf-8")
    for placeholder, value in replacements.items():
        rendered = rendered.replace(placeholder, value)
    unresolved = re.findall(r"__[A-Z_]+__", rendered)
    if unresolved:
        raise SystemExit(f"Unresolved placeholders: {sorted(set(unresolved))}")
    if args.output.exists() and not args.overwrite:
        raise SystemExit(f"Refusing to overwrite existing file: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")
    print(args.output.resolve())


if __name__ == "__main__":
    main()
