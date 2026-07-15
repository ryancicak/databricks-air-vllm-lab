#!/usr/bin/env python3
"""Run AIR CLI 0.1.0 Jobs commands with an OAuth M2M profile.

AIR CLI 0.1.0 shells out to a U2M-only token command when it submits or reads
Jobs runs. This compatibility shim keeps authentication inside the Databricks
SDK and never places the short-lived token in arguments, environment variables,
stdout, or files.
"""

from __future__ import annotations

import importlib.metadata
import os
import pathlib
import shlex
import shutil
import sys
from typing import Any


SUPPORTED_AIR_VERSION = "0.1.0"


def _air_executable() -> pathlib.Path:
    executable = shutil.which("air")
    if not executable:
        raise RuntimeError("The AIR CLI was not found on PATH")
    return pathlib.Path(executable).resolve()


def _air_python(executable: pathlib.Path) -> pathlib.Path:
    first_line = executable.open("rb").readline().decode("utf-8").strip()
    if not first_line.startswith("#!"):
        raise RuntimeError(f"AIR executable has no Python shebang: {executable}")
    parts = shlex.split(first_line[2:])
    if not parts:
        raise RuntimeError(f"AIR executable has an empty shebang: {executable}")
    if pathlib.Path(parts[0]).name == "env":
        if len(parts) != 2:
            raise RuntimeError(f"Unsupported AIR shebang: {first_line}")
        resolved = shutil.which(parts[1])
        if not resolved:
            raise RuntimeError(f"AIR Python was not found on PATH: {parts[1]}")
        return pathlib.Path(resolved).absolute()
    interpreter = pathlib.Path(parts[0])
    if not interpreter.is_absolute():
        raise RuntimeError(f"AIR shebang is not absolute: {first_line}")
    return interpreter


def _reexec_with_air_python(executable: pathlib.Path) -> None:
    interpreter = _air_python(executable)
    current = pathlib.Path(sys.executable)
    # Canonicalize directory aliases such as macOS /tmp -> /private/tmp, but do
    # not resolve the final Python symlink. Distinct virtual environments often
    # point at the same base interpreter and must not be treated as identical.
    canonical_interpreter = interpreter.parent.resolve() / interpreter.name
    canonical_current = current.parent.resolve() / current.name
    if canonical_current == canonical_interpreter:
        return
    os.execv(
        str(interpreter),
        [str(interpreter), str(pathlib.Path(__file__).resolve()), *sys.argv[1:]],
    )


def _sdk_auth_headers(workspace: Any, retry_login: bool = True) -> dict[str, str]:
    del retry_login
    headers = workspace.config.authenticate()
    if not any(name.lower() == "authorization" for name in headers):
        raise RuntimeError("Databricks SDK returned no Authorization header")
    return headers


def main() -> int | None:
    executable = _air_executable()
    _reexec_with_air_python(executable)

    installed_version = importlib.metadata.version("databricks-air")
    if installed_version != SUPPORTED_AIR_VERSION:
        raise SystemExit(
            "Unsupported AIR CLI version "
            f"{installed_version}; retest or remove the M2M compatibility shim"
        )

    from cli import jobs_api_client

    jobs_api_client._get_auth_headers = _sdk_auth_headers

    from cli.cli_entrypoint import main as air_main

    return air_main(sys.argv[1:])


if __name__ == "__main__":
    raise SystemExit(main())
