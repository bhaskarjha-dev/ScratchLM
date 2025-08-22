"""CLI task runner entrypoint."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import typer

app = typer.Typer(add_completion=False, no_args_is_help=True)
ROOT = Path.cwd()


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, cwd=ROOT, check=False)
    if proc.returncode != 0:
        raise typer.Exit(code=proc.returncode)


@app.command()
def test() -> None:
    """Run offline pytest suite."""
    _run([sys.executable, "-m", "pytest", "-q"])


@app.command()
def check() -> None:
    """Run Ruff and Pyrefly checks."""
    _run([sys.executable, "-m", "ruff", "check", "src", "tests"])
    _run(["uv", "run", "--no-sync", "pyrefly", "check"])
    test()


def main() -> None:
    app()
