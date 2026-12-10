"""Write the CLI reference the website's /docs page renders (website/lib/cli-reference.json).

The JSON is generated from the Typer app itself, so the docs can't drift from the CLI;
tests/test_cli_docs.py fails when the committed file is out of date. Run after changing a
command or option:

    uv run python scripts/export_cli_docs.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path, PurePath

import typer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from smolvec import __version__  # noqa: E402
from smolvec.cli import app  # noqa: E402
from smolvec.config import TEMPLATE  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "website" / "lib" / "cli-reference.json"
KINDS = {"str": "text", "int": "integer", "float": "number", "Path": "path", "bool": "flag"}


def _kind(param) -> str:
    if getattr(param, "is_flag", False):
        return "flag"
    descriptor = getattr(param, "type_descriptor", None)
    annotation = getattr(descriptor, "annotation", None)
    name = getattr(annotation, "__name__", None) or str(annotation)
    for key, kind in KINDS.items():
        if key in name:
            return kind
    return "text"


def _default(value):
    if value is None or value == ():
        return None
    if isinstance(value, PurePath):
        return value.as_posix()
    if isinstance(value, (bool, int, float, str)):
        return value
    return str(value)


def build() -> dict:
    group = typer.main.get_command(app)
    commands = []
    for name, command in group.commands.items():
        params = []
        for p in command.params:
            if p.name == "help":
                continue
            argument = type(p).__name__.endswith("Argument")
            params.append(
                {
                    "name": p.name,
                    "argument": argument,
                    "flags": [] if argument else [*p.opts, *p.secondary_opts],
                    "metavar": getattr(p, "metavar", None) if argument else None,
                    "kind": _kind(p),
                    "required": bool(p.required),
                    "default": None if argument else _default(p.default),
                    "min": getattr(p, "min", None),
                    "max": getattr(p, "max", None),
                    "help": (getattr(p, "help", None) or "").strip(),
                }
            )
        commands.append({"name": name, "help": (command.help or "").strip(), "params": params})
    return {"version": __version__, "commands": commands, "config_template": TEMPLATE}


def render() -> str:
    return json.dumps(build(), indent=2, ensure_ascii=False) + "\n"


if __name__ == "__main__":
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(render(), encoding="utf-8", newline="\n")
    print(f"wrote {OUT}")
