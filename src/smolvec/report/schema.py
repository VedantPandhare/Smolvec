"""The report.json schema (v1), shipped with the package."""

from __future__ import annotations

import json
from importlib import resources
from typing import Any


def load_schema() -> dict[str, Any]:
    text = resources.files("smolvec.report").joinpath("schema_v1.json").read_text("utf-8")
    return json.loads(text)
