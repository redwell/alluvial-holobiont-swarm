"""Zero-dependency `.env` loader supporting both OPENAI_API_KEY and OPEN_AI_KEY."""

from __future__ import annotations

import os
from pathlib import Path


def load_dotenv(dotenv_path: str | Path | None = None, *, override: bool = False) -> Path | None:
    """Load key=value pairs from `.env` in cwd or ancestor directories without external deps."""
    target: Path | None = None
    if dotenv_path is not None:
        candidate = Path(dotenv_path)
        if candidate.is_file():
            target = candidate
    else:
        for base in [Path.cwd(), *Path.cwd().parents]:
            candidate = base / ".env"
            if candidate.is_file():
                target = candidate
                break

    if target is None:
        return None

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not key:
            continue
        # Strip matching surrounding quotes or inline unquoted comments
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        elif " #" in val:
            val = val.split(" #", 1)[0].strip()

        if override or key not in os.environ:
            os.environ[key] = val

    return target


def resolve_openai_api_key(explicit_key: str | None = None) -> str:
    """Resolve OpenAI key from argument, OPENAI_API_KEY, or OPEN_AI_KEY (auto-loading .env)."""
    if explicit_key:
        return explicit_key
    load_dotenv()
    return os.environ.get("OPENAI_API_KEY") or os.environ.get("OPEN_AI_KEY") or ""
