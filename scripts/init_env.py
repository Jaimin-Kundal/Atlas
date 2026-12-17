"""Create a local .env from .env.example with freshly generated random secrets.

    uv run python -m scripts.init_env

Refuses to overwrite an existing .env. Prints only variable NAMES, never values.
"""

import os
import secrets
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / ".env.example"
TARGET = ROOT / ".env"

GENERATED = {
    "POSTGRES_PASSWORD": lambda: secrets.token_urlsafe(32),
    "JWT_SECRET": lambda: secrets.token_urlsafe(48),
    "SEED_ADMIN_PASSWORD": lambda: secrets.token_urlsafe(24),
    "SEED_MEMBER_PASSWORD": lambda: secrets.token_urlsafe(24),
}


def render(template: str) -> str:
    lines = []
    for line in template.splitlines():
        name, sep, _ = line.partition("=")
        if sep and name in GENERATED:
            line = f"{name}={GENERATED[name]()}"
        lines.append(line)
    return "\n".join(lines) + "\n"


def main() -> None:
    if TARGET.exists():
        sys.exit(f"{TARGET.name} already exists; not overwriting it.")
    content = render(TEMPLATE.read_text())
    # Create with owner-only permissions from the start (no window where others can read it).
    fd = os.open(TARGET, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as fh:
        fh.write(content)
    print(f"Created {TARGET.name} (mode 600) with generated values for: {', '.join(GENERATED)}")
    print("Demo passwords are in that file; open it yourself to read them.")


if __name__ == "__main__":
    main()
