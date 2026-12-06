"""Copy the "Review guidelines" section of AGENTS.md into Copilot's review instructions.

Codex and the geostack plugin's reviewers read ``## Review guidelines`` in
``AGENTS.md``. GitHub Copilot reads ``.github/instructions/*.instructions.md``
instead, so this script writes the same text into
``.github/instructions/code-review.instructions.md``, between two markers,
and leaves the rest of that file alone. The section in ``AGENTS.md`` is the
one to edit.

Usage::

    uv run poe review-guidelines                          # rewrite the copy
    uv run python scripts/review_guidelines.py --check    # fail if stale

``tests/test_review_guidelines.py`` runs the check.
"""

from __future__ import annotations

from pathlib import Path

import cyclopts
from loguru import logger


REPO = Path(__file__).resolve().parent.parent
AGENTS = REPO / "AGENTS.md"
TARGET = REPO / ".github" / "instructions" / "code-review.instructions.md"
HEADING = "## Review guidelines"
START = (
    "<!-- review-guidelines:start (copied from AGENTS.md"
    " by scripts/review_guidelines.py; edit it there) -->"
)
END = "<!-- review-guidelines:end -->"
NEW_FILE = '---\napplyTo: "**"\n---\n\n# Code Review Instructions\n'


def section(agents: str) -> str:
    """Return the ``## Review guidelines`` section of ``agents``, heading included.

    Args:
        agents: The text of ``AGENTS.md``.

    Returns:
        The section, from its heading to the next level-two heading, with
        trailing blank lines removed.

    Raises:
        ValueError: If ``agents`` has no ``## Review guidelines`` heading.
    """
    lines = agents.splitlines()
    try:
        start = lines.index(HEADING)
    except ValueError as err:
        raise ValueError(f"AGENTS.md has no {HEADING!r} heading") from err
    end = next(
        (i for i in range(start + 1, len(lines)) if lines[i].startswith("## ")),
        len(lines),
    )
    return "\n".join(lines[start:end]).rstrip()


def render(agents: str, target: str | None) -> str:
    """Return the instructions file with the section copied between the markers.

    Args:
        agents: The text of ``AGENTS.md``.
        target: The current instructions file, or ``None`` if it does not exist.

    Returns:
        The new text of the instructions file. A file without the markers gets
        them, with the section, appended at its end.
    """
    block = f"{START}\n\n{section(agents)}\n\n{END}"
    text = NEW_FILE if target is None else target
    if START in text and END in text:
        before = text[: text.index(START)]
        after = text[text.index(END) + len(END) :]
        return f"{before}{block}{after}"
    return f"{text.rstrip()}\n\n{block}\n"


app = cyclopts.App(help=__doc__.splitlines()[0], result_action="return_value")


@app.default
def main(*, check: bool = False) -> int:
    """Write the copy, or check that it is current.

    Args:
        check: Report a stale copy instead of rewriting it.

    Returns:
        ``0`` when the copy is current or was written, ``1`` when ``check``
        finds it stale.
    """
    current = TARGET.read_text(encoding="utf-8") if TARGET.is_file() else None
    expected = render(AGENTS.read_text(encoding="utf-8"), current)
    if current == expected:
        logger.success("{} is current", TARGET.relative_to(REPO))
        return 0
    if check:
        logger.error(
            "{} is stale: run `uv run poe review-guidelines`", TARGET.relative_to(REPO)
        )
        return 1
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    TARGET.write_text(expected, encoding="utf-8")
    logger.success("wrote {}", TARGET.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(app())
