"""The tutorial pages in ``docs/kern/`` ask only for figures that their modules hold.

A page names its figures in the JSON of an ``{anywidget}`` block, and the docs build
does not look inside it, so a wrong name would leave an empty box on the site.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest


pytestmark = pytest.mark.docs

KERN = Path(__file__).resolve().parents[1] / "docs/kern"
PAGES = sorted(KERN.glob("kern_*.md"))
WIDGET = re.compile(
    r"\{anywidget\} figures/([\w-]+)\.mjs\n.*?\n\n(\{.*?\n\})\n:::", re.DOTALL
)


def test_every_module_has_its_page() -> None:
    modules = {path.stem for path in (KERN / "figures").glob("*.mjs")}
    assert modules == {page.stem.removeprefix("kern_") for page in PAGES}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.stem)
def test_a_page_and_its_module_hold_the_same_figures(page: Path) -> None:
    name = page.stem.removeprefix("kern_")
    module = (KERN / "figures" / f"{name}.mjs").read_text(encoding="utf-8")
    listed = re.search(r"^const FIGURES = \{(.*?)\};$", module, re.MULTILINE)
    assert listed is not None
    text = page.read_text(encoding="utf-8")
    blocks = WIDGET.findall(text)
    assert len(blocks) == text.count("{anywidget}")
    asked = []
    for source, model in blocks:
        assert source == name
        figure = json.loads(model)
        assert figure["alt"]
        asked.append(figure["figure"])
    assert sorted(asked) == sorted(one.strip() for one in listed[1].split(","))


def test_every_page_is_in_the_contents_and_the_sidebar() -> None:
    contents = (KERN.parent / "notebooks/tutorials.md").read_text(encoding="utf-8")
    sidebar = (KERN.parent / "myst.yml").read_text(encoding="utf-8")
    for page in PAGES:
        label = page.stem.replace("_", "-")
        assert f"](#{label})" in contents, page.name
        assert f"- file: kern/{page.name}" in sidebar, page.name
