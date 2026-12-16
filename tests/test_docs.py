"""Run the Python examples of the documentation pages, so the docs cannot drift from the API.

Every ```python block of a page in docs/source runs in order in one namespace per page,
from the repository root. A block preceded by an ``<!-- no-test -->`` line (invisible in
the rendered page) is skipped, e.g. because it needs the network.
"""

import os
import re
import warnings
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = sorted((ROOT / "docs" / "source").glob("*.md"))
BLOCK = re.compile(r"(<!-- no-test -->\s*\n)?```python\n(.*?)```", re.S)


def blocks(page: Path):
    return [code for skip, code in BLOCK.findall(page.read_text()) if not skip]


@pytest.mark.parametrize("page", [p for p in PAGES if blocks(p)], ids=lambda p: p.name)
def test_page_examples_run(page, monkeypatch):
    monkeypatch.chdir(ROOT)
    namespace = {"__name__": f"docs_{page.stem}"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # pages may demonstrate warnings
        for i, code in enumerate(blocks(page)):
            try:
                exec(compile(code, f"{page.name}[block {i}]", "exec"), namespace)
            except Exception as exc:  # pragma: no cover - the message is the point
                raise AssertionError(f"{page.name}, python block {i} failed: {exc!r}\n{code}") from exc
    os.chdir(ROOT)
