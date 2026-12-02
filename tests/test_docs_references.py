"""Every repository path that README.md or docs/*.md names in backticks exists."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
PATH = re.compile(r"`((?:configs|results|scripts|paper|tests|src|toy|docs|environments|third_party)/[^`\s]+)`")


def test_referenced_paths_exist():
    missing = []
    for doc in DOCS:
        for match in PATH.finditer(doc.read_text(encoding="utf-8")):
            name = match.group(1).rstrip(".,;:)")
            if any(c in name for c in "*<>{}"):
                continue  # a pattern or placeholder, not a file
            if not (ROOT / name).exists():
                missing.append(f"{doc.relative_to(ROOT)}: {name}")
    assert not missing, "\n".join(missing)
