#!/usr/bin/env python3
"""Check the built page: every local link and image resolves inside dist/, no root-absolute links (they would break
under the project-page base path), and every #anchor exists. External links are not fetched."""
import re
import sys
from pathlib import Path

dist = Path(sys.argv[1]).resolve()
problems = []
for html in sorted(dist.rglob("*.html")):
    text = html.read_text(encoding="utf-8")
    ids = set(re.findall(r'\sid="([^"]+)"', text))
    for url in re.findall(r'\s(?:href|src)="([^"]+)"', text):
        if url.startswith(("http://", "https://", "mailto:", "data:")):
            continue
        if url.startswith("#"):
            if url[1:] and url[1:] not in ids:
                problems.append(f"{html.name}: missing anchor {url}")
            continue
        if url.startswith("/"):
            problems.append(f"{html.name}: root-absolute {url} breaks under the project base path")
            continue
        target = (html.parent / url.split("#")[0].split("?")[0]).resolve()
        if target.is_dir():
            target = target / "index.html"
        if not target.exists():
            problems.append(f"{html.name}: missing {url}")
if problems:
    print("\n".join(problems))
    sys.exit(1)
print(f"site ok: {dist}")
