#!/usr/bin/env bash
# Generate the page data, copy the page into dist/, and check the result. Output: site/dist/ (static files).
set -euo pipefail
cd "$(dirname "$0")"
python3 scripts/gen_data.py
rm -rf dist && mkdir dist
cp -R home/. dist/
find dist \( -name '*.md' -o -name '*.py' -o -name '.DS_Store' \) -delete
python3 scripts/check_site.py dist
