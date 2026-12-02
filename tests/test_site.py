"""The project page: its numbers come from the committed tables, its links resolve, and nothing is typed by hand."""
import importlib.util
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "site"


def _gen():
    spec = importlib.util.spec_from_file_location("gen_data", SITE / "scripts" / "gen_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_headline_numbers_are_the_table_cells():
    facts = _gen().build()
    across = (ROOT / "paper" / "tables" / "across.tex").read_text()
    row = next(line for line in across.splitlines() if line.startswith("NFT, PickScore, paper"))
    # the printed cells, as they appear in the committed table
    assert f"{facts['gain']}" == "96%" and "96\\%" in row
    assert facts["div"] == "+25%" and "$+25\\%$" in row
    assert facts["drift"] == "-23%" and "$-23\\%$" in row
    assert facts["passes"] == "1"


def test_matched_rows_cover_the_table_and_keep_its_printed_values():
    facts = _gen().build()
    table = (ROOT / "paper" / "tables" / "perceptual16_matched.tex").read_text()
    labels = [r["label"] for r in facts["matched"]]
    assert len(labels) == len(set(labels)) == 8
    for r in facts["matched"]:
        assert r["dpick"] in table and r["clip"] in table, r["label"]


def test_no_hand_typed_numbers_in_filled_spans():
    html = (SITE / "home" / "index.html").read_text()
    filled = re.findall(r'<span data-v="[^"]+"></span>|<code data-v="[^"]+"></code>', html)
    assert filled, "the page should fill its numbers from FACTS"
    for match in re.finditer(r'data-v="[^"]+">([^<]*)<', html):
        assert match.group(1) == "", "data-v elements must be empty in the source"


def test_built_page_passes_the_link_check(tmp_path):
    facts = _gen().build()
    home = tmp_path / "home"
    shutil.copytree(SITE / "home", home)
    (home / "data").mkdir(exist_ok=True)
    (home / "data" / "facts.js").write_text("window.FACTS = " + __import__("json").dumps(facts) + ";\n")
    dist = tmp_path / "dist"
    shutil.copytree(home, dist)
    result = subprocess.run([sys.executable, str(SITE / "scripts" / "check_site.py"), str(dist)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_check_site_rejects_root_absolute_links(tmp_path):
    (tmp_path / "index.html").write_text('<a href="/late-activation/x">x</a>')
    result = subprocess.run([sys.executable, str(SITE / "scripts" / "check_site.py"), str(tmp_path)],
                            capture_output=True, text=True)
    assert result.returncode == 1 and "root-absolute" in result.stdout
