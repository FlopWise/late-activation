"""The paper's tables regenerate byte for byte from the held-out summaries shipped in results/."""
import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_make_tables():
    spec = importlib.util.spec_from_file_location("make_tables", ROOT / "paper" / "make_tables.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tables_regenerate_identically(tmp_path):
    make_tables = _load_make_tables()
    make_tables.OUT = tmp_path
    make_tables.main()
    committed = sorted((ROOT / "paper" / "tables").glob("*.tex"))
    assert committed, "paper/tables/*.tex is missing"
    assert sorted(p.name for p in tmp_path.glob("*.tex")) == [p.name for p in committed]
    for path in committed:
        assert (tmp_path / path.name).read_text() == path.read_text(), path.name
