"""audit_overlap: every dataset under the reference root is a reference, whether it sits at
the top or one level down under its frequencies (the second kind used to be skipped)."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("audit_overlap", ROOT / "scripts" / "audit_overlap.py")
AO = importlib.util.module_from_spec(spec)
spec.loader.exec_module(AO)


def test_nested_datasets_are_references_too(tmp_path):
    for rel in ("m4_monthly", "electricity/15T", "electricity/H", "solar/10T"):
        (tmp_path / rel).mkdir(parents=True)
        (tmp_path / rel / "state.json").write_text("{}")
    (tmp_path / "README.md").write_text("x")
    (tmp_path / "empty").mkdir()
    assert AO.reference_names(tmp_path) == ["electricity/15T", "electricity/H", "m4_monthly",
                                            "solar/10T"]
