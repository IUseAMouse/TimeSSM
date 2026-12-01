"""dataset_card: the tables of the public card, from a manifest."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import dataset_card as C  # noqa: E402


def test_the_parts_the_licences_and_one_row_per_source(tmp_path):
    (tmp_path / "sources_d").mkdir()
    (tmp_path / "DATA_b.md").write_text("| Subset | Rate | Holder | Licence | Origin | T |\n|---|---|---|---|---|---|\n"
                                        "| `epa_ozone`, `_no2` | H | US EPA | Public domain | x | y |\n")
    (tmp_path / "sources_d" / "city.md").write_text("| `paris_*` | H | Ville de Paris | ODbL | x | y |\n")
    row = lambda n, **kw: {"n_series": n, "n_obs": n * 1000, "freq": "H", **kw}
    manifest = {"PEMS04": row(3), "synth_arima_H": row(5), "synth_arima_D": row(5), "synth_state_H": row(2, n_items=1, license=""),
                "epa_ozone": row(4, license="Public domain (US EPA)", origin="https://aqs.epa.gov", domain="air quality"),
                "epa_no2": row(1, license="Public domain (US EPA)", origin="https://aqs.epa.gov", domain="air quality"),
                "paris_bikes_H": row(2, license="ODbL-1.0", origin="https://opendata.paris.fr", domain="transport")}
    assert [C.kind(n, e) for n, e in manifest.items()] == ["base", "synthetic", "synthetic", "synthetic", "collected", "collected", "collected"]
    text = C.tables(manifest, tmp_path)
    assert "| GiftEvalPretrain, converted | 1 | 3 | 0.000 |" in text and "| Collected sources | 3 | 7 |" in text
    assert "| Public domain | 2 | 5 | 0.000 |  |" in text and "| ODbL-1.0 | 1 | 2 | 0.000 | yes |" in text
    assert "| `epa_ozone`, `epa_no2` | H | 5 | 5,000 | air quality | US EPA | Public domain | https://aqs.epa.gov |" in text
    assert "| transport | Ville de Paris | ODbL-1.0 |" in text
    with pytest.raises(SystemExit, match="unknown_H"):
        C.tables({"unknown_H": row(1, license="CC0-1.0")}, tmp_path)
    assert "| `synth_arima` | 2 | 10 |" in text and "| `synth_state` | 1 | 2 |" in text and "`PEMS04`." in text
    assert [C.licence(t) for t in ("etalab-2.0", "CC0-1.0 (NOAA policy as the SURFRAD readme states it)", "US government work (public domain)",
                                   "Open Government Licence v3.0", "CC0-1.0 (NASA SPDF); CC-BY-4.0 (GFZ indices)", "CC-BY-4.0")] == [
        "Licence Ouverte 2.0 (Etalab)", "CC0-1.0", "Public domain", "OGL-UK-3.0", "CC0-1.0 (NASA SPDF); CC-BY-4.0 (GFZ indices)", "CC-BY-4.0"]
