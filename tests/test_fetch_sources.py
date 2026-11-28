"""The readers of the collectors that can be tested without the network."""

import importlib.util
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_noaa_year_without_data_leaves_the_other_years_dated(tmp_path):
    import pandas as pd
    fs = _load("fetch_sources")
    head = "Date Time, Water Level, Sigma, I, L \n"
    (tmp_path / "a.csv").write_text(head + "2015-01-01 00:00,1.207,0.004,0,0\n"
                                           "2015-01-01 01:00,,0.009,0,0\n"
                                           "2015-01-01 02:00,0.862,0.01,0,0\n")
    (tmp_path / "b.csv").write_text(head + "Error: No data was found. This product may not be "
                                           "offered at this station at the requested time.\n")
    a, b = fs._noaa_year(tmp_path / "a.csv"), fs._noaa_year(tmp_path / "b.csv")
    assert len(a) == 2 and len(b) == 0
    df = pd.concat([b, a])          # the order that broke: the empty year first
    hours = (df.t - pd.Timestamp("2015-01-01")).dt.total_seconds().to_numpy() // 3600
    assert hours.tolist() == [0, 2]
    np.testing.assert_allclose(df.v.to_numpy(np.float32), [1.207, 0.862], rtol=1e-6)
