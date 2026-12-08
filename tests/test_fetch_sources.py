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


def test_a_download_cut_short_is_tried_again_and_never_kept(tmp_path):
    import http.server
    import threading
    import zipfile
    fb = _load("fetch_sources_b")
    body = b"x" * 5000
    calls = {"n": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            calls["n"] += 1
            if self.path == "/ranged":           # cut after 2000 bytes each time, honours byte ranges
                start = int((self.headers.get("Range") or "bytes=0-")[6:-1])
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(body) - start))
                self.end_headers()
                self.wfile.write(body[start:start + 2000])
                return
            if self.path == "/empty":            # a host that stalls a robot: accepted, no body
                self.send_response(202)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path.startswith("/stream"):  # no length announced: chunks, the last one missing when cut
                self.send_response(200)
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                whole = self.path == "/stream" and calls["n"] > 1
                self.wfile.write(b"3e8\r\n" + body[:1000] + b"\r\n" + (b"fa0\r\n" + body[1000:] + b"\r\n0\r\n\r\n" if whole else b""))
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            # /flaky is cut short the first time; /dead every time.
            short = self.path == "/dead" or (self.path == "/flaky" and calls["n"] == 1)
            self.wfile.write(body[:1000] if short else body)

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        path = fb.download(f"{base}/flaky", tmp_path / "a.bin", wait=0.0)
        assert path.read_bytes() == body and calls["n"] == 2
        try:
            fb.download(f"{base}/dead", tmp_path / "b.bin", tries=2, wait=0.0)
            raise AssertionError("a truncated response was accepted")
        except IOError as e:
            assert "1000 bytes received of 5000" in str(e)
        calls["n"] = 0
        got = fb.download(f"{base}/ranged", tmp_path / "r.bin", tries=2, wait=0.0)
        assert got.read_bytes() == body and calls["n"] == 3        # 2000 + 2000 + 1000, never from the start again
        try:
            fb.download(f"{base}/empty", tmp_path / "c.bin", tries=2, wait=0.0)
            raise AssertionError("an empty answer was accepted")
        except IOError as e:
            assert "empty answer" in str(e) and not (tmp_path / "c.bin").exists()
        assert not (tmp_path / "b.bin").exists()
        calls["n"] = 0
        assert fb.download(f"{base}/stream", tmp_path / "s.bin", wait=0.0).read_bytes() == body and calls["n"] == 2
        try:
            fb.download(f"{base}/stream_dead", tmp_path / "d.bin", tries=2, wait=0.0)
            raise AssertionError("a stream cut short was accepted")
        except IOError as e:
            assert "a stream cut short" in str(e) and not (tmp_path / "d.bin").exists()
        # An archive truncated by an earlier run is set aside and fetched again.
        fb.RAW = tmp_path
        (tmp_path / "flaky.zip").write_bytes(b"PK\x03\x04 not a whole archive")
        calls["n"] = 5
        got = fb.cached(f"{base}/flaky.zip")
        assert got.read_bytes() == body and (tmp_path / "flaky.zip.bad").exists()
        assert not zipfile.is_zipfile(tmp_path / "flaky.zip.bad")
    finally:
        server.shutdown()


def test_a_connection_dropped_is_tried_again_and_a_site_list_is_kept(tmp_path, monkeypatch):
    import http.server
    import threading
    fb, fs = _load("fetch_sources_b"), _load("fetch_sources")
    listing = b"# comment\nagency_cd\tsite_no\nUSGS\t0101\nUSGS\t0202\n"
    calls = {"n": 0}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            calls["n"] += 1
            if calls["n"] == 1:                      # the first connection is dropped without an answer
                self.connection.close()
                return
            self.send_response(200)
            self.send_header("Content-Length", str(len(listing)))
            self.end_headers()
            self.wfile.write(listing)

        def log_message(self, *a):
            pass

    server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        got = fb.download(f"{base}/x", tmp_path / "x.rdb", wait=0.0)
        assert got.read_bytes() == listing and calls["n"] == 2
        # The list of a state is asked once and read from the cache afterwards.
        real = fs.download
        monkeypatch.setattr(fs, "download", lambda url, path, *a, **k: real(f"{base}/sites", path, wait=0.0))
        assert fs.usgs_sites(tmp_path, "co") == ["0101", "0202"]
        before = calls["n"]
        assert fs.usgs_sites(tmp_path, "co") == ["0101", "0202"] and calls["n"] == before
    finally:
        server.shutdown()


def test_the_texas_grid_is_left_out_of_the_hourly_grid_monitor():
    fb = _load("fetch_sources_b")
    out = ("EBA.ERCO-ALL.D.H", "EBA.ERCO-COAS.D.H", "EBA.ERCO-ALL.NG.WND.H", "EBA.TEX-ALL.D.H",
           "EBA.ERCO-SWPP.ID.H", "EBA.SWPP-ERCO.ID.H", "EBA.CENT-TEX.ID.H", "EBA.TEX-CENT.ID.H")
    kept = ("EBA.PJM-ALL.D.H", "EBA.ISNE-4001.D.H", "EBA.US48-ALL.D.H", "EBA.CAL-ALL.NG.SUN.H", "EBA.SWPP-MISO.ID.H")
    assert all(fb.eia930_excluded(s) for s in out) and not any(fb.eia930_excluded(s) for s in kept)


def test_the_hourly_grid_monitor_lies_on_hours_whatever_the_clock_unit_of_pandas():
    """pandas 2 keeps parsed stamps in nanoseconds, pandas 3 in microseconds: read as
    nanoseconds there, 69,000 hours fell on 70 slots."""
    fb = _load("fetch_sources_b")
    x = fb.eia930_series([["20240102T03", "7"], ["20240101T00Z", 5], ["20240101T02", "x"]])
    assert len(x) == 28 and x[0] == 5 and x[27] == 7 and np.isnan(x[1:27]).all()
