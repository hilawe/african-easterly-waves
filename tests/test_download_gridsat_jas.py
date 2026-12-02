"""The multi-year GridSat download script passes its years, months and hours to the downloader.

The script fetched all eight three-hourly images of a day. The stored tracks hold positions at
0000, 0600, 1200 and 1800 UTC only, so a download for them needs four, which halves the
transfer. The downloader itself already takes the hours. No image is fetched here.
"""

import os
import runpy
import sys

import aew.data.gridsat as G

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(HERE, "..", "scripts", "download_gridsat_jas.py")


def _run(monkeypatch, argv):
    calls = []

    def fake(year, month, **kw):
        calls.append((year, month, kw))
        return ["one file"]

    monkeypatch.setattr(G, "download_month", fake)
    monkeypatch.setattr(sys, "argv", ["download_gridsat_jas.py"] + argv)
    runpy.run_path(SCRIPT, run_name="__main__")
    return calls


def test_the_hours_option_reaches_the_downloader(monkeypatch, capsys):
    calls = _run(monkeypatch, ["--years", "1980-1981", "--months", "6,10", "--hours", "0,6,12,18",
                               "--out-dir", "somewhere"])
    assert [(y, m) for y, m, _ in calls] == [(1980, 6), (1980, 10), (1981, 6), (1981, 10)]
    assert all(kw == {"out_dir": "somewhere", "hours": (0, 6, 12, 18)} for _, _, kw in calls)
    assert "DONE 4" in capsys.readouterr().out


def test_without_the_option_every_three_hourly_image_is_asked_for(monkeypatch):
    calls = _run(monkeypatch, ["--years", "2000", "--months", "7"])
    assert calls == [(2000, 7, {"out_dir": "data/gridsat_jas", "hours": (0, 3, 6, 9, 12, 15, 18, 21)})]
    assert calls[0][2]["hours"] == G.HOURS


def test_an_hour_the_archive_does_not_hold_is_refused(monkeypatch, capsys):
    """Each refusal is the command's own, naming --hours, and nothing is fetched. A list that is
    not whole hours ("0," and "x") raised a bare ValueError until 2026-12-02."""
    for bad in ("0,5", "24", "6,6", "0,", "x"):
        calls = []
        monkeypatch.setattr(G, "download_month", lambda *a, **k: calls.append(a) or [])
        monkeypatch.setattr(sys, "argv", ["download_gridsat_jas.py", "--years", "2000", "--hours", bad])
        try:
            runpy.run_path(SCRIPT, run_name="__main__")
        except SystemExit as e:
            assert e.code == 2, bad
        else:
            raise AssertionError(f"--hours {bad} was accepted")
        assert "--hours takes" in capsys.readouterr().err, bad
        assert calls == [], bad
