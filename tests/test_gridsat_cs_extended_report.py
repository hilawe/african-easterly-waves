"""The tables of the extended cloud-system catalog and the two comparisons beside it."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import gridsat_cs_extended_report as R  # noqa: E402

EDGES = np.arange(-40.0, 60.0 + 1e-9, 0.5)
CENTERS = 0.5 * (EDGES[:-1] + EDGES[1:])


def slot(year, month, day, hour):
    import datetime as dt
    return int((dt.datetime(year, month, day, hour) - R.EPOCH).total_seconds() // 10800)


def folder(path, images, systems):
    """images: (slot, present, observed, share, columns or None). systems: (slot, class)."""
    os.makedirs(path, exist_ok=True)
    cols = np.array([np.full(200, np.nan) if not p else (np.full(200, s) if c is None else c) for _t, p, _o, s, c in images], np.float32)
    np.savez(os.path.join(path, "coverage_all.npz"), slot=np.array([i[0] for i in images], np.int64),
             present=np.array([i[1] for i in images], bool), observed=np.array([i[2] for i in images], bool),
             share_image=np.array([i[3] if i[1] else np.nan for i in images]), share_sector=np.array([i[3] if i[1] else np.nan for i in images]),
             columns=cols, coverage_edges=EDGES, coverage_lat=np.array([2.5, 17.5]))
    n = len(systems)
    np.savez(os.path.join(path, "catalog_all.npz"), time_days=np.array([s[0] / 8.0 for s in systems]), lat=np.zeros(n), lon=np.zeros(n),
             radius_km=np.full(n, 120.0), min_tb=np.full(n, 210.0), cls=np.array([s[1] for s in systems], "U5"))
    return path


def test_the_sets_are_joined_in_time_order_and_a_shared_image_is_refused(tmp_path):
    a = folder(str(tmp_path / "a"), [(slot(1990, 6, 1, 0), True, True, 1.0, None), (slot(1990, 10, 1, 0), True, True, 1.0, None)], [])
    b = folder(str(tmp_path / "b"), [(slot(1990, 7, 1, 0), True, True, 1.0, None)], [])
    cov, _cat, _edges = R.joined([a, b])
    assert cov["slot"].tolist() == sorted(cov["slot"].tolist()) and cov["slot"].size == 3
    with pytest.raises(SystemExit, match="same scheduled image twice"):
        R.joined([a, a])


def test_a_year_row_counts_the_three_states_and_gives_band_shares_over_the_present_images(tmp_path):
    east_blind = np.where(CENTERS > 0.0, 0.0, 1.0)
    s = [slot(1990, 6, 1, h) for h in (0, 6, 12, 18)]
    a = folder(str(tmp_path / "a"), [(s[0], True, True, 1.0, None), (s[1], True, False, 0.5, east_blind), (s[2], False, False, 0.0, None),
                                     (s[3], True, True, 0.9, None)], [(s[0], "large"), (s[0], "small"), (s[3], "large"), (s[3], "large")])
    b = folder(str(tmp_path / "b"), [(slot(1991, 6, 1, 0), True, True, 1.0, None)], [(slot(1991, 6, 1, 0), "small")])
    rows = R.by_year(*R.joined([a, b]))
    assert [r["year"] for r in rows] == [1990, 1991]
    r = rows[0]
    assert (r["scheduled"], r["present"], r["observed"], r["observed_share"]) == (4, 3, 2, 0.5)
    assert r["mean_share_sector"] == 0.8 and (r["small"], r["large"], r["large_per_observed"]) == (1, 3, 1.5)
    assert r["band_20W_0"] == pytest.approx((1.0 + 1.0 + 0.9) / 3, abs=1e-4) and r["band_0_20E"] == pytest.approx((1.0 + 0.0 + 0.9) / 3, abs=1e-4)
    # the missing file and the image blind in the east are not seen in the eastern bands
    assert r["band_seen_20W_0"] == 0.75 and r["band_seen_0_20E"] == 0.5 and r["band_seen_20E_40E"] == 0.5
    assert rows[1]["large_per_observed"] == 0.0 and rows[1]["small"] == 1


def test_shares_by_hour_and_month_start_at_the_named_year(tmp_path):
    a = folder(str(tmp_path / "a"), [(slot(1981, 6, 1, 0), True, False, 0.1, None), (slot(1982, 6, 1, 0), True, True, 1.0, None),
                                     (slot(1982, 7, 1, 0), True, False, 0.2, None), (slot(1982, 7, 1, 6), True, True, 1.0, None)], [])
    got = R.shares_from(R.joined([a])[0], 1982)
    assert got == {"first_year": 1982, "by_hour": {0: [2, 0.5], 6: [1, 1.0]}, "by_month": {6: [1, 1.0], 7: [2, 0.5]}}


def test_differences_are_none_only_for_arrays_equal_in_every_entry():
    x = np.array([1.0, np.nan, 3.0])
    assert R.differences(x, x.copy()) is None
    assert R.differences(x, np.array([1.0, np.nan, 3.5])) == {"differ": 1, "largest": 0.5}
    # a missing value against a number differs, and has no size, so the largest difference is over the rest
    assert R.differences(x, np.array([1.0, 2.0, 3.0])) == {"differ": 1, "largest": None}
    assert R.differences(x, np.array([1.5, 2.0, 3.0])) == {"differ": 2, "largest": 0.5}
    assert R.differences(np.array(["small", "large"]), np.array(["small", "small"])) == {"differ": 1}
    assert R.differences(np.array(["small"]), np.array(["small"])) is None
    assert R.differences(np.zeros(3), np.zeros(4)) == {"shape": [[3], [4]]}
    assert R.differences(np.array(3), np.array(3)) is None and R.differences(np.array(3), np.array(4)) == {"differ": 1, "largest": 1.0}


def test_two_machines_report_only_the_arrays_that_differ_and_unlike_files_are_refused(tmp_path):
    one, two = str(tmp_path / "one"), str(tmp_path / "two")
    os.makedirs(one), os.makedirs(two)
    np.savez(os.path.join(one, "catalog_1990_07.npz"), lat=np.array([1.0, 2.0]), cls=np.array(["large", "small"]))
    np.savez(os.path.join(two, "catalog_1990_07.npz"), lat=np.array([1.0, 2.0 + 1e-12]), cls=np.array(["large", "small"]))
    np.savez(os.path.join(one, "coverage_1990_07.npz"), slot=np.array([1, 2]))
    np.savez(os.path.join(two, "coverage_1990_07.npz"), slot=np.array([1, 2]))
    got = R.machines(one, two, 1990)
    assert sorted(got) == ["catalog_1990_07.npz", "coverage_1990_07.npz"] and got["coverage_1990_07.npz"] == {}
    assert list(got["catalog_1990_07.npz"]) == ["lat"] and got["catalog_1990_07.npz"]["lat"]["differ"] == 1
    assert got["catalog_1990_07.npz"]["lat"]["largest"] == pytest.approx(1e-12, rel=1e-3, abs=0)
    with pytest.raises(SystemExit, match="no monthly file"):
        R.machines(one, two, 1991)
    np.savez(os.path.join(two, "coverage_1990_07.npz"), slot=np.array([1, 2]), extra=np.zeros(1))
    with pytest.raises(SystemExit, match="different arrays"):
        R.machines(one, two, 1990)
    os.unlink(os.path.join(two, "catalog_1990_07.npz"))
    np.savez(os.path.join(two, "coverage_1990_07.npz"), slot=np.array([1, 2]))
    with pytest.raises(SystemExit, match="do not hold the same monthly files"):
        R.machines(one, two, 1990)
    np.savez(os.path.join(two, "catalog_1990_07.npz"), lat=np.array([1.0, 2.0]), cls=np.array(["large", "small"]))
    a, b = np.load(os.path.join(one, "catalog_1990_07.npz")), np.load(os.path.join(two, "coverage_1990_07.npz"))
    assert R.compared(a, b, ("lat",)) == {"lat": "absent"}


def test_the_machine_comparison_refuses_the_held_out_season_before_opening_anything(tmp_path, monkeypatch):
    for folder in ("one", "two"):
        os.makedirs(str(tmp_path / folder))
        (tmp_path / folder / "catalog_2005_07.npz").write_bytes(b"never read")

    def opened(*a, **k):
        raise AssertionError("a file was opened")

    monkeypatch.setattr(R.np, "load", opened)
    with pytest.raises(SystemExit, match="held-out season"):
        R.machines(str(tmp_path / "one"), str(tmp_path / "two"), 2005)


def test_folders_with_unlike_coverage_coordinates_are_not_joined(tmp_path):
    a = folder(str(tmp_path / "a"), [(slot(1990, 6, 1, 0), True, True, 1.0, None)], [])
    b = folder(str(tmp_path / "b"), [(slot(1990, 7, 1, 0), True, True, 1.0, None)], [])
    d = dict(np.load(os.path.join(b, "coverage_all.npz")))
    np.savez(os.path.join(b, "coverage_all.npz"), **dict(d, coverage_lat=np.array([0.0, 20.0])))
    with pytest.raises(SystemExit, match="different columns or latitudes"):
        R.joined([a, b])
