"""Coverage rows for every scheduled image and the monthly catalogs around gridsat_cs_catalog."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
sys.path.insert(0, HERE)
import gridsat_cs_extended as E  # noqa: E402
from test_gridsat_cs_catalog import _write as _write_pixels  # noqa: E402


def _write(path, tb, lat, lon, when=None):
    """An image file that states its own time, taken from its name unless another is given."""
    import datetime as dt
    import netCDF4 as nc
    _write_pixels(path, tb, lat, lon)
    name = os.path.basename(path)
    if when is None and not name.startswith("gridsat_"):
        return
    when = when or dt.datetime.strptime(name, "gridsat_%Y%m%d%H.nc")
    with nc.Dataset(path, "a") as d:
        v = d.createVariable("time", "i4", ("time",))
        v.units = "hours since 1970-01-01"
        v[0] = int((when - dt.datetime(1970, 1, 1)).total_seconds() // 3600)

LAT, LON = np.arange(0.25, 25.0, 0.5), np.arange(-29.75, 50.0, 0.5)


def _disc(lat0, lon0, radius_km, kelvin, tb):
    yy, xx = np.meshgrid(LAT, LON, indexing="ij")
    d = np.hypot((yy - lat0) * 111.32, (xx - lon0) * 111.32 * np.cos(np.radians(lat0)))
    tb[d <= radius_km] = kelvin
    return tb


def test_the_two_image_sets_share_no_month_and_the_held_out_season_is_in_neither():
    server, laptop = E.tasks_of("server"), E.tasks_of("laptop")
    assert not set(server) & set(laptop)
    assert all(y != 2005 for y, _m in server + laptop)
    assert [m for y, m in server if y == 1983] == [6, 7, 8, 9, 10] and [m for y, m in server if y == 1984] == [6, 10]
    assert [m for y, m in server if y == 2007] == [6, 10] and [m for y, m in server if y == 2008] == [6, 7, 8, 9, 10]
    assert len(laptop) == 23 * 3 and len(server) == 22 * 5 + 23 * 2
    assert E.tasks_of("server", [1979, 2026]) == [] and E.months_of("laptop", 1983) == ()
    with pytest.raises(SystemExit, match="unknown image set"):
        E.months_of("elsewhere", 1990)


def test_the_scheduled_images_of_the_server_set_number_what_the_download_expected_less_2005():
    # 19,317 files were expected, three time steps of 1980 the archive lacks left out of that list
    n = sum(len(E.slots_of(y, m)) for y, m in E.tasks_of("server"))
    assert n + 244 - 3 == 19317


def test_a_coverage_row_tells_a_missing_file_a_rejected_image_and_an_observed_one_apart(tmp_path):
    full = np.full((LAT.size, LON.size), 280.0)
    blind = full.copy()
    blind[:, : int(LON.size * 0.3)] = np.nan
    _write(str(tmp_path / "a.nc"), full, LAT, LON)
    _write(str(tmp_path / "b.nc"), blind, LAT, LON)
    present, image, sector, observed, cols = E.coverage_row(str(tmp_path / "a.nc"))
    assert (present, image, sector, observed) == (True, 1.0, 1.0, True) and np.nanmin(cols) == 1.0
    present, image, sector, observed, cols = E.coverage_row(str(tmp_path / "b.nc"))
    assert present and not observed and image == pytest.approx(0.7) and sector == pytest.approx(0.7)
    assert np.nanmin(cols) == 0.0 and np.nanmax(cols) == 1.0
    # an image wider than the sector, missing only outside it, is whole in the sector
    wide = np.arange(-44.75, 75.0, 0.5)
    outside = np.full((LAT.size, wide.size), 280.0)
    outside[:, wide < -30.0] = np.nan
    _write(str(tmp_path / "c.nc"), outside, LAT, wide)
    present, image, sector, observed, cols = E.coverage_row(str(tmp_path / "c.nc"))
    assert present and observed and sector == 1.0 and image == pytest.approx(210.0 / 240.0)
    present, image, sector, observed, cols = E.coverage_row(str(tmp_path / "none.nc"))
    assert not present and not observed and np.isnan(image) and np.isnan(sector) and np.isnan(cols).all()


def test_a_month_gives_a_row_for_every_scheduled_image_and_its_catalog_agrees(tmp_path):
    full = np.full((LAT.size, LON.size), 280.0)
    blind = full.copy()
    blind[:, : int(LON.size * 0.3)] = np.nan
    cold = _disc(10.0, 10.0, 300.0, 210.0, full.copy())
    _write(str(tmp_path / "gridsat_1990060100.nc"), cold, LAT, LON)
    _write(str(tmp_path / "gridsat_1990060106.nc"), blind, LAT, LON)
    _write(str(tmp_path / "gridsat_1990100118.nc"), full, LAT, LON)
    out = str(tmp_path / "out")
    done = E.run(str(tmp_path), "server", out, 1, [1990])
    assert [(d["year"], d["month"]) for d in done] == [(1990, 6), (1990, 10)]
    assert (done[0]["observed_images"], done[0]["missing_files"], done[0]["unobserved_images"], done[0]["systems"]) == (1, 118, 1, 1)
    assert (done[1]["observed_images"], done[1]["missing_files"], done[1]["unobserved_images"], done[1]["systems"]) == (1, 123, 0, 0)
    june = np.load(os.path.join(out, "coverage_1990_06.npz"))
    assert june["slot"].size == 120 and june["present"].sum() == 2 and june["observed"].tolist()[:2] == [True, False]
    assert june["columns"].shape == (120, 200) and np.isnan(june["share_image"][2:]).all()
    table = E.merge(out)
    assert table == [{"year": 1990, "scheduled": 244, "present": 3, "observed": 2, "mean_share_image": 0.9,
                      "mean_share_sector": 0.9, "lowest_share_sector": 0.7, "small": 0, "large": 1}]
    both = np.load(os.path.join(out, "catalog_all.npz"))
    assert both["cls"].tolist() == ["large"] and both["observed_slots"].tolist() == [E.G.K.slot_at(1990, 6, 1, 0), E.G.K.slot_at(1990, 10, 1, 18)]
    assert int(both["missing_files"]) == 241 and int(both["unobserved_images"]) == 1 and both["coverage"].shape == (2, 200)
    cov = np.load(os.path.join(out, "coverage_all.npz"))
    assert cov["slot"].size == 244 and (np.diff(cov["slot"]) > 0).all()


def test_a_month_whose_rows_disagree_with_its_catalog_is_refused(tmp_path, monkeypatch):
    _write(str(tmp_path / "gridsat_1990060100.nc"), np.full((LAT.size, LON.size), 280.0), LAT, LON)
    monkeypatch.setattr(E.G, "MIN_VALID", 0.8)
    real = E.coverage_row
    monkeypatch.setattr(E, "coverage_row", lambda p, when=None: real(p)[:3] + (False,) + real(p)[4:])
    with pytest.raises(SystemExit, match="disagree with the catalog"):
        E.run_month((str(tmp_path), 1990, 6, str(tmp_path)))


def test_the_held_out_season_is_refused_and_an_unpaired_month_stops_the_merge(tmp_path):
    with pytest.raises(SystemExit, match="held-out season"):
        E.month_coverage(str(tmp_path), 2005, 6)
    with pytest.raises(SystemExit, match="no month to run"):
        E.run(str(tmp_path), "server", str(tmp_path / "o"), 1, [2005])
    np.savez(str(tmp_path / "catalog_1990_06.npz"), x=np.zeros(1))
    with pytest.raises(SystemExit, match="do not pair"):
        E.merge(str(tmp_path))


def test_an_image_that_states_another_time_than_its_name_stops_the_run(tmp_path):
    import datetime as dt
    full = np.full((LAT.size, LON.size), 280.0)
    good, late, bare = (str(tmp_path / n) for n in ("gridsat_1990060100.nc", "gridsat_1990060106.nc", "gridsat_1990060112.nc"))
    _write(good, full, LAT, LON)
    _write(late, full, LAT, LON, when=dt.datetime(1990, 6, 1, 0))
    _write_pixels(bare, full, LAT, LON)
    assert E.image_time(good) == dt.datetime(1990, 6, 1, 0)
    assert E.coverage_row(good, dt.datetime(1990, 6, 1, 0))[0] is True
    with pytest.raises(SystemExit, match="states the time 1990-06-01 00:00:00"):
        E.coverage_row(late, dt.datetime(1990, 6, 1, 6))
    with pytest.raises(SystemExit, match="does not state one image time"):
        E.coverage_row(bare, dt.datetime(1990, 6, 1, 12))
    with pytest.raises(SystemExit, match="states the time"):
        E.month_coverage(str(tmp_path), 1990, 6)


def _month(tmp_path):
    full = np.full((LAT.size, LON.size), 280.0)
    half = full.copy()
    half[(LAT >= 2.5) & (LAT <= 17.5), : LON.size // 2] = np.nan
    _write(str(tmp_path / "gridsat_1990060100.nc"), _disc(10.0, 10.0, 300.0, 210.0, full.copy()), LAT, LON)
    _write(str(tmp_path / "gridsat_1990060106.nc"), full, LAT, LON)
    out = str(tmp_path / "out")
    E.run(str(tmp_path), "server", out, 1, [1990, 1990])
    return out


def test_a_repeated_year_is_run_once_and_the_merge_refuses_files_that_disagree(tmp_path):
    assert E.tasks_of("server", [1990, 1990, 1991]) == [(1990, 6), (1990, 10), (1991, 6), (1991, 10)]
    out = _month(tmp_path)
    E.merge(out)
    cov = dict(np.load(os.path.join(out, "coverage_1990_06.npz")))
    cat = dict(np.load(os.path.join(out, "catalog_1990_06.npz")))

    def refused(match, cat_change=None, cov_change=None):
        np.savez(os.path.join(out, "catalog_1990_06.npz"), **dict(cat, **(cat_change or {})))
        np.savez(os.path.join(out, "coverage_1990_06.npz"), **dict(cov, **(cov_change or {})))
        with pytest.raises(SystemExit, match=match):
            E.merge(out)

    refused("not the scheduled images", cov_change={k: v[:-1] for k, v in cov.items()})
    seen = cov["observed"].copy()
    seen[2] = True
    refused("against the sector rule", cov_change={"observed": seen})
    refused("observed images are not those", cat_change={"observed_slots": cat["observed_slots"][::-1].copy()})
    moved = cat["coverage"].copy()
    moved[0, 0] = 0.5
    refused("local coverage differs", cat_change={"coverage": moved})
    refused("columns and latitudes", cat_change={"coverage_lat": np.array([0.0, 20.0])})
    refused("no observed image", cat_change={"time_days": cat["time_days"] + 1.0})
    np.savez(os.path.join(out, "catalog_1990_06.npz"), **cat)
    np.savez(os.path.join(out, "coverage_1990_06.npz"), **cov)
    E.merge(out)


def test_the_merge_refuses_a_file_named_for_the_held_out_season_before_opening_anything(tmp_path, monkeypatch):
    for kind in ("catalog", "coverage"):
        (tmp_path / f"{kind}_2005_06.npz").write_bytes(b"never read")

    def opened(*a, **k):
        raise AssertionError("a file was opened")

    monkeypatch.setattr(E.np, "load", opened)
    with pytest.raises(SystemExit, match="held-out season"):
        E.merge(str(tmp_path))


def test_merged_files_that_lost_a_month_or_gained_a_slot_are_refused(tmp_path):
    full = np.full((LAT.size, LON.size), 280.0)
    _write(str(tmp_path / "gridsat_1990070100.nc"), full, LAT, LON)
    out = str(tmp_path / "out")
    E.run(str(tmp_path), "laptop", out, 1, [1990])
    E.merge(out)
    cat, cov = E.arrays_of(os.path.join(out, "catalog_all.npz")), E.arrays_of(os.path.join(out, "coverage_all.npz"))
    one = np.array([E.G.K.slot_at(1990, m, d, h) for m in (7, 8, 9) for d, h in E.slots_of(1990, m)], np.int64)
    assert E.pair_problem(cat, cov, one) is None
    with pytest.raises(SystemExit, match="not the scheduled images"):
        E.check_merged(out, "laptop")
    august = (cov["slot"] < E.G.K.slot_at(1990, 8, 1, 0)) | (cov["slot"] >= E.G.K.slot_at(1990, 9, 1, 0))
    lost = {k: (v[august] if v.shape[:1] == cov["slot"].shape else v) for k, v in cov.items()}
    assert E.pair_problem(cat, lost, one) == "the coverage rows are not the scheduled images"
    assert E.scheduled_slots("laptop").size == 23 * 92 * 4 and E.scheduled_slots("server").size == 19317 - 244 + 3
