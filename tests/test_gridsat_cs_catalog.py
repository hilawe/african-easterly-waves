"""The GridSat cloud-system catalog, on made-up images with known systems."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import gridsat_cs_catalog as C  # noqa: E402

LAT = np.arange(0.035, 25.0, 0.07)
LON = np.arange(-29.965, 50.0, 0.07)


def image(discs):
    """A warm image with discs of (lat, lon, radius_km, kelvin) painted on it in order."""
    tb = np.full((LAT.size, LON.size), 280.0)
    yy, xx = np.meshgrid(LAT, LON, indexing="ij")
    for lat0, lon0, r, k in discs:
        d = np.hypot((yy - lat0) * 111.32, (xx - lon0) * 111.32 * np.cos(np.radians(lat0)))
        tb[d <= r] = k
    return tb


def test_block_means_equal_the_existing_coarsening():
    import xarray as xr
    rng = np.random.default_rng(1)
    tb = rng.normal(250.0, 20.0, size=(41, 58))
    tb[rng.random(tb.shape) < 0.2] = np.nan
    tb[0:4, 0:4] = np.nan                                  # one block with no valid pixel
    da = xr.DataArray(tb[None], dims=("time", "lat", "lon"), coords={"lat": np.arange(41.0), "lon": np.arange(58.0)})
    old = C.T.regrid_tb(da, factor=4)
    mine = C.block_mean(tb)
    assert mine.shape == old.shape[1:] and np.allclose(mine, old.values[0], equal_nan=True) and np.isnan(mine[0, 0])
    assert np.allclose(C.block_coords(np.arange(41.0)), old["lat"].values) and np.allclose(C.block_coords(np.arange(58.0)), old["lon"].values)


def test_systems_are_classed_by_radius_and_the_large_class_needs_a_cold_core():
    tb = image([(12.0, -15.0, 75.0, 240.0),               # small, no core needed
                (12.0, 5.0, 200.0, 235.0), (12.0, 5.0, 40.0, 215.0),   # large with a core
                (12.0, 30.0, 200.0, 240.0),               # as large, and no core, so not kept
                (5.0, 40.0, 38.0, 215.0)])                # detected, and too small for either class
    found, observed = C.systems_of(tb, LAT, LON)
    assert observed
    _labels, props = C.T.detect_frame(C.block_mean(tb), C.block_coords(LAT), C.block_coords(LON), shield=C.SHIELD_K, core=C.CORE_K)
    tiny = [p for p in props.values() if abs(p["lat"] - 5.0) < 1.0 and abs(p["lon"] - 40.0) < 1.0]
    assert len(tiny) == 1 and 20.0 < tiny[0]["radius_km"] < 50.0, "the little disc is detected, so its absence below is the size rule"
    got = sorted((cls, round(lat), round(lon)) for lat, lon, _r, _k, cls in found)
    assert got == [("large", 12, 5), ("small", 12, -15)], found
    radius = {cls: r for _la, _lo, r, _k, cls in found}
    assert 60.0 < radius["small"] < 90.0 and 180.0 < radius["large"] < 220.0


def test_an_image_mostly_missing_over_the_sector_is_not_observed_and_gives_no_systems():
    tb = image([(12.0, 5.0, 200.0, 215.0)])
    tb[:, : int(LON.size * 0.3)] = np.nan
    assert C.systems_of(tb, LAT, LON) == ([], False)


def test_an_image_is_observed_at_exactly_four_fifths_valid_and_not_one_pixel_below():
    n = LAT.size * LON.size
    most = n - int(np.ceil(0.8 * n))                       # the most pixels that can be missing with four fifths still valid
    assert (n - most) / n >= 0.8 > (n - most - 1) / n
    tb = np.full((LAT.size, LON.size), 280.0)
    tb.flat[:most] = np.nan
    assert C.systems_of(tb, LAT, LON) == ([], True)
    tb.flat[most] = np.nan
    assert C.systems_of(tb, LAT, LON) == ([], False)


def test_the_size_classes_at_their_edges(monkeypatch):
    """The detector is replaced by a list of systems with stated radii, so each edge is met exactly."""
    cases = [(49.999, False, None), (50.0, False, "small"), (100.0, False, "small"), (100.0, True, "small"),
             (100.001, True, "large"), (100.001, False, None), (300.0, True, "large")]
    props = {i: {"lat": 10.0, "lon": float(i), "radius_km": r, "min_tb": 215.0 if core else 240.0, "has_core": core}
             for i, (r, core, _cls) in enumerate(cases)}
    monkeypatch.setattr(C.T, "detect_frame", lambda *a, **k: (None, props))
    found, observed = C.systems_of(np.full((LAT.size, LON.size), 280.0), LAT, LON)
    assert observed
    assert {round(lon): cls for _lat, lon, _r, _k, cls in found} == {i: cls for i, (_r, _core, cls) in enumerate(cases) if cls}


def test_the_reader_does_not_let_a_valid_range_in_kelvin_mask_the_stored_counts(tmp_path):
    """The retained files give their valid range in kelvin while the stored values are packed
    counts. Read with the library's own masking, almost every pixel came back missing, which
    was seen on 2026-11-12 as an image that was not observed."""
    import netCDF4 as nc
    path = str(tmp_path / "gridsat_1990080100.nc")
    raw = np.full((4, 5), 8000, np.int16)
    raw[0, 0], raw[1, 1] = -31999, 2000
    with nc.Dataset(path, "w") as d:
        d.createDimension("time", 1), d.createDimension("lat", 4), d.createDimension("lon", 5)
        d.createVariable("lat", "f4", ("lat",))[:] = np.arange(4.0)
        d.createVariable("lon", "f4", ("lon",))[:] = np.arange(5.0)
        v = d.createVariable("irwin_cdr", "i2", ("time", "lat", "lon"), fill_value=-31999)
        v.scale_factor, v.add_offset, v.valid_range = np.float32(0.01), np.float32(200.0), np.array([140.0, 375.0], np.float32)
        v.set_auto_maskandscale(False)
        v[0] = raw
    tb, lat, lon = C.read_image(path)
    assert np.isnan(tb[0, 0]) and np.isfinite(tb).sum() == 19
    assert tb[1, 1] == pytest.approx(220.0) and tb[2, 2] == pytest.approx(280.0) and lat.tolist() == [0.0, 1.0, 2.0, 3.0]


def test_local_coverage_is_the_valid_share_of_each_half_degree_column_in_the_widened_band():
    assert C.COVER_LAT == (2.5, 17.5) and C.COVER_EDGES[0] == -40.0 and C.COVER_EDGES[-1] == 60.0 and C.COVER_EDGES.size == 201
    tb = np.full((LAT.size, LON.size), 280.0)
    tb[LAT > 20.0] = np.nan                                   # outside the widened band, so it does not count
    tb[np.ix_((LAT >= 2.5) & (LAT <= 17.5), (LON >= 30.0) & (LON < 37.5))] = np.nan
    tb[np.ix_((LAT >= 2.5) & (LAT < 10.0), (LON >= 10.0) & (LON < 10.5))] = np.nan
    cover = C.coverage_columns(tb, LAT, LON)
    centers = 0.5 * (C.COVER_EDGES[:-1] + C.COVER_EDGES[1:])
    assert cover.shape == (200,)
    assert np.isnan(cover[centers < -30.0]).all() and np.isnan(cover[centers > 50.0]).all(), "columns the image does not reach"
    assert (cover[(centers > 30.0) & (centers < 37.5)] == 0.0).all() and (cover[(centers > 37.5) & (centers < 50.0)] == 1.0).all()
    rows = (LAT >= 2.5) & (LAT <= 17.5)
    assert cover[(centers > 10.0) & (centers < 10.5)][0] == pytest.approx(1.0 - ((LAT >= 2.5) & (LAT < 10.0)).sum() / rows.sum())
    assert (cover[(centers > -30.0) & (centers < 10.0)] == 1.0).all()


def _write(path, tb, lat, lon):
    import netCDF4 as nc
    raw = np.where(np.isfinite(tb), np.round((tb - 200.0) / 0.01), -31999).astype(np.int16)
    with nc.Dataset(path, "w") as d:
        d.createDimension("time", 1), d.createDimension("lat", lat.size), d.createDimension("lon", lon.size)
        d.createVariable("lat", "f4", ("lat",))[:] = lat
        d.createVariable("lon", "f4", ("lon",))[:] = lon
        v = d.createVariable("irwin_cdr", "i2", ("time", "lat", "lon"), fill_value=-31999)
        v.scale_factor, v.add_offset = np.float32(0.01), np.float32(200.0)
        v.set_auto_maskandscale(False)
        v[0] = raw


def test_the_build_keeps_coverage_for_each_observed_image_and_counts_missing_and_rejected_apart(tmp_path):
    lat, lon = np.arange(0.25, 25.0, 0.5), np.arange(-29.75, 50.0, 0.5)
    seen = np.full((lat.size, lon.size), 280.0)
    seen[np.ix_((lat >= 2.5) & (lat <= 17.5), (lon >= 30.0) & (lon < 32.0))] = np.nan
    blind = seen.copy()
    blind[:, : int(lon.size * 0.3)] = np.nan
    _write(str(tmp_path / "gridsat_1990080100.nc"), seen, lat, lon)
    _write(str(tmp_path / "gridsat_1990080106.nc"), blind, lat, lon)
    out = str(tmp_path / "catalog.npz")
    got = C.build(str(tmp_path), [1990], out)
    assert got == {"systems": 0, "observed_images": 1, "missing_files": 92 * 4 - 2, "unobserved_images": 1}
    d = np.load(out)
    assert d["observed_slots"].tolist() == [C.K.slot_at(1990, 8, 1, 0)] and d["coverage"].shape == (1, 200)
    assert int(d["missing_files"]) == 366 and int(d["unobserved_images"]) == 1 and d["coverage_lat"].tolist() == [2.5, 17.5]
    centers = 0.5 * (d["coverage_edges"][:-1] + d["coverage_edges"][1:])
    assert (d["coverage"][0][(centers > 30.0) & (centers < 32.0)] == 0.0).all() and d["coverage"][0][(centers > 32.0) & (centers < 50.0)].min() == 1.0


def test_the_held_out_year_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="held-out season"):
        C.build(str(tmp_path), [2004, 2005], str(tmp_path / "c.npz"))
