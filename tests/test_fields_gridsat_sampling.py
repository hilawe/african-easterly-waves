"""Cold-cloud sampling along stored tracks, on small made-up images with known answers.

The images are written here on a half-degree grid with the retained imagery's packing
(sixteen-bit counts, scale 0.01, offset 200 K, fill -31999), warm everywhere unless a case
plants cold or missing pixels, so every count can be written down beforehand.
"""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import fields_gridsat_sampling as B  # noqa: E402
import gridsat_case_sequence as G  # noqa: E402

LAT = np.arange(-24.75, 35.0, 0.5)
LON = np.arange(-44.75, 75.0, 0.5)
WARM, COLD, FILL = 8000, 2000, -31999          # 280 K, 220 K, missing


def write_image(directory, year, month=8, day=1, hour=0, cold=(), missing=(), counts=None):
    """An image, warm but for the listed (south, north, west, east) rectangles."""
    import netCDF4 as nc
    raw = np.full((LAT.size, LON.size), WARM, np.int16)
    for value, boxes in ((COLD, cold), (FILL, missing)):
        for s, n, w, e in boxes:
            raw[np.ix_((LAT >= s) & (LAT <= n), (LON >= w) & (LON <= e))] = value
    if counts is not None:
        raw[: counts.shape[0], : counts.shape[1]] = counts
    path = os.path.join(str(directory), f"gridsat_{year:04d}{month:02d}{day:02d}{hour:02d}.nc")
    with nc.Dataset(path, "w") as d:
        d.createDimension("time", 1), d.createDimension("lat", LAT.size), d.createDimension("lon", LON.size)
        t = d.createVariable("time", "f8", ("time",))
        t.units = "hours since 1970-01-01 00:00:00"
        t[:] = [0.0]
        d.createVariable("lat", "f4", ("lat",))[:] = LAT
        d.createVariable("lon", "f4", ("lon",))[:] = LON
        v = d.createVariable("irwin_cdr", "i2", ("time", "lat", "lon"), fill_value=FILL)
        v.scale_factor, v.add_offset, v.units = 0.01, 200.0, "kelvin"
        v.set_auto_maskandscale(False)
        v[0] = raw
    return path


def obs_at(year, lat=10.0, lon=0.0, track_id=7, record="version_2"):
    return {"record": record, "year": year, "track_id": track_id, "obs": 0, "time_days": 0.0, "month": 8, "day": 1, "hour": 0,
            "lat": lat, "lon": lon, "band": B.position_band(lon)}


def sampled(tmp_path, obs, years):
    cells, valid, cold = B.sample_all(obs, str(tmp_path), years)
    return B.anomalies(obs, cells, valid, cold, years)


def test_the_counts_agree_with_the_existing_reader_at_the_threshold_and_at_missing_pixels(tmp_path):
    rng = np.random.default_rng(3)
    counts = rng.choice(np.array([3998, 3999, 4000, 4001, 2000, 9000, FILL], np.int16), size=(LAT.size, LON.size))
    path = write_image(tmp_path, 1990, counts=counts)
    tables = B.image_tables(path)
    for lat, lon in [(10.0, 0.0), (-19.0, -39.0), (29.0, 69.0), (3.3, 17.7), (12.0, 70.0)]:
        cells, valid, cold = B.box_counts(tables, lat, lon)
        old = G.readings(G.read_box(path, lat, lon)[0])
        assert (cells, cold) == (old["cells"], old["cold_cells"]), (lat, lon)
        assert round(1.0 - valid / cells, 3) == old["missing_fraction"] and round(cold / valid, 3) == old["cold_fraction"], (lat, lon)
    assert B.box_counts(tables, 10.0, 0.0)[0] == 20 * 20, "a square of 5 degrees half-width on this half-degree grid"


def test_an_anomaly_is_the_sample_less_the_mean_of_the_other_years(tmp_path):
    years = list(range(1984, 1996))
    for y in years:
        write_image(tmp_path, y, cold=[(5.0, 15.0, -5.0, 5.0)] if y == 1990 else [(5.0, 15.0, -5.0, 0.0)] if y == 1991 else [])
    rows = sampled(tmp_path, [obs_at(1990), obs_at(1992, track_id=8)], years)
    cold_half = 0.5                                       # 1991 is cold over the western ten of the square's twenty columns
    assert rows[0]["cold_fraction"] == 1.0 and rows[0]["n_controls"] == 11
    assert rows[0]["control_mean"] == pytest.approx(cold_half / 11) and rows[0]["anomaly"] == pytest.approx(1.0 - cold_half / 11)
    assert rows[1]["cold_fraction"] == 0.0 and rows[1]["anomaly"] == pytest.approx(-(1.0 + cold_half) / 11)
    # the null puts one control year in the sample's place, so it is one of the control shares less the mean of the rest
    shares = [0.0] * 10 + [cold_half]                      # the eleven controls of the 1990 sample, 1991 among them
    possible = {round(s - (sum(shares) - s) / 10, 6) for s in shares}
    assert round(rows[0]["null_anomaly"], 6) in possible


def test_a_square_with_too_much_missing_is_counted_and_not_used(tmp_path):
    years = list(range(1984, 1996))
    for y in years:
        write_image(tmp_path, y, missing=[(5.0, 15.0, -5.0, -2.0)] if y == 1990 else [(5.0, 15.0, -5.0, -4.0)] if y == 1991 else [])
    rows = sampled(tmp_path, [obs_at(1990), obs_at(1992, track_id=8)], years)
    assert rows[0]["missing_fraction"] == 0.3 and rows[0]["anomaly"] is None and rows[0]["cold_fraction"] is None
    assert rows[0]["null_anomaly"] is not None, "its controls are still good, so the null is still taken"
    assert rows[1]["n_controls"] == 10, "1990 is not a control for another year's sample, and 1991 with a tenth missing is"
    assert rows[1]["anomaly"] == 0.0
    s = B.summarize(rows, {"version_2": 0})["version_2"]["by_position_band"]["0 to 20 E"]
    assert (s["observations"], s["too_much_missing"], s["used"]) == (2, 1, 1)


def test_an_image_that_is_absent_is_not_read_as_a_warm_one(tmp_path):
    years = list(range(1984, 1996))
    for y in years:
        if y not in (1990, 1991):
            write_image(tmp_path, y)
    rows = sampled(tmp_path, [obs_at(1990), obs_at(1992, track_id=8)], years)
    assert rows[0]["image_present"] is False and rows[0]["anomaly"] is None and rows[0]["missing_fraction"] is None
    assert rows[1]["n_controls"] == 9 and rows[1]["anomaly"] is None, "nine controls are one short of the ten required"
    s = B.summarize(rows, {})["version_2"]["by_position_band"]["0 to 20 E"]
    assert (s["no_image"], s["too_few_controls"], s["used"]) == (1, 1, 0)


def test_observations_are_cohort_positions_at_summer_times_inside_the_imagery():
    extent = {"south": float(LAT[0]), "north": float(LAT[-1]), "west": float(LON[0]), "east": float(LON[-1])}

    def track(tid, month, lons, lat=10.0):
        t0 = B.F.day(1990, month, 15)
        return {"id": tid, "time": t0 + 0.25 * np.arange(len(lons)), "lat": np.full(len(lons), lat), "lon": np.asarray(lons, float)}
    tracks = [track(0, 8, [10.0, 8.0, -41.0]), track(1, 8, [10.0]), track(2, 6, [10.0, 8.0]), track(3, 8, [10.0], lat=32.0)]
    keep, outside = B.observations("version_2", 1990, tracks, {0, 2, 3}, extent)
    assert [(o["track_id"], o["lon"], o["band"]) for o in keep] == [(0, 10.0, "0 to 20 E"), (0, 8.0, "0 to 20 E")]
    assert outside == 2, "one square past the western edge and one past the northern edge"


def test_the_held_out_year_is_never_among_the_years():
    years = B.years_of(1984, 2007)
    assert 2005 not in years and len(years) == 23
    with pytest.raises(SystemExit, match="held-out season"):
        B.F.refuse_held_out([2004, 2005])


def test_the_interval_resamples_whole_units_and_is_repeatable():
    values, units = [1.0, 1.0, 1.0, 1.0, 0.0, 0.0], ["a", "a", "a", "a", "b", "c"]
    one, two = B.interval(values, units), B.interval(values, units)
    assert one == two and one["mean"] == round(4 / 6, 4) and one["units"] == 3 and one["n"] == 6
    assert one["low"] == 0.0 and one["high"] == 1.0, "three units, and a draw of only the cold one or only the warm ones happens"
    assert B.interval([], [])["mean"] is None


def test_the_interval_resamples_years_and_not_observations():
    values, years = [0.0, 0.0, 1.0, 1.0, 2.0, 5.0], [1, 1, 2, 2, 3, 3]
    once, twice = B.interval(values, years), B.interval(values * 2, years * 2)
    assert (once["low"], once["high"], once["mean"]) == (twice["low"], twice["high"], twice["mean"]), \
        "every year held twice over is the same three years, so the interval does not narrow"
    apart = B.interval(values, [1, 2, 3, 4, 5, 6])
    assert (apart["low"], apart["high"]) != (once["low"], once["high"]) and apart["units"] == 6 and once["units"] == 3


def test_the_flag_is_the_earliest_event_of_a_nearest_candidate():
    near = {"track_id": 4}
    ev = lambda day: {"time": f"1990-08-{day:02d}T00:00:00Z", "in_window": True}  # noqa: E731
    doc = {"storms": {"A": {"season": 1990, "events": {B.FLAG_KEY: ev(12)}, "records": {"version_2": {B.FLAG_KEY: {B.FLAG_SETTING: {"nearest": near}}}}},
                      "B": {"season": 1990, "events": {B.FLAG_KEY: ev(9)}, "records": {"version_2": {B.FLAG_KEY: {B.FLAG_SETTING: {"nearest": near}}}}},
                      "C": {"season": 1990, "events": {B.FLAG_KEY: None}, "records": {"version_2": {}}}}}
    assert B.flags_from(doc) == {("version_2", 1990, 4): B.F.day(1990, 8, 9)}
