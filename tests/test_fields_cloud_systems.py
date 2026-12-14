"""Trough-relative counts of cloud systems, on made-up catalogs with known answers."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import fields_cloud_systems as K  # noqa: E402

YEARS = list(range(1984, 1996))


def at(year, hour=0):
    return K.F.day(year, 8, 1, hour)


def obs_at(year, lon=0.0, lat=10.0, track_id=7, record="version_2"):
    return {"record": record, "year": year, "track_id": track_id, "obs": 0, "time_days": at(year), "month": 8, "day": 1, "hour": 0,
            "lat": lat, "lon": lon, "band": K.position_band(lon)}


def catalog(points, unobserved=()):
    """`points` is a list of (year, lat, lon, class). Every year but the unobserved ones also
    gets one far-off small system, so that its slot counts as observed."""
    rows = [(y, 20.0, 45.0, "small") for y in YEARS if y not in unobserved] + list(points)
    return K.make_catalog([at(r[0]) for r in rows], [r[1] for r in rows], [r[2] for r in rows], np.array([r[3] for r in rows]))


def taken(cat, obs, cls="large"):
    counts, observed = K.profile_counts(obs, cat, YEARS, cls)
    return K.anomalies(obs, counts, observed, YEARS)


def test_systems_are_counted_by_longitude_relative_to_the_stored_position_inside_the_latitude_band():
    pts = [(1990, 10.0, -3.0, "large")] * 3 + [(1990, 10.0, 4.0, "large"), (1990, 20.0, -3.0, "large"), (1990, 10.0, -3.0, "small"),
                                               (1990, 10.0, -15.0, "large"), (1990, 10.0, 15.0, "large"), (1991, 10.0, -3.0, "large")]
    anom, null, control, n_controls = taken(catalog(pts), [obs_at(1990), obs_at(1990, lon=10.0, track_id=8)])
    assert n_controls.tolist() == [11, 11]
    expected = np.zeros(12)
    expected[0], expected[4], expected[7] = 1.0, 3.0 - 1.0 / 11, 1.0     # 15 W is in the first bin, 15 E is past the last
    assert anom[0] == pytest.approx(expected)
    assert control[0][4] == pytest.approx(1.0 / 11) and control[0].sum() == pytest.approx(1.0 / 11)
    # the same systems seen from a position ten degrees east lie ten degrees farther west
    shifted = np.zeros(12)
    shifted[0], shifted[3], shifted[8] = 3.0 - 1.0 / 11, 1.0, 1.0        # 3 W is 13 W of it, 4 E is 6 W of it, 15 E is 5 E of it
    assert anom[1] == pytest.approx(shifted)
    west, east = K.window_sum(anom, *K.WINDOWS["west"]), K.window_sum(anom, *K.WINDOWS["east"])
    assert west[0] == pytest.approx(3.0 - 1.0 / 11) and east[0] == pytest.approx(1.0)
    assert round(float(null[0][4]), 6) in {1.0, -0.1}, "one control in the sample's place, less the mean of the other ten"


def test_a_slot_that_was_not_observed_is_neither_a_control_nor_a_sample():
    cat = catalog([(1990, 10.0, -3.0, "large")], unobserved=(1992,))
    anom, _null, control, n_controls = taken(cat, [obs_at(1990), obs_at(1992, track_id=8), obs_at(1993, track_id=9)])
    assert n_controls.tolist() == [10, 11, 10], "1992 is no control, and the sample of 1992 still has its eleven"
    assert anom[0][4] == 1.0 and np.isnan(anom[1]).all(), "an unobserved sample has no anomaly"
    assert anom[2][4] == pytest.approx(-1.0 / 10)


def test_the_null_is_summarized_over_the_samples_the_anomaly_uses():
    cat = catalog([(1990, 10.0, -3.0, "large")], unobserved=(1992,))
    obs = [obs_at(1990), obs_at(1992, track_id=8), obs_at(1993, track_id=9)]
    anom, null, control, n_controls = taken(cat, obs)
    assert np.isfinite(null[1]).all() and np.isnan(anom[1]).all(), "the sample of the unobserved year has a null and no anomaly"
    s = K.summarize(obs, anom, null, control, n_controls)["version_2"]["0 to 20 E"]
    assert s["used"] == 2 and s["windows"]["west"]["n"] == 2
    assert s["null_windows"]["west"]["n"] == 2 and s["null_windows"]["west_less_east"]["n"] == 2, "the null leaves that sample out too"


def test_the_control_is_the_same_calendar_date_and_hour_and_no_other():
    """Systems 3 degrees west of the position on three different slots. A control taken on another day or
    hour would return a different count."""
    slots = {"1 Aug 00": (1, 0), "2 Aug 00": (2, 0), "1 Aug 06": (1, 6)}
    rows = [(K.F.day(y, 8, d, h), 20.0, 45.0, "small") for y in YEARS for d, h in slots.values()]
    rows += [(K.F.day(1991, 8, 1, 0), 10.0, -3.0, "large")] * 5
    rows += [(K.F.day(1991, 8, 2, 0), 10.0, -3.0, "large")] * 2
    rows += [(K.F.day(1992, 8, 1, 6), 10.0, -3.0, "large")] * 3
    cat = K.make_catalog([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], np.array([r[3] for r in rows]))

    def sample(day, hour, track_id):
        return dict(obs_at(1990, track_id=track_id), day=day, hour=hour, time_days=K.F.day(1990, 8, day, hour))
    _anom, _null, control, n_controls = taken(cat, [sample(2, 0, 1), sample(1, 6, 2), sample(1, 0, 3)])
    assert n_controls.tolist() == [11, 11, 11]
    assert control[:, 4] == pytest.approx([2.0 / 11, 3.0 / 11, 5.0 / 11])
    assert K.slot_at(1990, 8, 2, 0) - K.slot_at(1990, 8, 1, 0) == 8 and K.slot_at(1990, 8, 1, 6) - K.slot_at(1990, 8, 1, 0) == 2


def test_the_counts_in_the_fixed_box_by_year_use_six_hourly_slots_and_the_box_edges():
    inside = [(1990, 10.0, 30.0, "large")] * 2 + [(1990, 5.0, 20.0, "large")]            # the southern and western edges are inside
    outside = [(1990, 10.0, 40.0, "large"), (1990, 15.01, 30.0, "large"), (1990, 10.0, 30.0, "small")]
    rows = [(at(y), 20.0, 45.0, "small") for y in YEARS] + [(at(r[0]), r[1], r[2], r[3]) for r in inside + outside]
    rows += [(at(1990, hour=3), 10.0, 30.0, "large")] * 5 + [(at(1990, hour=3), 20.0, 45.0, "small")]   # a three-hourly slot is left out
    cat = K.make_catalog([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows], np.array([r[3] for r in rows]))
    got = K.box_counts_by_year(cat, YEARS, "large")
    assert got["box"] == [20.0, 40.0, 5.0, 15.0]
    assert got["by_year"]["1990"] == {"slots": 1, "mean_systems": 3.0} and got["by_year"]["1991"] == {"slots": 1, "mean_systems": 0.0}
    rising = [(at(y), 20.0, 45.0, "small") for y in YEARS] + [(at(y), 10.0, 30.0, "large") for y in YEARS for _ in range(y - YEARS[0])]
    cat = K.make_catalog([r[0] for r in rising], [r[1] for r in rising], [r[2] for r in rising], np.array([r[3] for r in rising]))
    assert K.box_counts_by_year(cat, YEARS, "large")["slope_per_year"] == 1.0
    empty = K.make_catalog([at(1990)], [20.0], [45.0], np.array(["small"]))
    assert K.box_counts_by_year(empty, [1990, 1991], "large")["by_year"]["1991"] == {"slots": 0, "mean_systems": None}
    with pytest.raises(SystemExit, match="held-out season"):
        K.box_counts_by_year(cat, [2005], "large")


def test_fewer_than_ten_controls_gives_no_anomaly_and_is_counted():
    cat = catalog([(1990, 10.0, -3.0, "large")], unobserved=(1992, 1993))
    obs = [obs_at(1990)]
    anom, null, control, n_controls = taken(cat, obs)
    assert n_controls.tolist() == [9] and np.isnan(anom).all() and np.isnan(null).all()
    s = K.summarize(obs, anom, null, control, n_controls)["version_2"]["0 to 20 E"]
    assert (s["observations"], s["used"], s["too_few_controls"]) == (1, 0, 1) and s["windows"]["west"]["mean"] is None


def test_the_summary_keeps_west_east_and_their_difference_apart():
    """Four systems west of the stored position and one east of it in one year, two west in
    the next. A count over both sides together would not tell the sides apart."""
    obs = [obs_at(1990), obs_at(1991, track_id=8)]
    cat = catalog([(1990, 10.0, -3.0, "large")] * 4 + [(1990, 10.0, 3.0, "large")] + [(1991, 10.0, -6.0, "large")] * 2)
    anom, null, control, n_controls = taken(cat, obs)
    s = K.summarize(obs, anom, null, control, n_controls)["version_2"]["0 to 20 E"]
    assert s["used"] == 2 and s["tracks_used"] == 2
    west = [4.0 - 2.0 / 11, 2.0 - 4.0 / 11]
    assert s["windows"]["west"]["mean"] == round(float(np.mean(west)), 4)
    east = [1.0, 0.0 - 1.0 / 11]
    assert s["windows"]["east"]["mean"] == round(float(np.mean(east)), 4)
    assert s["windows"]["west_less_east"]["mean"] == round(float(np.mean([west[0] - east[0], west[1] - east[1]])), 4)
    assert s["windows"]["west"]["mean_control"] == round((2.0 / 11 + 4.0 / 11) / 2, 4)
    assert s["profile"][4]["mean"] == round((4.0 - 0.0 + 0.0 - 4.0 / 11) / 2, 4) and s["profile"][3]["mean"] == round((2.0 - 2.0 / 11) / 2, 4)


def test_observations_are_cohort_positions_in_summer_inside_the_bands_and_latitudes():
    def track(tid, month, lons, lat=10.0):
        t0 = K.F.day(1990, month, 15)
        return {"id": tid, "time": t0 + 0.25 * np.arange(len(lons)), "lat": np.full(len(lons), lat), "lon": np.asarray(lons, float)}
    tracks = [track(0, 8, [10.0, -25.0, 39.9, 40.0]), track(1, 8, [10.0]), track(2, 6, [10.0]), track(3, 8, [10.0], lat=26.0)]
    keep = K.observations("version_2", 1990, tracks, {0, 2, 3})
    assert [(o["track_id"], o["lon"], o["band"]) for o in keep] == [(0, 10.0, "0 to 20 E"), (0, 39.9, "20 E to 40 E")]


def test_the_original_files_are_read_by_their_time_variable_and_refused_off_the_grid(tmp_path):
    import netCDF4 as nc
    shift = 36524.0                                        # days from 1800 to 1900

    def write(name, days, lat, lon):
        path = str(tmp_path / name)
        with nc.Dataset(path, "w") as d:
            d.createDimension("num_hits", len(days)), d.createDimension("time", len(days))
            d.createVariable("num_hits", "f8", ("num_hits",))[:] = np.arange(len(days)) + 5.0   # a stale coordinate, never the time
            d.createVariable("time", "f8", ("time",))[:] = np.asarray(days) + shift
            d.createVariable("lat", "f4", ("num_hits",))[:] = lat
            d.createVariable("lon", "f4", ("num_hits",))[:] = lon
        return path
    small = write("small.nc", [at(1990), at(1990), at(1983)], [10.0, 20.0, 10.0], [1.0, 45.0, 1.0])
    large = write("large.nc", [at(1990), at(1990, 3)], [10.0, 10.0], [-3.0, -3.0])
    cat = K.isccp_catalog(small, large, [1990])
    slot = K.slot_at(1990, 8, 1, 0)
    assert sorted(cat["classes"]["small"]) == [slot] and cat["classes"]["small"][slot][0].size == 2, "1983 is outside the years asked for"
    assert sorted(cat["classes"]["large"]) == [slot, slot + 1] and cat["observed"] == {slot, slot + 1}
    off = write("off.nc", [at(1990) + 0.01], [10.0], [1.0])
    with pytest.raises(SystemExit, match="off the 3-hour grid"):
        K.isccp_catalog(off, large, [1990])


def test_a_saved_catalog_comes_back_with_its_observed_slots(tmp_path):
    path = str(tmp_path / "c.npz")
    slot = K.slot_at(1990, 8, 1, 0)
    np.savez_compressed(path, time_days=np.array([at(1990), at(1991)]), lat=np.array([10.0, 10.0]), lon=np.array([1.0, 1.0]),
                        cls=np.array(["small", "large"]), observed_slots=np.array([slot, slot + 8, K.slot_at(1991, 8, 1, 0)], np.int64))
    cat = K.npz_catalog(path, [1990])
    assert sorted(cat["classes"]["small"]) == [slot] and cat["classes"]["large"] == {}
    assert cat["observed"] == {slot, slot + 8, K.slot_at(1991, 8, 1, 0)}, "an observed image with no system in it is still observed"


def test_the_held_out_year_is_refused_wherever_years_are_taken():
    with pytest.raises(SystemExit, match="held-out season"):
        K.profile_counts([], {"observed": set(), "classes": {"large": {}}}, [2004, 2005, 2006], "large")
    with pytest.raises(SystemExit, match="held-out season"):
        K.isccp_catalog("/no/small.nc", "/no/large.nc", [2005])
    with pytest.raises(SystemExit, match="held-out season"):
        K.npz_catalog("/no/catalog.npz", [2005])
