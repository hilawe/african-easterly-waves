"""The stored latitudes of the cloud-system samples and the counts split by them, on made-up data."""
import copy
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

import fields_cloud_systems_latitudes as L  # noqa: E402

K = L.C
YEARS = list(range(1984, 1996))
SOUTH, INSIDE, NORTH = L.GROUPS


def _obs(record, band, lats):
    return [{"record": record, "band": band, "lat": float(v)} for v in lats]


def at(year):
    return K.F.day(year, 8, 1, 0)


def obs_at(year, lat, track_id, lon=30.0, record="version_2"):
    return {"record": record, "year": year, "track_id": track_id, "obs": 0, "time_days": at(year), "month": 8, "day": 1, "hour": 0,
            "lat": lat, "lon": lon, "band": K.position_band(lon)}


def catalog(points):
    rows = [(y, 20.0, 45.0, "small") for y in YEARS] + list(points)
    return K.make_catalog([at(r[0]) for r in rows], [r[1] for r in rows], [r[2] for r in rows], np.array([r[3] for r in rows]))


def arrays(obs, cat, cls="large"):
    counts, observed = K.profile_counts(obs, cat, YEARS, cls)
    return K.anomalies(obs, counts, observed, YEARS)


def test_the_band_edges_count_as_inside():
    assert [L.group_of(v) for v in (4.99, 5.0, 10.0, 15.0, 15.01)] == [SOUTH, INSIDE, INSIDE, INSIDE, NORTH]


def test_numbers_south_inside_and_north_and_the_quartiles():
    e = L.describe(_obs("version_2", "20 E to 40 E", [2.0, 5.0, 10.0, 15.0, 15.25, 20.0]))["version_2"]["20 E to 40 E"]
    assert e["observations"] == 6
    assert (e["south_of_band"], e["inside_band"], e["north_of_band"]) == (1, 3, 2)
    assert e["latitude_quartiles"] == [6.25, 12.5, 15.19]


def test_records_and_bands_are_kept_apart():
    obs = _obs("version_2", "20 E to 40 E", [18.0, 19.0]) + _obs("qtrack", "20 E to 40 E", [8.0]) + _obs("qtrack", "0 to 20 E", [22.0])
    d = L.describe(obs)
    assert d["version_2"]["20 E to 40 E"]["north_of_band"] == 2
    assert d["qtrack"]["20 E to 40 E"]["north_of_band"] == 0
    assert d["qtrack"]["0 to 20 E"]["north_of_band"] == 1
    assert d["version_2"]["0 to 20 E"]["observations"] == 0 and d["version_2"]["0 to 20 E"]["latitude_quartiles"] is None


def test_the_split_groups_samples_by_stored_latitude_and_leaves_each_anomaly_as_it_was():
    # a large system 3 degrees west of 30 E in 1990 only. The sample of 1990 stored at 10 N carries it,
    # and the samples stored at 18 N and at 3 N are of 1991, where the same place holds nothing.
    cat = catalog([(1990, 10.0, 27.0, "large")])
    # the order is not its own mirror image, so anomalies handed to the wrong samples would show
    obs = [obs_at(1990, 10.0, 1), obs_at(1990, 12.0, 4, record="qtrack"), obs_at(1991, 18.0, 2), obs_at(1991, 3.0, 3)]
    a = arrays(obs, cat)
    by_group = L.split(obs, *a)
    west = lambda g, rec="version_2": by_group[g][rec]["20 E to 40 E"]["windows"]["west"]  # noqa: E731
    assert by_group[INSIDE]["version_2"]["20 E to 40 E"]["used"] == 1 and west(INSIDE)["mean"] == 1.0
    assert by_group[NORTH]["version_2"]["20 E to 40 E"]["used"] == 1 and west(NORTH)["mean"] == pytest.approx(-1.0 / 11, abs=1e-4)
    assert by_group[SOUTH]["version_2"]["20 E to 40 E"]["used"] == 1 and west(SOUTH)["mean"] == pytest.approx(-1.0 / 11, abs=1e-4)
    assert west(INSIDE, "qtrack")["mean"] == 1.0 and "qtrack" not in by_group[NORTH]
    full = K.summarize(obs, *a)
    assert full["version_2"]["20 E to 40 E"]["used"] == 3
    assert full["version_2"]["20 E to 40 E"]["windows"]["west"]["mean"] == pytest.approx((1.0 - 2.0 / 11) / 3, abs=1e-4)
    L.check_against(full, by_group, full, "made-up")


def test_the_check_stops_on_a_record_that_differs_and_on_groups_that_do_not_add_up():
    cat = catalog([(1990, 10.0, 27.0, "large")])
    obs = [obs_at(1990, 10.0, 1), obs_at(1991, 18.0, 2)]
    a = arrays(obs, cat)
    full, by_group = K.summarize(obs, *a), L.split(obs, *a)
    other = copy.deepcopy(full)
    other["version_2"]["20 E to 40 E"]["windows"]["west"]["mean"] += 0.001
    with pytest.raises(SystemExit, match="differ from the retained record"):
        L.check_against(full, by_group, other, "made-up")
    counted = copy.deepcopy(full)
    counted["version_2"]["20 E to 40 E"]["used"] += 1
    with pytest.raises(SystemExit, match="differ from the retained record"):
        L.check_against(full, by_group, counted, "made-up")
    fewer = {g: v for g, v in by_group.items() if g != NORTH}
    with pytest.raises(SystemExit, match="latitude groups hold 1 for observations, the record 2"):
        L.check_against(full, fewer, full, "made-up")
    for path in (("windows", "west", "high"), ("null_windows", "east", "mean"), ("profile", 0, "low"), ("mean_control_count", 3), ("tracks_used",)):
        changed = copy.deepcopy(full)
        cell = changed["version_2"]["20 E to 40 E"]
        for key in path[:-1]:
            cell = cell[key]
        cell[path[-1]] = 999
        with pytest.raises(SystemExit, match="differ from the retained record"):
            L.check_against(full, by_group, changed, f"made-up {path}")
    short = copy.deepcopy(by_group)
    short[NORTH]["version_2"]["20 E to 40 E"]["too_few_controls"] += 1
    with pytest.raises(SystemExit, match="hold 1 for too_few_controls, the record 0"):
        L.check_against(full, short, full, "made-up")
    short = copy.deepcopy(by_group)
    short[NORTH]["version_2"]["20 E to 40 E"]["used"] -= 1
    with pytest.raises(SystemExit, match="hold 1 for used, the record 2"):
        L.check_against(full, short, full, "made-up")
    missing = copy.deepcopy(full)
    missing["qtrack"] = copy.deepcopy(full["version_2"])
    with pytest.raises(SystemExit, match="differ from the retained record"):
        L.check_against(full, by_group, missing, "made-up")
