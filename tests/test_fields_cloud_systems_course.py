"""The cloud-system counts split by the later course of the stored track, on made-up data."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

import fields_cloud_systems_course as P  # noqa: E402

K = P.C
YEARS = list(range(1984, 1996))
WEST10, TRAVEL15 = P.CRITERIA
LATER, NOT = P.GROUPS
INSIDE, ALL = P.SCOPES
NOT_READABLE, NOT_SHOWN, DIFFER, NO_DIFFERENCE = P.OUTCOMES


def at(year, day=1, hour=0):
    return K.F.day(year, 8, day, hour)


def track(track_id, year, lons, lat=10.0):
    """One observation a day from 1 August, at the longitudes given."""
    n = len(lons)
    return {"id": track_id, "time": np.array([at(year, 1 + i) for i in range(n)]), "lat": np.full(n, lat), "lon": np.array(lons, float)}


def catalog(points):
    """`points` is a list of (year, day, lat, lon, class). Every day of every year also gets one far-off
    small system, so that its slot counts as observed."""
    rows = [(y, d, 20.0, 45.0, "small") for y in YEARS for d in range(1, 6)] + list(points)
    return K.make_catalog([at(r[0], r[1]) for r in rows], [r[2] for r in rows], [r[3] for r in rows], np.array([r[4] for r in rows]))


def arrays(obs, cat, cls="large"):
    counts, observed = K.profile_counts(obs, cat, YEARS, cls)
    return K.anomalies(obs, counts, observed, YEARS)


def test_the_later_course_reads_only_observations_after_the_sample():
    t = track(1, 1990, [5.0, 30.0, 16.0, 12.0])        # west of 10 E before the sample at 30 E, never after it
    assert P.later_course(t, 1) == {WEST10: False, TRAVEL15: True}, "18 degrees west later, never west of 10 E later"
    assert P.later_course(t, 3) == {WEST10: False, TRAVEL15: False}, "the last observation has no later course"
    assert P.later_course(track(2, 1990, [30.0, 10.0, 20.0]), 0) == {WEST10: False, TRAVEL15: True}, "exactly 10 E is not west of it"
    assert P.later_course(track(2, 1990, [30.0, 15.0, 20.0]), 0) == {WEST10: False, TRAVEL15: True}, "exactly 15 degrees west counts"
    assert P.later_course(track(3, 1990, [30.0, 15.01, 9.99]), 0) == {WEST10: True, TRAVEL15: True}
    assert P.later_course(track(4, 1990, [30.0, 15.01, 28.0]), 0) == {WEST10: False, TRAVEL15: False}
    shuffled = dict(t, time=t["time"][::-1].copy())    # the order in the file does not decide what is later
    assert P.later_course(shuffled, 2) == {WEST10: True, TRAVEL15: False}, "30 E and 5 E are later than 16 E here"


def test_samples_carry_the_course_of_their_own_track_and_bad_records_stop_the_run():
    through, stays = track(1, 1990, [30.0, 20.0, 5.0]), track(2, 1990, [30.0, 29.0, 28.0])
    got = P.with_course("version_2", 1990, [through, stays], {1, 2})
    course = {(o["track_id"], o["obs"]): o["course"][WEST10] for o in got}
    assert course == {(1, 0): True, (1, 1): True, (1, 2): False, (2, 0): False, (2, 1): False, (2, 2): False}
    assert [o["band"] for o in got if o["track_id"] == 1] == ["20 E to 40 E", "20 E to 40 E", "0 to 20 E"]
    with pytest.raises(SystemExit, match="twice"):
        P.with_course("version_2", 1990, [through, dict(stays, id=1)], {1})
    with pytest.raises(SystemExit, match="outside -180 to 180"):
        P.with_course("version_2", 1990, [track(3, 1990, [30.0, 350.0])], {3})


def test_the_difference_draws_the_same_years_for_both_groups():
    years = np.array([1990, 1990, 1991, 1992, 1992, 1992])
    a = np.array([1.0, 3.0, 2.0, 0.0, 4.0, 5.0])
    same = P.difference(a, years, a, years)
    assert (same["mean"], same["low"], same["high"], same["draws_used"]) == (0.0, 0.0, 0.0, P.B.BOOTSTRAP)
    shifted = P.difference(a, years, a - 0.25, years)
    assert (shifted["mean"], shifted["low"], shifted["high"]) == (0.25, 0.25, 0.25), "a constant offset survives every draw exactly"
    apart = P.difference([1.0, 1.0], [1990, 1991], [0.0], [1992])
    assert apart["mean"] == 1.0 and (apart["low"], apart["high"]) == (1.0, 1.0) and 0 < apart["draws_used"] < P.B.BOOTSTRAP
    assert P.difference([], [], [1.0], [1990]) == {"n_a": 0, "n_b": 1, "mean": None, "low": None, "high": None, "draws_used": 0}
    spread = P.difference([2.0, 0.0, 2.0, 0.0], [1990, 1991, 1992, 1993], [0.0, 0.0, 0.0, 0.0], [1990, 1991, 1992, 1993])
    assert spread["mean"] == 1.0 and spread["low"] < 1.0 < spread["high"]


def test_the_readable_rule_and_each_outcome_on_literal_intervals():
    def w(mean, low, high):
        return {"mean": mean, "low": low, "high": high}
    yes, no = {"low": 0.01, "high": 0.2}, {"low": -0.01, "high": 0.2}
    assert P.readable(w(0.0, -0.1, 0.1), 0.1) and not P.readable(w(0.0, -0.1, 0.1001), 0.1), "half the width against the reference"
    assert not P.readable(w(None, None, None), 0.1) and not P.readable(w(0.0, -0.1, 0.1), None) and not P.readable(w(0.0, -0.1, 0.1), -0.2)
    assert P.reading(w(0.3, 0.05, 0.6), yes, 0.1) == NOT_READABLE, "a wide interval is not read even when it lies above zero"
    assert P.reading(w(0.02, -0.05, 0.09), yes, 0.1) == NOT_SHOWN
    assert P.reading(w(-0.1, -0.15, -0.05), yes, 0.1) == NOT_SHOWN, "an interval below zero is not an excess"
    assert P.reading(w(0.1, 0.0, 0.2), yes, 0.1) == NOT_SHOWN, "a lower end at exactly zero does not lie above it"
    assert P.reading(w(0.1, 0.02, 0.18), yes, 0.1) == DIFFER
    assert P.reading(w(0.1, 0.02, 0.18), no, 0.1) == NO_DIFFERENCE
    assert P.reading(w(0.1, 0.02, 0.18), {"low": None, "high": None}, 0.1) == NO_DIFFERENCE, "a difference that cannot be taken is not shown"


def test_the_sub_band_condition_on_literal_tables():
    def groups(a, b):
        return {LATER: {"windows": {"west": {"mean": a}}}, NOT: {"windows": {"west": {"mean": b}}}}
    assert P.larger_in_each_sub_band({"20 E to 30 E": groups(0.2, 0.1), "30 E to 40 E": groups(0.05, 0.0)}) is True
    assert P.larger_in_each_sub_band({"20 E to 30 E": groups(0.2, 0.1), "30 E to 40 E": groups(0.0, 0.05)}) is False
    assert P.larger_in_each_sub_band({"20 E to 30 E": groups(0.1, 0.1), "30 E to 40 E": groups(0.2, 0.1)}) is False, "equal is not larger"
    assert P.larger_in_each_sub_band({"20 E to 30 E": groups(0.2, 0.1), "30 E to 40 E": groups(None, 0.3)}) is True, "a sub-band without both groups is left out"
    assert P.larger_in_each_sub_band({"20 E to 30 E": groups(None, 0.1), "30 E to 40 E": groups(0.2, None)}) is None


def made_up():
    """A large system at 10 N, 27 E on 1 August 1990 only. Track 1 is stored 3 degrees east of it that day
    and is later west of 10 E. Track 2 is stored 9 degrees east of it, beyond the window, and stays. Track 3
    stays and is stored at 18 N, outside the count band. Track 4 of 1991 is later west of 10 E and has no
    system west of it in any year. Track 5 of 1991 is later 16 degrees west of its first position and never
    west of 10 E, so the two criteria place its first sample in different groups."""
    goes = track(1, 1990, [30.0, 18.0, 4.0], lat=10.0)
    stays = track(2, 1990, [36.0, 35.5, 35.0], lat=12.0)
    north = track(3, 1990, [35.0, 34.5, 34.0], lat=18.0)
    quiet = track(4, 1991, [25.0, 24.0, 2.0], lat=9.0)
    partway = track(5, 1991, [38.0, 22.0, 21.0], lat=10.0)
    obs = P.with_course("version_2", 1990, [goes, stays, north], {1, 2, 3}) + P.with_course("version_2", 1991, [quiet, partway], {4, 5})
    obs += P.with_course("qtrack", 1990, [track(9, 1990, [31.0, 30.0, 29.0], lat=11.0)], {9})
    return obs, catalog([(1990, 1, 10.0, 27.0, "large")])


def test_the_split_puts_each_sample_in_the_group_of_its_track_and_keeps_its_anomaly():
    obs, cat = made_up()
    a = arrays(obs, cat)
    got = P.split(obs, *a, reference=0.5)
    e = got["version_2"][WEST10][INSIDE]
    # inside the band between 20 and 40 E: track 1 on days 1 (30 E) only, since 18 E and 4 E leave the band;
    # tracks 2 and 5 on their three days; track 4 on days 1 and 2 (25 E, 24 E). Track 3 is outside the count band.
    assert e["groups"][LATER]["used"] == 3 and e["groups"][NOT]["used"] == 6
    assert got["version_2"][WEST10][ALL]["groups"][NOT]["used"] == 9, "the three samples stored at 18 N join the other group"
    # the system lies 3 degrees west of track 1 on its day and in no other year, so that sample's anomaly is 1.
    # Seen from track 4 at 25 E it lies to the east, and seen from track 2 at 36 E it lies beyond the window.
    later_west = e["groups"][LATER]["windows"]["west"]["mean"]
    not_later = e["groups"][NOT]["windows"]["west"]["mean"]
    assert later_west == pytest.approx(1.0 / 3, abs=1e-4), "track 1 on day 1 carries it, track 4 on its two days does not"
    assert not_later == 0.0, "nothing lies within the western window of tracks 2 and 5 in any year"
    assert e["difference_west"]["mean"] == pytest.approx(1.0 / 3, abs=1e-4)
    assert e["groups"][LATER]["windows"]["east"]["mean"] == pytest.approx(-(1.0 / 11) / 3, abs=1e-4), "east of track 4 in a control year"
    assert e["reading"] in P.OUTCOMES and e["reference"] == 0.5
    assert "reading" not in got["version_2"][WEST10][ALL], "the reading is made inside the count band only"
    assert e["groups"][LATER]["null_windows"]["west"]["n"] == e["groups"][LATER]["windows"]["west"]["n"] == 3
    assert e["later_west_larger_in_each_sub_band"] is False, "1 against 0 in the eastern sub-band, but 0 against 0 in the western one"
    assert got["qtrack"][WEST10][INSIDE]["groups"][LATER]["used"] == 0 and got["qtrack"][WEST10][INSIDE]["groups"][NOT]["used"] == 3
    # the second criterion groups differently: track 1 at 30 E is later 26 degrees west, track 4 at 25 E is later
    # 23 degrees west and at 24 E 22 degrees west, track 5 at 38 E is later 16 degrees west, track 2 never moves 15
    assert got["version_2"][TRAVEL15][INSIDE]["groups"][LATER]["used"] == 4 and got["version_2"][TRAVEL15][INSIDE]["groups"][NOT]["used"] == 5
    subs = e["sub_bands"]
    assert subs["20 E to 30 E"][LATER]["used"] == 2 and subs["30 E to 40 E"][LATER]["used"] == 1, "exactly 30 E is in the eastern sub-band"
    assert subs["20 E to 30 E"][NOT]["used"] == 2 and subs["30 E to 40 E"][NOT]["used"] == 4
    assert subs["30 E to 40 E"][LATER]["windows"]["west"]["mean"] == 1.0 and subs["20 E to 30 E"][LATER]["windows"]["west"]["mean"] == 0.0
    assert got["version_2"]["sub_bands"][ALL]["30 E to 40 E"]["used"] == 8 and got["version_2"]["sub_bands"][INSIDE]["30 E to 40 E"]["used"] == 5


def test_the_description_counts_samples_and_tracks_and_the_check_stops_on_groups_that_do_not_add_up():
    obs, cat = made_up()
    d = P.describe(obs)["version_2"][WEST10]
    assert d[INSIDE][LATER] == {"observations": 3, "tracks": 2, "mean_year": 1990.67, "longitude_quartiles": [24.5, 25.0, 27.5],
                                "latitude_quartiles": [9.0, 9.0, 9.5]}
    assert d[INSIDE][NOT]["tracks"] == 2 and d[ALL][NOT]["tracks"] == 3 and d[ALL][NOT]["observations"] == 9
    assert P.describe(obs)["version_2"][TRAVEL15][INSIDE][LATER]["tracks"] == 3
    a = arrays(obs, cat)
    got = P.split(obs, *a)
    retained = K.summarize(obs, *a)
    P.check_blocks(got, retained, "made-up")
    retained["version_2"][P.BAND]["used"] += 1
    with pytest.raises(SystemExit, match="the retained record 13"):
        P.check_blocks(got, retained, "made-up")
    retained["version_2"][P.BAND]["used"] -= 1
    got["version_2"][TRAVEL15][INSIDE]["groups"][LATER]["used"] += 1
    with pytest.raises(SystemExit, match="the sub-bands 9"):
        P.check_blocks(got, retained, "made-up")
