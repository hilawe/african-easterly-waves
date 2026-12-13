"""The chance rate of the storm association, on made-up seasons with known answers."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import fields_storm_association as F  # noqa: E402
import fields_storm_association_null as N  # noqa: E402

YEARS = [1990, 1991, 1992, 1993]


def track(year, lon0=-40.0):
    """A stored track over the central Atlantic on 8 to 10 August of the given year."""
    t0 = F.day(year, 8, 8)
    return {"id": 0, "time": t0 + 0.25 * np.arange(9), "lat": np.full(9, 10.0), "lon": lon0 - 1.0 * np.arange(9)}


def storm(season, month=8, dayofmonth=9):
    ev = {"time": f"{season}-{month:02d}-{dayofmonth:02d}T00:00:00Z", "lat": 10.0, "lon": -44.5}
    return {"season": season, "first_depression_or_stronger": ev, "first_tropical_storm": None}


def test_an_event_is_moved_to_the_same_date_and_place_in_another_season():
    assert N.moved(storm(1990)["first_depression_or_stronger"], 1993) == {"time": "1993-08-09T00:00:00Z", "lat": 10.0, "lon": -44.5}


def test_the_chance_rate_counts_only_the_seasons_the_storm_did_not_occur_in():
    """Version 2 has a track at that place and date in the storm's own season and in the next
    one. Only the next one counts, since the own season is the association and not chance."""
    stored = {("version_2", 1990): [track(1990)], ("version_2", 1991): [track(1991)]}
    got = N.chance_counts({"A": storm(1990), "late": storm(1990, 11, 5)}, YEARS, lambda rec, y: stored.get((rec, y), []))
    b = got["first_depression_or_stronger | wider"]["by_record"]
    assert b["version_2"] == {"1": {"storms": 1, "with_candidate": 1}, "2": {"storms": 1, "with_candidate": 0},
                              "3": {"storms": 1, "with_candidate": 0}, "pooled": {"storms": 3, "with_candidate": 1}}
    assert b["qtrack"]["pooled"] == {"storms": 3, "with_candidate": 0}
    assert got["first_depression_or_stronger | wider"]["by_event_stratum"] == {
        "40 to 70 W, south of 25 N": {"moved_events": 3, "version_2": 1, "qtrack": 0}}
    assert got["first_tropical_storm | wider"]["by_record"]["version_2"]["pooled"] == {"storms": 0, "with_candidate": 0}
    assert "cohort_flag_share_by_first_band" not in b["version_2"], "no cohort was given, so no flag share is offered"


def test_the_flag_has_a_chance_rate_counted_by_band_for_each_move():
    """The cohort holds the 1991 track and one track of 1992 that no moved event comes near.
    Two storms of 1990 are moved onto the same 1991 track, which is one flagged track and
    not two."""
    stored = {("version_2", 1990): [track(1990)], ("version_2", 1991): [track(1991)], ("version_2", 1992): [track(1992, lon0=20.0)]}
    cohort = {("version_2", 1991): {0: "10 E to 30 E"}, ("version_2", 1992): {0: "10 E to 30 E"}}
    got = N.chance_counts({"A": storm(1990), "B": storm(1990)}, YEARS, lambda rec, y: stored.get((rec, y), []),
                          cohort_of=lambda rec, y: cohort.get((rec, y), {}))
    block = got["first_depression_or_stronger | wider"]["by_record"]["version_2"]
    assert block["1"] == {"storms": 2, "with_candidate": 2}
    shares = block["cohort_flag_share_by_first_band"]
    assert shares["10 E to 30 E"] == {"cohort_tracks": 2, "flagged_by_move": [1, 0, 0], "mean_flagged": 0.33}
    assert shares["west of 10 W"] == {"cohort_tracks": 0, "flagged_by_move": [0, 0, 0], "mean_flagged": 0.0}


def test_the_list_of_seasons_wraps_and_a_storm_of_the_last_season_is_moved_to_the_first():
    stored = {("qtrack", 1990): [track(1990)]}
    got = N.chance_counts({"Z": storm(1993)}, YEARS, lambda rec, y: stored.get((rec, y), []))
    assert got["first_depression_or_stronger | wider"]["by_record"]["qtrack"]["1"] == {"storms": 1, "with_candidate": 1}


def test_too_few_seasons_and_the_held_out_season_are_refused():
    with pytest.raises(SystemExit, match="too few seasons"):
        N.chance_counts({"A": storm(1990)}, [1990, 1991, 1992], lambda rec, y: [])
    with pytest.raises(SystemExit, match="held-out season"):
        N.chance_counts({"A": storm(2004)}, [2003, 2004, 2005, 2006, 2007], lambda rec, y: [])


def test_every_tied_nearest_track_of_a_moved_event_takes_the_flag_and_the_span_is_the_shared_one():
    twin = dict(track(1991), id=4)
    stored = {("version_2", 1991): [track(1991), twin]}
    cohort = {("version_2", 1991): {0: "10 E to 30 E", 4: "10 E to 30 E"}}
    got = N.chance_counts({"A": storm(1990)}, YEARS, lambda rec, y: stored.get((rec, y), []), cohort_of=lambda rec, y: cohort.get((rec, y), {}))
    shares = got["first_depression_or_stronger | prototype"]["by_record"]["version_2"]["cohort_flag_share_by_first_band"]
    assert shares["10 E to 30 E"]["flagged_by_move"] == [2, 0, 0]
    # a storm of 31 October moved a season on is not matched on an observation of 1 November
    late = {"season": 1990, "first_depression_or_stronger": {"time": "1990-10-31T12:00:00Z", "lat": 10.0, "lon": -44.5}, "first_tropical_storm": None}
    after = {"id": 0, "time": np.array([F.day(1991, 11, 1, 0)]), "lat": np.array([10.0]), "lon": np.array([-44.5])}
    got = N.chance_counts({"L": late}, YEARS, lambda rec, y: [after] if (rec, y) == ("version_2", 1991) else [])
    assert got["first_depression_or_stronger | wider"]["by_record"]["version_2"]["1"] == {"storms": 1, "with_candidate": 0}
