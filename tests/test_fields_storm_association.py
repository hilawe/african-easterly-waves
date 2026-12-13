"""The storm association and its flag, on small made-up records with known answers.

Every case builds a season of a few stored tracks and a few storm events by hand, so the
candidate counts, the tied nearest tracks, the paired table and the flag shares can be
written down before the script is run.
"""
import os
import sys

import numpy as np
import pytest
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import fields_storm_association as F  # noqa: E402

YEAR = 1990
TIGHT, WIDE = F.SETTINGS["prototype"], F.SETTINGS["wider"]
# one polygon standing for the archive's Africa region, 20 W to 50 E and 5 S to 30 N
REGIONS = [("AFR", Path(np.array([[-20.0, -5.0], [50.0, -5.0], [50.0, 30.0], [-20.0, 30.0], [-20.0, -5.0]])))]


def track(tid, start, lons, lat=10.0):
    """A stored track first recorded at `start` (month, day, hour), one step every six hours."""
    t0 = F.day(YEAR, *start)
    lons = np.asarray(lons, float)
    return {"id": tid, "time": t0 + 0.25 * np.arange(lons.size), "lat": np.full(lons.size, float(lat)), "lon": lons}


def event(month, dayofmonth, hour, lat, lon):
    return {"time": f"{YEAR}-{month:02d}-{dayofmonth:02d}T{hour:02d}:00:00Z", "lat": lat, "lon": lon, "usa_status": "TD", "nature": "TS"}


def storm(dep, ts=None, name="X"):
    return {"name": name, "season": YEAR, "class": "made up", "first_depression_or_stronger": dep, "first_tropical_storm": ts}


@pytest.fixture()
def season(monkeypatch):
    """Version 2 holds a long track from 20 E to the Atlantic, one short Atlantic track and
    one short eastern track. QTrack holds one track from 5 E to the Atlantic."""
    long_lons = 20.0 - 2.0 * np.arange(41)              # 20 E on 1 August, 60 W ten days later
    records = {"version_2": [track(0, (8, 1, 0), long_lons), track(1, (8, 9, 0), -48.0 - 2.0 * np.arange(8)),
                             track(2, (8, 1, 0), 35.0 - 0.5 * np.arange(8))],
               "qtrack": [track(1, (8, 3, 12), 5.0 - 2.0 * np.arange(31))]}
    monkeypatch.setattr(F, "load_record", lambda rec, year, product, qdir: (records[rec], F.day(year, 6, 1), {"made": "up"}))
    return records


def test_the_window_is_june_through_october():
    assert F.in_window(event(6, 1, 0, 10, -30), YEAR) and F.in_window(event(10, 31, 18, 10, -30), YEAR)
    assert not F.in_window(event(5, 31, 18, 10, -30), YEAR) and not F.in_window(event(11, 1, 0, 10, -30), YEAR)


def test_each_band_is_closed_on_its_western_edge():
    assert [F.band_of(x) for x in (-10.01, -10.0, 9.99, 10.0, 29.99, 30.0)] == [
        "west of 10 W", "10 W to 10 E", "10 W to 10 E", "10 E to 30 E", "10 E to 30 E", "east of 30 E"]


def test_the_held_out_season_is_refused_before_any_file_is_opened():
    with pytest.raises(SystemExit, match="held-out season"):
        F.load_record("version_2", 2005, "/no/such/product", "/no/such/dir")
    with pytest.raises(SystemExit, match="held-out season"):
        F.associate_year(2005, {}, "/no/such/product", "/no/such/dir", REGIONS)


def test_the_nearest_candidate_is_the_nearest_whatever_the_order_of_the_file(season):
    ev = event(8, 9, 0, 10.0, -44.5)                    # the long track is at 44 W then, the short one at 48 W
    for tracks in (season["version_2"], list(reversed(season["version_2"]))):
        got = F.nearest_candidate(tracks, ev, WIDE, cohort={0})
        assert got["n_candidates"] == 2 and got["n_tied"] == 1 and got["tied_track_ids"] == [0]
        n = got["nearest"]
        assert n == got["nearest_latest"] and n["track_id"] == 0 and n["first_lon"] == 20.0 and n["first_band"] == "10 E to 30 E" and n["in_cohort"]
        assert n["hours_recorded_before_event"] == 192.0 and n["lag_hours"] == 0.0
        assert 50.0 < n["distance_km"] < 60.0           # half a degree of longitude at 10 N
    assert F.nearest_candidate(season["version_2"], event(8, 9, 0, 40.0, -44.5), WIDE, cohort=set()) == {
        "n_candidates": 0, "n_tied": 0, "tied_track_ids": [], "nearest": None, "nearest_latest": None}


def test_equally_near_tracks_are_all_kept_and_none_is_taken_by_its_place_in_the_file():
    """Two stored tracks share their Atlantic positions, as duplicated tracks do. One was
    first recorded at 20 E on 1 August and the other at 30 W on 7 August. A review found the
    first in the file standing for both, which moved the eastern flag counts severalfold."""
    shared = -30.0 - 2.0 * np.arange(12)                # 30 W on 7 August 06 UTC, both tracks from there on
    old = track(5, (8, 1, 0), np.concatenate([20.0 - 2.0 * np.arange(25), shared]))
    new = track(9, (8, 7, 6), shared)
    ev = event(8, 8, 0, 10.0, -36.4)
    for tracks in ([old, new], [new, old]):
        got = F.nearest_candidate(tracks, ev, TIGHT, cohort={5})
        assert got["n_tied"] == 2 and got["tied_track_ids"] == [5, 9]
        assert got["nearest"]["track_id"] == 5 and got["nearest"]["first_band"] == "10 E to 30 E" and got["nearest"]["in_cohort"]
        assert got["nearest_latest"]["track_id"] == 9 and got["nearest_latest"]["first_band"] == "west of 10 W" and not got["nearest_latest"]["in_cohort"]
        assert got["nearest"]["hours_recorded_before_event"] == 168.0 and got["nearest_latest"]["hours_recorded_before_event"] == 18.0


def test_a_distance_is_compared_before_it_is_rounded():
    near = {"id": 1, "time": np.array([F.day(YEAR, 8, 9)]), "lat": np.array([10.0]), "lon": np.array([-45.4145])}
    nearer = {"id": 2, "time": np.array([F.day(YEAR, 8, 9)]), "lat": np.array([10.0]), "lon": np.array([-45.4142])}
    got = F.search_candidates([near, nearer], event(8, 9, 0, 10.0, -44.5), TIGHT)
    assert got[0]["distance_km"] == got[1]["distance_km"] and got[0]["distance_km_raw"] < got[1]["distance_km_raw"]
    assert [c["track_index"] for c in got] == [1, 0] and len(F.tied_nearest(got)) == 1


@pytest.mark.parametrize("cfg, hours", [(TIGHT, 6.0), (WIDE, 24.0)])
def test_an_observation_counts_up_to_the_edge_of_the_time_window_and_not_past_it(cfg, hours):
    def one(offset_hours):
        return [{"id": 0, "time": np.array([F.day(YEAR, 8, 9) + offset_hours / 24.0]), "lat": np.array([10.0]), "lon": np.array([-44.5])}]
    ev = event(8, 9, 0, 10.0, -44.5)
    for offset in (-hours, hours, hours - 6.0, 0.0):
        assert len(F.search_candidates(one(offset), ev, cfg)) == 1, offset
    for offset in (-hours - 6.0, hours + 6.0):
        assert F.search_candidates(one(offset), ev, cfg) == [], offset


def test_a_candidate_is_found_only_on_observations_inside_the_span_both_records_hold():
    """Version 2 is stored for the whole year and QTrack from June through October. An event
    on 1 June cannot be matched on an observation of 31 May, nor one on 31 October on an
    observation of 1 November, although both lie inside the time window."""
    def at(month, dayofmonth, hour):
        return [{"id": 0, "time": np.array([F.day(YEAR, month, dayofmonth, hour)]), "lat": np.array([10.0]), "lon": np.array([-44.5])}]
    june, october = event(6, 1, 6, 10.0, -44.5), event(10, 31, 12, 10.0, -44.5)
    assert F.search_candidates(at(5, 31, 18), june, WIDE) == [] and len(F.search_candidates(at(6, 1, 0), june, WIDE)) == 1
    assert F.search_candidates(at(11, 1, 0), october, WIDE) == [] and len(F.search_candidates(at(10, 31, 18), october, WIDE)) == 1
    assert F.observation_span(YEAR) == (F.day(YEAR, 6, 1, 0), F.day(YEAR, 10, 31, 18))


def test_the_search_agrees_with_the_earlier_one_where_nothing_is_tied_or_at_the_edge(season):
    ev = event(8, 9, 0, 10.0, -44.5)
    for cfg in (TIGHT, WIDE):
        old = F.C.candidates(season["version_2"], ev, **cfg)
        new = F.search_candidates(season["version_2"], ev, cfg)
        assert [(c["track_index"], c["distance_km"], c["lag_hours"]) for c in new] == [(c["track_index"], c["distance_km"], c["lag_hours"]) for c in old]


def test_a_track_at_the_first_step_of_its_record_is_left_out_of_the_cohort_and_only_there():
    """Both records hold a track first recorded on 1 June 00 UTC. That is the first step of a
    QTrack file and not of a version 2 file, which begins on 1 January."""
    tracks = [track(0, (6, 1, 0), [10.0, 8.0]), track(1, (6, 2, 0), [10.0, 8.0])]
    assert F.cohort_ids(tracks, YEAR, REGIONS, F.day(YEAR, 1, 1)) == {0, 1}
    assert F.cohort_ids(tracks, YEAR, REGIONS, F.day(YEAR, 6, 1)) == {1}


def test_a_season_is_counted_as_written_down_beforehand(season):
    storms = {"A": storm(event(8, 9, 0, 10.0, -44.5), event(8, 10, 0, 12.0, -50.0), name="A"),   # both records have a wave there
              "B": storm(event(8, 3, 0, 10.0, 4.0), name="B"),                                      # the long version 2 track is at 4 E then
              "C": storm(event(9, 20, 0, 30.0, -75.0), name="C"),                                   # no wave anywhere near
              "D": storm(event(11, 5, 0, 10.0, -44.5), name="D"),                                   # outside the window
              "E": storm(event(8, 1, 12, 10.0, 34.0), name="E")}                                    # only version 2 has a track there
    rows, cohorts, _links = F.associate_year(YEAR, storms, None, None, REGIONS)
    assert cohorts["version_2"] == {0: "10 E to 30 E", 2: "east of 30 E"}                           # track 1 starts over the Atlantic
    assert cohorts["qtrack"] == {1: "10 W to 10 E"}
    assert rows["D"]["events"]["first_depression_or_stronger"]["in_window"] is False and rows["D"]["records"]["version_2"] == {}
    assert rows["A"]["events"]["first_tropical_storm"]["stratum"] == "40 to 70 W, south of 25 N"
    assert rows["C"]["events"]["first_depression_or_stronger"]["stratum"] == "west of 70 W, 25 N or north"
    s = F.summarize(rows, {YEAR: cohorts}, [YEAR])
    dep = s["first_depression_or_stronger | wider"]
    assert dep["storms_counted"] == 4                                                               # A, B, C and E
    v, q = dep["by_record"]["version_2"], dep["by_record"]["qtrack"]
    assert (v["no_candidate"], v["one_candidate"], v["several_candidates"], v["tied_nearest"]) == (1, 2, 1, 0)
    assert (q["no_candidate"], q["one_candidate"], q["several_candidates"]) == (2, 2, 0)
    assert dep["paired"] == {"both": 2, "only_version_2": 1, "only_qtrack": 0, "neither": 1}
    assert v["flagged_tracks"] == 2, "three storms, two of them with the same nearest track, flag two tracks"
    first = v["nearest_earliest_recorded"]
    assert first["first_band"]["10 E to 30 E"] == 2 and first["first_band"]["east of 30 E"] == 1 and first["in_cohort"] == 3
    assert first["median_hours_recorded_before_event"] == 48.0 and first["first_recorded_after_event"] == 0
    assert v["nearest_latest_recorded"] == first, "nothing is tied in this season"
    assert v["cohort_flag_share_by_first_band"]["10 E to 30 E"] == {"cohort_tracks": 1, "flagged": 1}
    assert v["cohort_flag_share_by_first_band"]["east of 30 E"] == {"cohort_tracks": 1, "flagged": 1}
    assert v["cohort_flag_share_by_first_band"]["west of 10 W"] == {"cohort_tracks": 0, "flagged": 0}
    assert v["cohort_flag_share_sensitivity"]["earliest_recorded_only"] == v["cohort_flag_share_by_first_band"]
    assert q["cohort_flag_share_by_first_band"]["10 W to 10 E"] == {"cohort_tracks": 1, "flagged": 1}
    assert dep["by_event_stratum"]["west of 70 W, 25 N or north"] == {"storms": 1, "version_2": 0, "qtrack": 0}
    ts = s["first_tropical_storm | prototype"]
    assert ts["storms_counted"] == 1 and ts["paired"]["both"] + ts["paired"]["neither"] + ts["paired"]["only_version_2"] + ts["paired"]["only_qtrack"] == 1


def test_every_tied_track_takes_the_flag_and_the_two_single_choices_are_given_beside_it(monkeypatch):
    shared = -30.0 - 2.0 * np.arange(12)
    records = {"version_2": [track(9, (8, 7, 6), shared), track(5, (8, 1, 0), np.concatenate([20.0 - 2.0 * np.arange(25), shared]))], "qtrack": []}
    monkeypatch.setattr(F, "load_record", lambda rec, year, product, qdir: (records[rec], F.day(year, 6, 1), {}))
    rows, cohorts, _ = F.associate_year(YEAR, {"A": storm(event(8, 8, 0, 10.0, -36.4))}, None, None, REGIONS)
    v = F.summarize(rows, {YEAR: cohorts}, [YEAR])["first_depression_or_stronger | prototype"]["by_record"]["version_2"]
    assert v["tied_nearest"] == 1 and v["flagged_tracks"] == 2
    assert v["cohort_flag_share_by_first_band"]["10 E to 30 E"] == {"cohort_tracks": 1, "flagged": 1}
    assert v["cohort_flag_share_sensitivity"]["earliest_recorded_only"]["10 E to 30 E"]["flagged"] == 1
    assert v["cohort_flag_share_sensitivity"]["latest_recorded_only"]["10 E to 30 E"]["flagged"] == 0
    assert v["nearest_earliest_recorded"]["first_band"]["10 E to 30 E"] == 1 and v["nearest_latest_recorded"]["first_band"]["west of 10 W"] == 1
    assert v["nearest_earliest_recorded"]["median_hours_recorded_before_event"] == 168.0 and v["nearest_latest_recorded"]["median_hours_recorded_before_event"] == 18.0


def test_equal_first_records_are_settled_by_identifier_whatever_the_order_of_the_file():
    lons = -30.0 - 2.0 * np.arange(12)
    seven, three = track(7, (8, 7, 6), lons), track(3, (8, 7, 6), lons)
    for tracks in ([seven, three], [three, seven]):
        got = F.nearest_candidate(tracks, event(8, 8, 0, 10.0, -36.4), TIGHT, set())
        assert got["n_tied"] == 2 and got["tied_track_ids"] == [3, 7]
        assert got["nearest"]["track_id"] == 3, "the lowest identifier stands for tracks first recorded at the same time"
        assert got["nearest_latest"]["track_id"] == 7, "and the highest for the latest"


def test_a_track_first_recorded_after_the_event_is_counted_as_such(monkeypatch):
    late = track(3, (8, 9, 6), [-44.5, -46.5])           # first recorded six hours after the event
    got = F.nearest_candidate([late], event(8, 9, 0, 10.0, -44.5), TIGHT, cohort=set())
    assert got["nearest"]["hours_recorded_before_event"] == -6.0 and got["nearest"]["lag_hours"] == 6.0
    monkeypatch.setattr(F, "load_record", lambda rec, year, product, qdir: ([late] if rec == "version_2" else [], F.day(year, 6, 1), {}))
    rows, cohorts, _ = F.associate_year(YEAR, {"A": storm(event(8, 9, 0, 10.0, -44.5))}, None, None, REGIONS)
    v = F.summarize(rows, {YEAR: cohorts}, [YEAR])["first_depression_or_stronger | prototype"]["by_record"]["version_2"]
    assert v["nearest_earliest_recorded"]["first_recorded_after_event"] == 1 and v["nearest_earliest_recorded"]["median_hours_recorded_before_event"] == -6.0


def test_a_season_outside_the_period_is_not_counted(season):
    rows, cohorts, _ = F.associate_year(YEAR, {"A": storm(event(8, 9, 0, 10.0, -44.5))}, None, None, REGIONS)
    assert F.summarize(rows, {YEAR: cohorts}, [YEAR + 1])["first_depression_or_stronger | wider"]["storms_counted"] == 0


def test_the_cohort_counts_must_match_the_papers_record_for_every_season_it_covers():
    cohorts = {1990: {"version_2": {1: "a", 2: "a"}, "qtrack": {7: "a"}}, 1991: {"version_2": {1: "a"}, "qtrack": {}}, 2015: {"version_2": {}, "qtrack": {}}}
    known = {1990: {"version_2": 2, "qtrack": 1}, 1991: {"version_2": 1, "qtrack": 0}}
    assert F.cohort_check([1990, 1991, 2015], cohorts, known) == ([1990, 1991], [])
    with pytest.raises(SystemExit, match=r"no paper cohort record for seasons \[1991\]"):
        F.cohort_check([1990, 1991], cohorts, {1990: known[1990]})
    with pytest.raises(SystemExit, match="differ from the paper's record"):
        F.cohort_check([1990, 1991], cohorts, {**known, 1991: {"version_2": 2, "qtrack": 0}})
    with pytest.raises(SystemExit, match="none could be compared"):
        F.cohort_check([2015], cohorts, known)


def test_the_papers_cohort_record_of_a_held_out_season_is_never_opened(tmp_path):
    """The check against the paper's cohort counts parsed every yearly record of its folder, the
    held-out season's among them, and only then kept the years asked for (found by an independent
    reading on 2026-12-02). A record of the held-out season that cannot be parsed shows whether
    it is opened. The year is taken from the file's name before the file is read."""
    import json
    good = {"year": 1990, "sides": {"this_record": {"cohort_n": 72}, "qtrack": {"cohort_n": 40}}}
    (tmp_path / "coast_crossing_1990_fixture.json").write_text(json.dumps(good))
    (tmp_path / "coast_crossing_2005_fixture.json").write_text("this file must never be parsed")
    assert F.paper_cohort_counts(str(tmp_path), [1990, 1991]) == {1990: {"version_2": 72, "qtrack": 40}}
    with pytest.raises(SystemExit):
        F.paper_cohort_counts(str(tmp_path), [1990, 2005])
    # a record whose own year disagrees with its name is refused, not filed under either year
    (tmp_path / "coast_crossing_1991_fixture.json").write_text(json.dumps(dict(good, year=1990)))
    with pytest.raises(SystemExit):
        F.paper_cohort_counts(str(tmp_path), [1990, 1991])
