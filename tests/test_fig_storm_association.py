"""The storm-association figure draws what the records hold, on a made-up pair of records."""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import fig_storm_association as G  # noqa: E402

BANDS = ["west of 10 W", "10 W to 10 E", "10 E to 30 E", "east of 30 E"]
KEY = "first_depression_or_stronger | prototype"


def records():
    def rec(no_candidate, first, flagged, cohort):
        share = {b: {"flagged": f, "cohort_tracks": c} for b, f, c in zip(BANDS, flagged, cohort)}
        fewer = {b: {"flagged": max(f - 1, 0), "cohort_tracks": c} for b, f, c in zip(BANDS, flagged, cohort)}
        return {"no_candidate": no_candidate, "nearest_earliest_recorded": {"first_band": dict(zip(BANDS, first))},
                "nearest_latest_recorded": {"first_band": dict(zip(BANDS, reversed(first)))},
                "cohort_flag_share_by_first_band": share,
                "cohort_flag_share_sensitivity": {"earliest_recorded_only": share, "latest_recorded_only": fewer}}
    association = {"rules": {"first_longitude_bands": BANDS}, "summary": {G.PERIOD: {KEY: {
        "storms_counted": 10,
        "by_record": {"version_2": rec(2, [6, 1, 1, 0], [3, 1, 1, 0], [10, 20, 50, 0]), "qtrack": rec(5, [1, 2, 1, 1], [1, 2, 4, 1], [5, 10, 40, 4])},
        "by_event_stratum": {"east of 40 W, south of 25 N": {"storms": 4, "version_2": 3, "qtrack": 4},
                             "west of 70 W, 25 N or north": {"storms": 6, "version_2": 5, "qtrack": 1}}}}}}
    chance = {"chance": {KEY: {
        "by_record": {r: {"cohort_flag_share_by_first_band": {b: {"mean_flagged": m, "cohort_tracks": c} for b, m, c in zip(BANDS, means, cohort)}}
                      for r, means, cohort in (("version_2", [1.0, 0.5, 0.0, 0.0], [10, 20, 50, 0]), ("qtrack", [0.5, 1.0, 2.0, 0.4], [5, 10, 40, 4]))},
        "by_event_stratum": {"east of 40 W, south of 25 N": {"moved_events": 12, "version_2": 3, "qtrack": 6},
                             "west of 70 W, 25 N or north": {"moved_events": 18, "version_2": 0, "qtrack": 0}}}}}
    return association, chance


def test_the_panel_values_are_the_shares_the_records_hold():
    v = G.panel_values(*records())
    assert v["storms_counted"] == 10 and [row["stratum"] for row in v["a"]] == ["east of 40 W, south of 25 N", "west of 70 W, 25 N or north"]
    assert v["a"][0]["version_2"] == 75.0 and v["a"][0]["qtrack"] == 100.0 and v["a"][0]["version_2_chance"] == 25.0 and v["a"][0]["qtrack_chance"] == 50.0
    assert v["a"][1]["storms"] == 6 and v["a"][1]["qtrack"] == pytest.approx(100.0 / 6) and v["a"][1]["qtrack_chance"] == 0.0
    assert v["b"][0]["version_2"] == {"count": 6, "of": 8, "percent": 75.0, "other_percents": [0.0]}
    assert v["b"][0]["qtrack"] == {"count": 1, "of": 5, "percent": 20.0, "other_percents": [20.0]}
    assert v["c"][2]["version_2"] == {"count": 1, "of": 50, "percent": 2.0, "other_percents": [2.0, 0.0], "chance_percent": 0.0}
    assert v["c"][2]["qtrack"] == {"count": 4, "of": 40, "percent": 10.0, "other_percents": [10.0, 7.5], "chance_percent": 5.0}
    assert v["c"][3]["version_2"]["percent"] is None and v["c"][3]["version_2"]["chance_percent"] is None, "an empty band has no share"


def test_the_figure_is_written_once_and_never_over_an_existing_file(tmp_path):
    out = str(tmp_path / "figure.pdf")
    drawn = G.render(G.panel_values(*records()), out)
    assert drawn == {"strata": 2, "bands": 4} and os.path.getsize(out) > 5000
    with pytest.raises(FileExistsError):
        G.render(G.panel_values(*records()), out)


def test_two_records_that_do_not_describe_one_cohort_are_refused():
    """The baseline of panel (c) is the moved events' mean count over the cohort size of the
    association record. With a baseline record made for another cohort the figure drew a share
    of the wrong denominator and said nothing (found by an independent reading on 2026-12-02).
    The same holds for the moved events of panel (a), which are a whole number of moves of the
    storms counted."""
    association, chance = records()
    chance["chance"][KEY]["by_record"]["qtrack"]["cohort_flag_share_by_first_band"]["10 E to 30 E"]["cohort_tracks"] = 1
    with pytest.raises(SystemExit, match="cohort"):
        G.panel_values(association, chance)
    association, chance = records()
    chance["chance"][KEY]["by_event_stratum"]["east of 40 W, south of 25 N"]["moved_events"] = 13
    with pytest.raises(SystemExit, match="moved"):
        G.panel_values(association, chance)


def test_the_two_single_choices_of_panel_c_are_told_apart():
    v = G.panel_values(*records())
    assert v["c"][2]["qtrack"]["other_percents"] == [10.0, 7.5], "earliest-recorded first, latest-recorded second"
    assert G.OTHER_MARKERS == ("o", "^") and "nearness flag" in G.TITLES["c"]
