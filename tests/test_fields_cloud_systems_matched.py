"""The matched comparison of the two records, on made-up samples with known answers."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))

import fields_cloud_systems_matched as M  # noqa: E402

K = M.C
YEARS = list(range(1984, 1996))
NOT_READABLE, REMAINS, NOT_EXCLUDED, EXCLUDED = M.OUTCOMES
SA, SB = (0, 0, 7), (1, 0, 7)                     # two strata, 20 to 25 E and 25 to 30 E, both 5 to 10 N in July


def at(year, hour=0):
    return K.F.day(year, 8, 1, hour)


def obs_at(year, lon=30.0, lat=10.0, track_id=7, record="version_2", month=8):
    return {"record": record, "year": year, "track_id": track_id, "obs": 0, "time_days": at(year), "month": month, "day": 1, "hour": 0,
            "lat": lat, "lon": lon, "band": K.position_band(lon)}


def catalog(points, unobserved=()):
    rows = [(y, 20.0, 45.0, "small") for y in YEARS if y not in unobserved] + list(points)
    return K.make_catalog([at(r[0]) for r in rows], [r[1] for r in rows], [r[2] for r in rows], np.array([r[3] for r in rows]))


def table(missing=()):
    """Full coverage at 1 August 00 UTC of every year, but for (year, west, east) spans given as missing."""
    edges = np.arange(-40.0, 60.0 + 1e-9, 0.5)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cover = np.ones((len(YEARS), centers.size))
    for year, lo, hi in missing:
        cover[YEARS.index(year), (centers >= lo) & (centers < hi)] = 0.0
    return {"edges": edges, "centers": centers, "rows": {K.slot_at(y, 8, 1, 0): i for i, y in enumerate(YEARS)}, "cover": cover, "lat": [2.5, 17.5]}


def spread(n, value, years=YEARS):
    """n samples of one value spread over the years in turn."""
    return [value] * n, [years[i % len(years)] for i in range(n)]


def record(*parts):
    """A record from (stratum, n, value) parts, as values, years and strata."""
    v, y, s = [], [], []
    for key, n, value in parts:
        a, b = spread(n, value)
        v, y, s = v + a, y + b, s + [key] * n
    return v, y, s


def test_an_anomaly_is_the_own_year_less_the_mean_of_the_other_years_that_are_usable():
    values = np.array([[10.0] + [3.0] * 10 + [99.0], [4.0] + [1.0] * 11, [4.0] + [1.0] * 11, [4.0] + [1.0] * 11])
    ok = np.ones((4, 12), bool)
    ok[0, 11] = False                                  # the year holding 99 is not usable
    ok[1, 0] = False                                   # the sample's own year is not usable
    ok[2, 1:3] = False                                 # nine other years are left
    out, k = M.anomaly(values, ok, np.zeros(4, int))
    assert out[0] == 7.0 and k.tolist() == [10, 11, 9, 11]
    assert np.isnan(out[1]) and np.isnan(out[2]) and out[3] == 3.0
    late, _k = M.anomaly(np.array([[1.0] * 11 + [4.0]]), np.ones((1, 12), bool), np.array([11]))
    assert late[0] == 3.0, "the own year is the one named, not the first"


def test_the_window_anomalies_equal_those_of_the_counts_when_no_coverage_is_asked():
    pts = [(1990, 10.0, 27.0, "large")] * 4 + [(1990, 10.0, 33.0, "large")] + [(1991, 10.0, 24.0, "large")] * 2
    obs = [obs_at(1990), obs_at(1991, track_id=8), obs_at(1992, track_id=9), obs_at(1993, lon=25.0, track_id=10)]
    cat = catalog(pts, unobserved=(1992,))
    counts, observed = K.profile_counts(obs, cat, YEARS, "large")
    anom = K.anomalies(obs, counts, observed, YEARS)[0]
    got = M.sample_values(obs, counts, observed, YEARS)
    west, east = K.window_sum(anom, *K.WINDOWS["west"]), K.window_sum(anom, *K.WINDOWS["east"])
    assert np.allclose(got["west"], west, equal_nan=True) and np.allclose(got["west_less_east"], west - east, equal_nan=True)
    assert got["west"][0] == pytest.approx(4.0 - 2.0 / 10) and got["west_less_east"][0] == pytest.approx(4.0 - 2.0 / 10 - 1.0)
    assert np.isnan(got["west"][2]) and got["controls_west"].tolist() == [10, 10, 11, 10]


def test_a_window_is_covered_at_exactly_four_fifths_and_not_below():
    t = table(missing=[(1990, 30.0, 37.5)])
    slot = K.slot_at(1990, 8, 1, 0)
    assert M.window_cover(t, slot, 20.0, 32.5) == pytest.approx(0.8), "5 of 25 half-degree columns are missing"
    assert M.window_cover(t, slot, 20.5, 33.0) == pytest.approx(0.76)
    assert M.window_cover(t, K.slot_at(1991, 8, 1, 0), 27.5, 40.0) == 1.0
    assert np.isnan(M.window_cover(t, K.slot_at(1990, 8, 2, 0), 20.0, 32.5)), "a slot the catalog does not hold"
    assert np.isnan(M.window_cover(t, slot, -45.0, -35.0)) and np.isnan(M.window_cover(t, slot, 50.0, 60.5)), "past the columns"
    holed = table()
    holed["cover"][YEARS.index(1990), 130] = np.nan
    assert np.isnan(M.window_cover(holed, slot, 20.0, 32.5)), "a column with no pixel"
    west, east = M.covered([obs_at(1990), obs_at(1990, lon=30.5, track_id=8), obs_at(1990, lon=10.0, track_id=9)], t, YEARS)
    j = YEARS.index(1990)
    assert west[0, j] and not east[0, j], "the widened windows of 30 E are 20 to 32.5 E and 27.5 to 40 E"
    assert not west[1, j] and west[1].sum() == 11 and east[0].sum() == 11
    assert not west[2].any() and not east[2].any(), "a sample outside the eastern band is not looked up"


def test_the_coverage_rule_drops_the_sample_or_the_control_year_whose_window_was_not_seen():
    """Two large systems 3 degrees west of 30 E in 1990, whose eastern window was not seen."""
    obs = [obs_at(1990), obs_at(1991, track_id=8)]
    cat = catalog([(1990, 10.0, 27.0, "large")] * 2)
    counts, observed = K.profile_counts(obs, cat, YEARS, "large")
    cover = M.covered(obs, table(missing=[(1990, 30.0, 37.5)]), YEARS)
    kept = M.sample_values(obs, counts, observed, YEARS, cover)
    assert np.isnan(kept["west"][0]) and np.isnan(kept["west_less_east"][0]), "both quantities need both windows of the own year"
    assert kept["west"][1] == 0.0 and kept["controls_west"][1] == 10, "1990 is no control for the west either"
    assert kept["west_less_east"][1] == 0.0 and kept["controls_west_less_east"][1] == 10, "1990 is no control for the difference"
    assert np.array_equal(np.isnan(kept["west"]), np.isnan(kept["west_less_east"])), "the two quantities are taken over the same samples"
    plain = M.sample_values(obs, counts, observed, YEARS)
    assert plain["west_less_east"][0] == 2.0 and plain["west_less_east"][1] == pytest.approx(-2.0 / 11)
    assert plain["west"][0] == 2.0 and plain["west"][1] == pytest.approx(-2.0 / 11) and plain["controls_west"][1] == 11
    unseen_west = M.sample_values(obs, counts, observed, YEARS, M.covered(obs, table(missing=[(1990, 22.0, 30.0)]), YEARS))
    assert np.isnan(unseen_west["west"][0]) and np.isnan(unseen_west["west_less_east"][0]), "the western window of 1990 was not seen"
    assert unseen_west["west"][1] == 0.0 and unseen_west["controls_west"][1] == 10, "and 1990 is no control for the west of 1991"
    fewer = M.covered(obs, table(missing=[(1990, 30.0, 37.5), (1992, 30.0, 37.5)]), YEARS)
    assert np.isnan(M.sample_values(obs, counts, observed, YEARS, fewer)["west_less_east"][1]), "nine control years are too few"


def test_strata_are_closed_on_their_western_and_southern_edges_and_take_15_north():
    def key(lon, lat, month=7, year=1990, period=False):
        return M.stratum_of({"lon": lon, "lat": lat, "month": month, "year": year}, period)
    assert [key(x, 7.0) for x in (20.0, 24.99, 25.0, 39.99)] == [(0, 0, 7), (0, 0, 7), (1, 0, 7), (3, 0, 7)]
    assert key(19.99, 7.0) is None and key(40.0, 7.0) is None
    assert [key(30.0, y) for y in (5.0, 9.99, 10.0, 15.0)] == [(2, 0, 7), (2, 0, 7), (2, 1, 7), (2, 1, 7)]
    assert key(30.0, 4.99) is None and key(30.0, 15.01) is None and key(30.0, 7.0, month=6) is None
    assert key(30.0, 7.0, year=1995, period=True) == (2, 0, 7, 0) and key(30.0, 7.0, year=1996, period=True) == (2, 0, 7, 1)
    assert key(30.0, 7.0, year=2008, period=True) is None
    assert M.stratum_name((2, 1, 9)) == "30 to 35 E, 10 to 15 N, month 9" and M.stratum_name((0, 0, 7, 1)).endswith("1996 to 2007")


def test_a_difference_of_composition_alone_is_gone_after_matching():
    first, second = record((SA, 30, 1.0), (SB, 10, 3.0)), record((SA, 10, 1.0), (SB, 30, 3.0))
    assert np.mean(first[0]) - np.mean(second[0]) == -1.0, "before matching the records differ by where their samples lie"
    got = M.matched_difference(first, second)
    assert got["difference"] == {"mean": 0.0, "low": 0.0, "high": 0.0, "draws_used": M.B.BOOTSTRAP}
    assert got["strata_in_support"] == 2 and got["first"] == {"samples": 40, "in_support": 40}
    same = M.matched_difference(first, first)
    assert (same["difference"]["mean"], same["difference"]["low"], same["difference"]["high"]) == (0.0, 0.0, 0.0)


def test_a_difference_inside_every_stratum_is_returned_and_the_three_weightings_are_what_they_say():
    first, second = record((SA, 30, 2.0), (SB, 10, 5.0)), record((SA, 10, 1.0), (SB, 30, 1.0))
    got = {w: M.matched_difference(first, second, weighting=w) for w in ("overlap", "first", "second")}
    assert got["overlap"]["difference"]["mean"] == 2.5 and got["first"]["difference"]["mean"] == 1.75 and got["second"]["difference"]["mean"] == 3.25
    assert got["overlap"]["mean_first"] == 3.5 and got["overlap"]["mean_second"] == 1.0
    assert got["overlap"]["by_stratum"][M.stratum_name(SB)] == {"first": 10, "second": 30, "in_support": True, "mean_first": 5.0, "mean_second": 1.0}
    shifted = M.matched_difference(record((SA, 30, 1.5), (SB, 10, 3.5)), record((SA, 10, 1.0), (SB, 30, 3.0)))
    assert (shifted["difference"]["mean"], shifted["difference"]["low"], shifted["difference"]["high"]) == (0.5, 0.5, 0.5)
    with pytest.raises(SystemExit, match="no weighting"):
        M.matched_difference(first, second, weighting="equal")


def test_overlap_weights_are_not_equal_weights_and_the_other_two_follow_their_record():
    """Strata of 30 and 10 against 10 and 10, with differences of 1 and 4. Equal weights would give 2.5."""
    first, second = record((SA, 30, 2.0), (SB, 10, 5.0)), record((SA, 10, 1.0), (SB, 10, 1.0))
    got = {w: M.matched_difference(first, second, weighting=w)["difference"]["mean"] for w in ("overlap", "first", "second")}
    assert got == {"overlap": 2.2, "first": 1.75, "second": 2.5}


def test_the_interval_takes_the_means_and_the_weights_again_in_every_draw():
    """The first record's samples move from one stratum to the other across the years. The interval is
    worked out again here, draw by draw, and weights held at their overall values would not give it."""
    fv, fy, fs, sv, sy, ss = [], [], [], [], [], []
    for i, year in enumerate(YEARS):
        fv += [2.0] * (4 + i) + [5.0] * (16 - i)
        fs += [SA] * (4 + i) + [SB] * (16 - i)
        fy += [year] * 20
        sv += [1.0] * 10 + [1.0 + 0.1 * i] * 10
        ss += [SA] * 10 + [SB] * 10
        sy += [year] * 20
    got = M.matched_difference((fv, fy, fs), (sv, sy, ss))
    draws = np.random.default_rng(K.SEED).integers(len(YEARS), size=(M.B.BOOTSTRAP, len(YEARS)))
    mine = []
    for draw in draws:
        na, nb = sum(4 + i for i in draw), sum(16 - i for i in draw)              # the first record's samples in each stratum
        mb = np.mean([1.0 + 0.1 * i for i in draw])                              # the second record's mean in the second stratum
        wa, wb = na * 10.0 * len(draw) / (na + 10.0 * len(draw)), nb * 10.0 * len(draw) / (nb + 10.0 * len(draw))
        mine.append((wa * (2.0 - 1.0) + wb * (5.0 - mb)) / (wa + wb))
    assert got["difference"]["low"] == round(float(np.percentile(mine, 2.5)), 4)
    assert got["difference"]["high"] == round(float(np.percentile(mine, 97.5)), 4)
    assert got["difference"]["low"] < got["difference"]["mean"] < got["difference"]["high"]
    assert got["draws_keeping_every_stratum"] == M.B.BOOTSTRAP


def test_a_draw_that_empties_a_stratum_is_counted():
    first = record((SA, 24, 2.0))
    lone = ([1.0] * 12 + [1.0] * 10, YEARS + [1984] * 10, [SA] * 12 + [SB] * 10)       # the second stratum lives in one year only
    other = ([2.0] * 12 + [3.0] * 10, YEARS + [1984] * 10, [SA] * 12 + [SB] * 10)
    got = M.matched_difference(other, lone)
    assert got["strata_in_support"] == 2 and 0 < got["draws_keeping_every_stratum"] < M.B.BOOTSTRAP
    assert got["difference"]["draws_used"] == M.B.BOOTSTRAP, "a draw without that stratum still gives a difference from the other"
    assert M.matched_difference(first, first)["draws_keeping_every_stratum"] == M.B.BOOTSTRAP


def test_a_stratum_one_record_barely_fills_is_left_out_and_counted():
    first, second = record((SA, 30, 2.0), (SB, 9, 50.0)), record((SA, 10, 1.0), (SB, 30, 1.0))
    got = M.matched_difference(first, second)
    assert got["strata"] == 2 and got["strata_in_support"] == 1 and got["difference"]["mean"] == 1.0
    assert got["first"] == {"samples": 39, "in_support": 30} and got["second"] == {"samples": 40, "in_support": 10}
    assert got["by_stratum"][M.stratum_name(SB)]["in_support"] is False
    assert M.matched_difference(first, second, min_n=9)["strata_in_support"] == 2
    none = M.matched_difference(record((SA, 30, 2.0)), record((SB, 30, 1.0)))
    assert none["strata_in_support"] == 0 and none["difference"] == {"mean": None, "low": None, "high": None, "draws_used": 0}


def test_the_interval_draws_the_same_years_for_both_records():
    """Each year lifts both records by the same amount. Years drawn together leave their difference at
    exactly one, and years drawn apart would not."""
    v, y, s = [], [], []
    for i, year in enumerate(YEARS):
        v, y, s = v + [float(i)] * 12, y + [year] * 12, s + [SA] * 12
    got = M.matched_difference(([x + 1.0 for x in v], y, s), (v, y, s))
    assert (got["difference"]["mean"], got["difference"]["low"], got["difference"]["high"]) == (1.0, 1.0, 1.0)
    rng = np.random.default_rng(3)
    noisy = M.matched_difference((rng.normal(1.0, 1.0, 144).tolist(), y, s), (rng.normal(0.0, 1.0, 144).tolist(), y, s))
    assert noisy["difference"]["low"] < noisy["difference"]["mean"] < noisy["difference"]["high"]


def test_the_negative_control_splits_by_track_and_counts_the_intervals_that_include_zero(monkeypatch):
    rng = np.random.default_rng(5)
    tracks = [(YEARS[t % 12], t) for t in range(48) for _ in range(6)]
    years = [t[0] for t in tracks]
    strata = [SA if t[1] % 2 else SB for t in tracks]
    values = rng.normal(0.0, 1.0, len(tracks))
    got = M.split_control(values, years, strata, tracks)
    assert got["splits"] == 20 and got["needed"] == 17 and len(got["differences"]) == 20
    assert got["intervals_including_zero"] >= 17 and got["holds"], "noise with no difference between the halves"
    assert M.split_control(values, years, strata, tracks) == got, "the same splits every time"
    seen = []

    def stub(first, second, **kw):
        seen.append((sorted(set(first[0].tolist())), sorted(set(second[0].tolist()))))
        return {"difference": {"mean": 1.0, "low": 0.5, "high": 1.5, "draws_used": 1}}
    monkeypatch.setattr(M, "matched_difference", stub)
    by_track = [float(t[1]) for t in tracks]              # every sample carries its track's number
    failed = M.split_control(by_track, years, strata, tracks)
    assert failed["intervals_including_zero"] == 0 and failed["holds"] is False
    assert all(len(a) == 24 and len(b) == 24 and not set(a) & set(b) for a, b in seen), "a track is in one half only, and the halves are equal"
    assert len({tuple(a) for a, _b in seen}) == 20, "twenty different splits"


def test_the_control_holds_at_seventeen_of_twenty_and_not_at_sixteen(monkeypatch):
    tracks = [(YEARS[t % 12], t) for t in range(8) for _ in range(3)]
    for good, holds in ((16, False), (17, True), (18, True)):
        calls = []

        def stub(first, second, **kw):
            calls.append(1)
            inside = len(calls) <= good
            return {"difference": {"mean": 0.0, "low": -0.1 if inside else 0.1, "high": 0.2, "draws_used": 1}}
        monkeypatch.setattr(M, "matched_difference", stub)
        got = M.split_control([0.0] * len(tracks), [t[0] for t in tracks], [SA] * len(tracks), tracks)
        assert (got["intervals_including_zero"], got["needed"], got["holds"]) == (good, 17, holds)


def test_each_outcome_of_the_reading_on_literal_intervals():
    def d(low, high):
        return {"mean": (low + high) / 2.0, "low": low, "high": high}
    ref = 0.1
    assert M.reading(d(0.05, 0.15), ref, False) == NOT_READABLE, "a failed negative control is not read whatever the interval"
    assert M.reading(d(-0.0001, 0.2001), ref, True) == NOT_READABLE and M.reading(d(0.3, 0.6), ref, True) == NOT_READABLE
    assert M.reading(d(0.01, 0.21), ref, True) == REMAINS, "half the width is exactly the reference, which is readable"
    assert M.reading(d(0.0245, 0.2503), 0.1129, True) == REMAINS, "0.2503 less 0.0245 is twice 0.1129 in the stored decimals"
    assert M.reading(d(0.0245, 0.2504), 0.1129, True) == NOT_READABLE
    assert M.reading(d(0.0, 0.2), ref, True) == NOT_EXCLUDED, "a lower end at zero does not lie above it"
    assert M.reading(d(-0.05, 0.1), ref, True) == NOT_EXCLUDED, "an upper end at the reference reaches it"
    assert M.reading(d(-0.05, 0.0999), ref, True) == EXCLUDED
    assert M.reading(d(-0.15, -0.05), ref, True) == EXCLUDED, "an interval below zero"
    assert M.reading({"mean": None, "low": None, "high": None}, ref, True) == NOT_READABLE
    assert M.reading(d(0.01, 0.05), None, True) == NOT_READABLE and M.reading(d(0.01, 0.05), -0.1, True) == NOT_READABLE


def test_the_records_are_compared_on_their_usable_eastern_samples_inside_the_band():
    obs, values = [], []
    for i in range(24):                                   # twelve samples of each record in each of two strata
        for rec, base in (("qtrack", 2.0), ("version_2", 1.0)):
            for lon in (22.0, 27.0):
                obs.append(dict(obs_at(YEARS[i % 12], lon=lon, lat=7.0, track_id=i, record=rec, month=7)))
                values.append(base + (1.0 if lon > 25 and rec == "qtrack" else 0.0))
    extra = [obs_at(1990, lon=10.0, lat=7.0, record="qtrack", month=7), obs_at(1990, lon=22.0, lat=18.0, record="qtrack", month=7),
             obs_at(1990, lon=22.0, lat=7.0, record="qtrack", month=7)]
    obs, values = obs + extra, np.array(values + [500.0, 500.0, np.nan])
    t = M.record_triples(obs, values)
    assert len(t["qtrack"][0]) == 48 and len(t["version_2"][0]) == 48, "another band, a latitude outside the band and a missing value are left out"
    assert t["qtrack"][3][0] == (YEARS[0], 0) and set(t["qtrack"][2]) == {(0, 0, 7), (1, 0, 7)}
    got = M.compare(obs, values)
    assert got["difference"]["mean"] == 1.5 and got["strata_in_support"] == 2
    assert M.compare(obs, values, weighting="qtrack")["difference"]["mean"] == 1.5
    assert M.compare(obs, values, with_period=True)["strata"] == 2, "every made-up year lies in the first period"
    plain = M.plain(obs, values)
    assert plain["qtrack"]["mean"] == 2.5 and plain["version_2"]["mean"] == 1.0 and plain["difference"]["mean"] == 1.5
    only = [o for o in obs if not (o["record"] == "version_2" and o["year"] > 1986)]
    kept = np.array([v for o, v in zip(obs, values) if not (o["record"] == "version_2" and o["year"] > 1986)])
    slots = M.common_slots(only, kept)
    assert slots == {K.slot_at(y, 7, 1, 0) for y in (1984, 1985, 1986)}
    assert M.record_triples(only, kept, slots=slots)["qtrack"][0].size == 12, "only the slots both records hold"


def test_the_weighting_named_for_a_record_reaches_the_estimator_as_that_record():
    obs, values = [], []
    for rec, parts in (("qtrack", ((22.0, 30, 2.0), (27.0, 10, 5.0))), ("version_2", ((22.0, 10, 1.0), (27.0, 10, 1.0)))):
        for lon, count, value in parts:
            for i in range(count):
                obs.append(obs_at(YEARS[i % 12], lon=lon, lat=7.0, track_id=i, record=rec, month=7))
                values.append(value)
    values = np.array(values)
    assert M.compare(obs, values)["difference"]["mean"] == 2.2
    assert M.compare(obs, values, weighting="qtrack")["difference"]["mean"] == 1.75
    assert M.compare(obs, values, weighting="version_2")["difference"]["mean"] == 2.5


def test_the_run_is_bound_to_the_retained_records_and_stops_when_one_differs(tmp_path, monkeypatch):
    import json
    obs = [obs_at(y, lat=10.0, track_id=k, record=rec) for rec in ("qtrack", "version_2") for k, y in enumerate((1990, 1991, 1992))]
    cat = catalog([(1990, 10.0, 27.0, "large")] * 2 + [(1991, 10.0, 33.0, "small")])
    monkeypatch.setattr(M.L, "load_observations", lambda *a, **k: (obs, {"made": "up"}))
    counts_script = M.X.digest(os.path.join(os.path.dirname(M.__file__), "fields_cloud_systems.py"))
    summary = {}
    for cls in K.CLASSES:
        counts, observed = K.profile_counts(obs, cat, YEARS, cls)
        summary[cls] = K.summarize(obs, *K.anomalies(obs, counts, observed, YEARS))
    slots = sorted(cat["observed"])
    npz = str(tmp_path / "catalog.npz")
    np.savez_compressed(npz, observed_slots=np.array(slots, np.int64), coverage=np.ones((len(slots), 200), np.float32),
                        coverage_edges=np.arange(-40.0, 60.0 + 1e-9, 0.5), coverage_lat=np.array([2.5, 17.5]))
    inside = {rec: {M.BAND: {"windows": {"west_less_east": {"mean": mean}}}} for rec, mean in (("qtrack", 0.3), ("version_2", 0.1))}
    lat = str(tmp_path / "latitudes.json")
    json.dump({"counts_script_sha256": counts_script, "by_stored_latitude": {"made-up": {"large": {"inside the band": inside}}}}, open(lat, "w"))

    def retained(doc, name):
        path = str(tmp_path / name)
        json.dump(doc, open(path, "w"))
        return path
    good = retained({"script_sha256": counts_script, "summary": summary}, "good.json")
    doc = M.run(None, None, None, [("made-up", cat, good, True)], npz, lat, str(tmp_path / "out.json"), first=1984, last=1995)
    primary = doc["by_catalog"]["made-up"]["large"]["with_coverage"]["west_less_east"]
    assert primary["reference"] == 0.2 and primary["reading"] == NOT_READABLE, "three samples a record fill no stratum"
    assert doc["by_catalog"]["made-up"]["large"]["coverage"]["qtrack"]["samples_with_both_windows_covered"] == 3
    altered = json.loads(json.dumps(summary))
    altered["large"]["qtrack"][M.BAND]["used"] += 1
    with pytest.raises(SystemExit, match="differ from the retained record"):
        M.run(None, None, None, [("made-up", cat, retained({"script_sha256": counts_script, "summary": altered}, "altered.json"), True)],
              npz, lat, str(tmp_path / "out2.json"), first=1984, last=1995)
    with pytest.raises(SystemExit, match="was not written by the present"):
        M.run(None, None, None, [("made-up", cat, retained({"script_sha256": "0" * 64, "summary": summary}, "old.json"), True)],
              npz, lat, str(tmp_path / "out3.json"), first=1984, last=1995)


def test_a_smaller_difference_over_shared_slots_does_not_say_which_record_holds_the_extra_samples():
    """In every year both records store a sample worth 0 on 1 July, and QTrack alone stores one worth 1 on
    2 July. Version 2 has no sample of its own, yet the difference is a half over every slot and nothing
    over the shared ones."""
    obs, values = [], []
    for year in YEARS:
        for rec, day, value in (("qtrack", 1, 0.0), ("version_2", 1, 0.0), ("qtrack", 2, 1.0)):
            obs.append(dict(obs_at(year, lon=22.0, lat=7.0, track_id=day, record=rec, month=7), day=day))
            values.append(value)
    values = np.array(values)
    every = M.compare(obs, values)["difference"]
    slots = M.common_slots(obs, values)
    shared = M.compare(obs, values, slots=slots)["difference"]
    assert len(slots) == len(YEARS)
    assert (every["mean"], every["low"], every["high"]) == (0.5, 0.5, 0.5) and (shared["mean"], shared["low"], shared["high"]) == (0.0, 0.0, 0.0)


def test_the_coverage_counts_say_what_the_rule_removed():
    obs = [obs_at(1990, lat=7.0, month=8), obs_at(1991, lat=7.0, track_id=8, month=8), obs_at(1991, lon=10.0, lat=7.0, track_id=9, month=8),
           obs_at(1990, lat=7.0, record="qtrack", month=8)]
    cat = catalog([])
    _counts, observed = K.profile_counts(obs, cat, YEARS, "large")
    cover = M.covered(obs, table(missing=[(1990, 30.0, 37.5)]), YEARS)
    got = M.coverage_counts(obs, observed, cover, YEARS)
    assert got["version_2"] == {"samples_observed": 2, "samples_with_both_windows_covered": 1, "year_slots_observed": 24,
                                "year_slots_with_both_windows_covered": 22}
    assert got["qtrack"]["samples_with_both_windows_covered"] == 0 and got["qtrack"]["year_slots_with_both_windows_covered"] == 11


def test_a_catalog_without_coverage_is_refused(tmp_path):
    bare = str(tmp_path / "bare.npz")
    np.savez_compressed(bare, observed_slots=np.array([1, 2], np.int64))
    with pytest.raises(SystemExit, match="holds no local coverage"):
        M.coverage_table(bare)
    short = str(tmp_path / "short.npz")
    np.savez_compressed(short, observed_slots=np.array([1, 2], np.int64), coverage=np.ones((1, 4), np.float32),
                        coverage_edges=np.arange(5.0), coverage_lat=np.array([2.5, 17.5]))
    with pytest.raises(SystemExit, match="one row for each observed slot"):
        M.coverage_table(short)
    good = str(tmp_path / "good.npz")
    np.savez_compressed(good, observed_slots=np.array([8, 16], np.int64), coverage=np.array([[1.0, 0.5, 0.0, 1.0], [1.0] * 4], np.float32),
                        coverage_edges=np.arange(5.0), coverage_lat=np.array([2.5, 17.5]))
    t = M.coverage_table(good)
    assert M.window_cover(t, 8, 1.0, 3.0) == 0.25 and M.window_cover(t, 16, 0.0, 4.0) == 1.0 and t["lat"] == [2.5, 17.5]
