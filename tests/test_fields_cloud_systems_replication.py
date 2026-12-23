"""The period catalogs and the replication reading of the cloud-system comparison."""
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "scripts"))
import fields_cloud_systems_replication as R  # noqa: E402

EDGES = np.arange(-40.0, 60.0 + 1e-9, 0.5)


def merged(path, images, systems, edges=EDGES):
    """images: (year, month, day, hour, cover value). systems: (year, month, day, hour, class)."""
    os.makedirs(path, exist_ok=True)
    n = len(systems)
    np.savez(os.path.join(path, "catalog_all.npz"), time_days=np.array([R.F.day(*s[:4]) for s in systems]), lat=np.full(n, 10.0),
             lon=np.arange(n, dtype=float), radius_km=np.full(n, 120.0), min_tb=np.full(n, 210.0),
             cls=np.array([s[4] for s in systems], "U5"), observed_slots=np.array([R.C.slot_at(*i[:4]) for i in images], np.int64),
             coverage=np.array([np.full(edges.size - 1, i[4]) for i in images], np.float32).reshape(len(images), edges.size - 1),
             coverage_edges=edges, coverage_lat=np.array([2.5, 17.5]))
    return path


def test_the_new_period_shares_no_season_with_the_first_and_neither_holds_2005():
    first, new, pooled = (R.years_of(*R.PERIODS[k][:2]) for k in ("first", "new", "pooled"))
    assert not set(first) & set(new) and sorted(first + new) == pooled and 2005 not in pooled
    assert (first[0], first[-1], new[0], new[-1]) == (1984, 2007, 2008, 2024) and len(new) == 17
    assert R.PERIODS["first"][2] == R.M.PERIODS
    for tag, (lo, hi, halves) in R.PERIODS.items():
        years = R.years_of(lo, hi)
        assert all(sum(a <= y <= b for a, b in halves) == 1 for y in years), tag


def test_a_period_catalog_keeps_july_to_september_of_its_years_from_both_folders_in_time_order(tmp_path):
    a = merged(str(tmp_path / "a"), [(2008, 6, 30, 18, 0.1), (2008, 7, 1, 0, 0.2), (2008, 10, 1, 0, 0.3), (2009, 8, 1, 0, 0.4), (2007, 8, 1, 0, 0.5)],
               [(2008, 6, 30, 18, "large"), (2008, 7, 1, 0, "large"), (2008, 10, 1, 0, "small"), (2009, 8, 1, 0, "small"), (2007, 8, 1, 0, "large")])
    b = merged(str(tmp_path / "b"), [(2008, 9, 30, 18, 0.6)], [(2008, 9, 30, 18, "small")])
    out = str(tmp_path / "p.npz")
    assert R.period_catalog([a, b], [2008, 2009], out) == {"systems": 3, "observed_slots": 3}
    d = np.load(out)
    assert d["time_days"].tolist() == [R.F.day(2008, 7, 1, 0), R.F.day(2008, 9, 30, 18), R.F.day(2009, 8, 1, 0)]
    assert d["cls"].tolist() == ["large", "small", "small"] and d["lon"].tolist() == [1.0, 0.0, 3.0]
    assert d["observed_slots"].tolist() == [R.C.slot_at(2008, 7, 1, 0), R.C.slot_at(2008, 9, 30, 18), R.C.slot_at(2009, 8, 1, 0)]
    assert [round(float(x), 1) for x in d["coverage"][:, 0]] == [0.2, 0.6, 0.4] and d["coverage"].shape == (3, 200)
    table = R.M.coverage_table(out)
    assert sorted(table["rows"]) == d["observed_slots"].tolist()
    # the same catalog is equal to itself, and one moved coverage value or one lost system is not
    assert R.same_catalog(out, out)
    arrays = {k: d[k] for k in d.files}
    moved = dict(arrays, coverage=arrays["coverage"][::-1])
    np.savez(str(tmp_path / "moved.npz"), **moved)
    np.savez(str(tmp_path / "short.npz"), **dict(arrays, **{k: arrays[k][:-1] for k in R.CATALOG_KEYS}))
    np.savez(str(tmp_path / "bare.npz"), **{k: v for k, v in arrays.items() if k != "coverage"})
    assert not R.same_catalog(out, str(tmp_path / "moved.npz")) and not R.same_catalog(out, str(tmp_path / "short.npz"))
    assert not R.same_catalog(out, str(tmp_path / "bare.npz"))


def test_a_period_catalog_refuses_the_held_out_season_an_unseen_year_a_doubled_image_and_unlike_columns(tmp_path):
    a = merged(str(tmp_path / "a"), [(2008, 7, 1, 0, 1.0)], [(2008, 7, 1, 0, "large")])
    with pytest.raises(SystemExit, match="held-out season"):
        R.period_catalog([a], [2004, 2005], str(tmp_path / "x.npz"))
    with pytest.raises(SystemExit, match="no observed image in July to September of 2009"):
        R.period_catalog([a], [2008, 2009], str(tmp_path / "x.npz"))
    with pytest.raises(SystemExit, match="same observed image twice"):
        R.period_catalog([a, a], [2008], str(tmp_path / "x.npz"))
    c = merged(str(tmp_path / "c"), [(2008, 7, 2, 0, 1.0)], [], edges=np.arange(-40.0, 50.0 + 1e-9, 0.5))
    with pytest.raises(SystemExit, match="different columns"):
        R.period_catalog([a, c], [2008], str(tmp_path / "x.npz"))


def primary(mean, low, high, reading="REMAINS AFTER MATCHING"):
    return {"matched": {"difference": {"mean": mean, "low": low, "high": high}}, "reading": reading}


def test_the_replication_reading_at_its_edges():
    first = primary(0.118, 0.041, 0.201)
    assert R.replication_reading(first, primary(0.10, 0.001, 0.20)) == "REPLICATED"
    assert R.replication_reading(first, primary(0.05, 0.0, 0.117, "NOT SHOWN, UNMATCHED SIZE EXCLUDED")) == "NOT REPLICATED, FIRST ESTIMATE EXCLUDED"
    assert R.replication_reading(first, primary(0.05, -0.02, 0.118, "NOT SHOWN, UNMATCHED SIZE NOT EXCLUDED")) == "UNDECIDED"
    assert R.replication_reading(first, primary(0.05, -0.02, 0.30, "NOT SHOWN, UNMATCHED SIZE NOT EXCLUDED")) == "UNDECIDED"
    assert R.replication_reading(first, primary(-0.2, -0.3, -0.1, "NOT SHOWN, UNMATCHED SIZE EXCLUDED")) == "NOT REPLICATED, FIRST ESTIMATE EXCLUDED"
    assert R.replication_reading(first, primary(0.10, 0.02, 0.20, "NOT READABLE")) == "NOT READABLE"
    assert R.replication_reading(first, primary(None, None, None, "NOT READABLE")) == "NOT READABLE"
    assert R.replication_reading(first, {"matched": {"difference": {"mean": 0.1, "low": 0.02, "high": 0.2}}}) == "NOT READABLE"


def test_a_matched_record_equals_a_retained_one_only_in_every_number():
    rules = {"years": [1984, 1985], "seed": 20261112}
    doc = {"by_catalog": {R.NAME: {"large": {"x": 0.1179}}, "ISCCP cloud systems": {"large": 1}}, "rules": rules, "observations": 12}
    kept = {"by_catalog": {R.NAME: {"large": {"x": 0.1179}}}, "rules": dict(rules), "observations": 12}
    assert R.same_as_retained(kept, doc) and R.same_as_retained(doc, kept)
    assert not R.same_as_retained(dict(kept, by_catalog={R.NAME: {"large": {"x": 0.118}}}), doc)
    assert not R.same_as_retained(dict(kept, rules=dict(rules, years=[1984])), doc)
    assert not R.same_as_retained(dict(kept, rules=dict(rules, seed=18)), doc)
    assert not R.same_as_retained(dict(kept, observations=-1), doc)
    assert not R.same_as_retained({k: v for k, v in kept.items() if k != "observations"}, doc)
    # two records that both lack the count are not called equal
    bare = {k: v for k, v in kept.items() if k != "observations"}
    assert not R.same_as_retained(bare, dict(bare))
    assert R.primary_of({"by_catalog": {R.NAME: {"large": {"with_coverage": {"west_less_east": 7}}}}}) == 7


def test_existing_records_are_never_overwritten(tmp_path):
    first, last, _h = R.PERIODS["new"]
    (tmp_path / f"latitudes_new_{first}_{last}.json").write_text("{}")
    with pytest.raises(SystemExit, match="exists"):
        R.run_period("new", "p", "q", "r", str(tmp_path / "c.npz"), str(tmp_path))


def test_a_system_at_a_time_with_no_observed_image_stops_the_period_catalog_and_a_clear_period_is_written(tmp_path):
    a = merged(str(tmp_path / "a"), [(2008, 7, 1, 0, 1.0)], [(2008, 7, 1, 0, "large"), (2008, 7, 1, 6, "large")])
    with pytest.raises(SystemExit, match="no observed image"):
        R.period_catalog([a], [2008], str(tmp_path / "x.npz"))
    clear = merged(str(tmp_path / "clear"), [(2008, 7, 1, 0, 1.0)], [])
    assert R.period_catalog([clear], [2008], str(tmp_path / "clear.npz")) == {"systems": 0, "observed_slots": 1}
    lat = merged(str(tmp_path / "lat"), [(2008, 7, 2, 0, 1.0)], [])
    d = dict(np.load(os.path.join(lat, "catalog_all.npz")))
    np.savez(os.path.join(lat, "catalog_all.npz"), **dict(d, coverage_lat=np.array([0.0, 20.0])))
    with pytest.raises(SystemExit, match="different columns"):
        R.period_catalog([clear, lat], [2008], str(tmp_path / "y.npz"))
