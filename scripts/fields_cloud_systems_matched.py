#!/usr/bin/env python3
"""The two track records compared over matched places and months between 20 and 40 E, on the
cloud-system counts of fields_cloud_systems.py, with one interval for their difference.

WHY. The counts give each record its own anomaly with its own interval. Two such intervals
are not a test of the difference between the records, and the records store their eastern
positions at different longitudes, latitudes and dates. This script compares them inside
strata of place and month that both records fill, weights the strata the same way for
both, and gives one interval for the difference by drawing the same years for both.

THE QUANTITY is WEST less EAST for the large class, the number of systems in the 7.5
degrees west of a stored position less the number in the 7.5 degrees east of it, against
the same difference at the same place, calendar date and hour in other years. A change of
a catalog that is the same on both sides of a position leaves it unchanged on average.

LOCAL COVERAGE. With the GridSat catalog a window is used only where it passes a local
coverage screen. Each window is widened by 2.5 degrees in longitude on each side, and the
mean of the catalog's half-degree column coverage between 2.5 and 17.5 N over that widened
window has to be at least four fifths. The sample's own year and every control year are
held to this, for both windows and for both quantities, and at least ten control years
have to remain. Passing the screen is not complete observation of every system. The ISCCP
files hold no coverage, so ISCCP counts stay conditional on the catalog.

THE SAMPLES are the cohort observations of fields_cloud_systems.py stored between 20 and
40 E and inside the count band of 5 to 15 N.

STRATA A are 5 degrees of longitude (four), 5 degrees of latitude (two, 15 N in the
second) and the month (three). STRATA B add two periods, 1984 to 1995 and 1996 to 2007. A
stratum is in the COMMON SUPPORT when each record has at least ten usable samples in it,
and samples outside the common support are left out and counted.

THE MATCHED DIFFERENCE is QTrack less version 2. In every stratum of the common support
the mean of each record is taken, and the differences of those means are averaged with
OVERLAP weights, n1 n2 / (n1 + n2), which are the same for both records. Two other
weightings are given beside it, by QTrack's samples and by version 2's. The interval
resamples whole years, the same years for both records, and takes the means and the
weights again in every draw.

A NEGATIVE CONTROL is run on each record alone. Its stored tracks are split at random into
two halves twenty times and the halves are compared in the same way. The interval of a
split should include zero, and the control holds when at least seventeen of the twenty do.

THE READING, fixed before the run, is made on the matched difference of the primary
setting (GridSat catalog with local coverage, strata A, overlap weights, every time slot).
The reference is the difference of the same quantity between the records before matching,
read from the retained record of the latitude split.

  NOT READABLE                           a negative control does not hold, or half the
                                         width of the interval exceeds the reference
  REMAINS AFTER MATCHING                 readable, and the interval lies above zero
  NOT SHOWN, UNMATCHED SIZE NOT EXCLUDED readable, the interval includes zero or lies
                                         below it, and its upper end reaches the reference
  NOT SHOWN, UNMATCHED SIZE EXCLUDED     readable, the interval includes zero or lies
                                         below it, and its upper end is below the reference

The readable rule limits half the width of the interval against the difference before
matching. It does not guarantee an interval above zero for a difference of that size, and
an upper end below the reference does not establish a change caused by matching. Widths
are compared in the stored decimal precision.

SENSITIVITIES, each changing one thing in the primary setting and decided by no rule: the
two other weightings, strata B, only the time slots at which both records store an eastern
sample, the GridSat catalog without the local coverage rule, the ISCCP catalog, and the
WEST anomaly in place of WEST less EAST. Restricting to shared time slots changes both
records' samples, the common support and the weights, so a smaller difference there does
not by itself say which samples produce the primary difference.

The anomaly of every sample without the coverage rule is the one fields_cloud_systems.py
computes, and the script stops unless its summary over every sample equals the retained
records it is given. The 2005 season is never opened. The counts describe where tracks are
stored. They are not an observation of a wave and validate neither record.

    python3 scripts/fields_cloud_systems_matched.py --product <track product dir> \\
        --qtrack-dir <dir> --regions-dir <dir> --isccp-small <nc> --isccp-large <nc> \\
        --isccp-record <json> --catalog <npz with coverage> --catalog-record <json> \\
        --latitudes-record <json> --out <json>
"""
import argparse
import json
import os
import sys
from decimal import Decimal

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import exact_tracks as X  # noqa: E402
import fields_cloud_systems as C  # noqa: E402
import fields_cloud_systems_course as P  # noqa: E402
import fields_cloud_systems_latitudes as L  # noqa: E402
import fields_gridsat_sampling as B  # noqa: E402
import fields_storm_association as F  # noqa: E402

BAND = "20 E to 40 E"
LON_EDGES = (20.0, 25.0, 30.0, 35.0, 40.0)
LAT_SPLIT = 10.0
PERIODS = ((1984, 1995), (1996, 2007))
MIN_PER_STRATUM = 10
MIN_COVER = 0.8
MARGIN = 2.5
WEIGHTINGS = ("overlap", "qtrack", "version_2")
SPLITS, SPLITS_NEEDED = 20, 17
FIRST, SECOND = "qtrack", "version_2"
READ_CLASS = "large"
QUANTITIES = ("west_less_east", "west")
OUTCOMES = ("NOT READABLE", "REMAINS AFTER MATCHING", "NOT SHOWN, UNMATCHED SIZE NOT EXCLUDED", "NOT SHOWN, UNMATCHED SIZE EXCLUDED")


# ---------------- local coverage
def coverage_table(path):
    """The local coverage of a GridSat catalog: the column edges and one row for each observed slot."""
    d = np.load(path, allow_pickle=False)
    if "coverage" not in d.files:
        raise SystemExit(f"REFUSED: {path} holds no local coverage")
    cover, slots = d["coverage"], d["observed_slots"]
    if cover.shape != (slots.size, d["coverage_edges"].size - 1):
        raise SystemExit(f"REFUSED: the coverage of {path} does not have one row for each observed slot")
    edges = np.asarray(d["coverage_edges"], float)
    return {"edges": edges, "centers": 0.5 * (edges[:-1] + edges[1:]), "rows": {int(s): i for i, s in enumerate(slots.tolist())},
            "cover": np.asarray(cover, float), "lat": [float(x) for x in d["coverage_lat"]]}


def window_cover(table, slot, lo, hi):
    """The mean coverage of the half-degree columns whose centers lie in [lo, hi) at one slot. NaN
    when the slot is not in the catalog, when the window reaches past the columns, or when a column
    in it holds no pixel."""
    row = table["rows"].get(int(slot))
    edges = table["edges"]
    if row is None or lo < edges[0] or hi > edges[-1]:
        return float("nan")
    inside = (table["centers"] >= lo) & (table["centers"] < hi)
    return float(np.mean(table["cover"][row][inside])) if inside.any() else float("nan")


def covered(obs, table, years):
    """west[n, years] and east[n, years], whether the widened WEST and EAST windows of each sample
    were seen at the sample's calendar date and hour in each year. Only the eastern samples inside
    the count band are looked up, and every other sample is left as not seen."""
    west, east = np.zeros((len(obs), len(years)), bool), np.zeros((len(obs), len(years)), bool)
    (wl, wh), (el, eh) = C.WINDOWS["west"], C.WINDOWS["east"]
    for i, o in enumerate(obs):
        if o["band"] != BAND or stratum_of(o) is None:
            continue
        for j, y in enumerate(years):
            slot = C.slot_at(y, o["month"], o["day"], o["hour"])
            w = window_cover(table, slot, o["lon"] + wl - MARGIN, o["lon"] + wh + MARGIN)
            e = window_cover(table, slot, o["lon"] + el - MARGIN, o["lon"] + eh + MARGIN)
            west[i, j], east[i, j] = w >= MIN_COVER, e >= MIN_COVER
    return west, east


# ---------------- anomalies of a window
def window_counts(counts, lo, hi):
    """counts[n, years, bins] summed over the bins inside [lo, hi), as numbers[n, years]."""
    centers = 0.5 * (C.EDGES[:-1] + C.EDGES[1:])
    return counts[:, :, (centers > lo) & (centers < hi)].sum(axis=2).astype(float)


def anomaly(values, ok, own):
    """The sample's value less the mean of the other years that are ok. NaN unless the sample's own
    year is ok and at least the minimum number of other years are. Also the number of those years."""
    rows = np.arange(values.shape[0])
    others = ok.copy()
    others[rows, own] = False
    k = others.sum(axis=1)
    mean = (values * others).sum(axis=1) / np.maximum(k, 1)
    out = values[rows, own] - mean
    out[(k < C.MIN_CONTROLS) | ~ok[rows, own]] = np.nan
    return out, k


def sample_values(obs, counts, observed, years, cover=None):
    """For each sample the WEST anomaly and the WEST less EAST anomaly, with the local coverage rule
    when a coverage pair (west, east) is given. Both quantities are held to both windows, so that
    they are taken over the same samples and the same control years."""
    own = np.array([years.index(o["year"]) for o in obs])
    west, east = window_counts(counts, *C.WINDOWS["west"]), window_counts(counts, *C.WINDOWS["east"])
    ok_both = observed if cover is None else observed & cover[0] & cover[1]
    a_west, k_west = anomaly(west, ok_both, own)
    a_diff, k_diff = anomaly(west - east, ok_both, own)
    return {"west": a_west, "west_less_east": a_diff, "controls_west": k_west, "controls_west_less_east": k_diff}


# ---------------- strata
def stratum_of(o, with_period=False):
    """(longitude bin, latitude bin, month) of a sample, with its period when asked. None outside."""
    lon, lat = o["lon"], o["lat"]
    if not (LON_EDGES[0] <= lon < LON_EDGES[-1]) or not (C.LAT_BAND[0] <= lat <= C.LAT_BAND[1]) or o["month"] not in C.MONTHS:
        return None
    key = (int(np.searchsorted(LON_EDGES, lon, side="right") - 1), 0 if lat < LAT_SPLIT else 1, int(o["month"]))
    if not with_period:
        return key
    for k, (a, b) in enumerate(PERIODS):
        if a <= o["year"] <= b:
            return key + (k,)
    return None


def stratum_name(key):
    lon = f"{LON_EDGES[key[0]]:g} to {LON_EDGES[key[0] + 1]:g} E"
    lat = f"{C.LAT_BAND[0]:g} to {LAT_SPLIT:g} N" if key[1] == 0 else f"{LAT_SPLIT:g} to {C.LAT_BAND[1]:g} N"
    name = f"{lon}, {lat}, month {key[2]}"
    return name if len(key) == 3 else f"{name}, {PERIODS[key[3]][0]} to {PERIODS[key[3]][1]}"


# ---------------- the matched difference
def matched_difference(first, second, weighting="overlap", min_n=MIN_PER_STRATUM, reps=B.BOOTSTRAP, seed=C.SEED):
    """The first record less the second over the strata both fill. Each record is a triple of values,
    years and stratum keys of its usable samples. Returns the difference with its interval from
    resampling whole years, the same years for both, the standardized mean of each record, the
    strata, and what was left out."""
    if weighting not in ("overlap", "first", "second"):
        raise SystemExit(f"REFUSED: no weighting called {weighting}")
    (va, ya, sa), (vb, yb, sb) = [(np.asarray(v, float), np.asarray(y), list(s)) for v, y, s in (first, second)]
    keys = sorted(set(sa) | set(sb))
    na = {k: sum(1 for s in sa if s == k) for k in keys}
    nb = {k: sum(1 for s in sb if s == k) for k in keys}
    support = [k for k in keys if na[k] >= min_n and nb[k] >= min_n]
    place = {k: i for i, k in enumerate(support)}
    table = {stratum_name(k): {"first": na[k], "second": nb[k], "in_support": k in place,
                               "mean_first": round(float(np.mean(va[[s == k for s in sa]])), 4) if na[k] else None,
                               "mean_second": round(float(np.mean(vb[[s == k for s in sb]])), 4) if nb[k] else None} for k in keys}
    out = {"weighting": weighting, "strata": len(keys), "strata_in_support": len(support), "min_per_stratum": min_n,
           "first": {"samples": int(va.size), "in_support": sum(na[k] for k in support)},
           "second": {"samples": int(vb.size), "in_support": sum(nb[k] for k in support)}, "by_stratum": table,
           "difference": {"mean": None, "low": None, "high": None, "draws_used": 0}, "mean_first": None, "mean_second": None,
           "draws_keeping_every_stratum": 0}
    if not support:
        return out
    years = sorted(set(ya.tolist()) | set(yb.tolist()))
    yi = {y: i for i, y in enumerate(years)}

    def sums(v, y, s):
        total, count = np.zeros((len(years), len(support))), np.zeros((len(years), len(support)))
        for value, year, key in zip(v.tolist(), y.tolist(), s):
            if key in place:
                total[yi[year], place[key]] += value
                count[yi[year], place[key]] += 1.0
        return total, count
    (ta, ca), (tb, cb) = sums(va, ya, sa), sums(vb, yb, sb)

    def estimate(ta, ca, tb, cb):
        """Over the last axis of strata. Returns the difference and the two standardized means. A
        stratum that a draw leaves empty for either record gets no weight in that draw."""
        both = (ca > 0) & (cb > 0)
        w = {"overlap": ca * cb / np.maximum(ca + cb, 1.0), "first": ca, "second": cb}[weighting] * both
        total = w.sum(axis=-1)
        ma, mb = ta / np.maximum(ca, 1.0), tb / np.maximum(cb, 1.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            return (w * (ma - mb)).sum(axis=-1) / total, (w * ma).sum(axis=-1) / total, (w * mb).sum(axis=-1) / total
    d, ma, mb = estimate(ta.sum(axis=0), ca.sum(axis=0), tb.sum(axis=0), cb.sum(axis=0))
    draws = np.random.default_rng(seed).integers(len(years), size=(reps, len(years)))
    da, db = ca[draws].sum(axis=1), cb[draws].sum(axis=1)
    dd, _ma, _mb = estimate(ta[draws].sum(axis=1), da, tb[draws].sum(axis=1), db)
    out["draws_keeping_every_stratum"] = int(((da > 0) & (db > 0)).all(axis=1).sum())
    dd = dd[np.isfinite(dd)]
    out["difference"] = {"mean": round(float(d), 4), "low": round(float(np.percentile(dd, 2.5)), 4) if dd.size else None,
                         "high": round(float(np.percentile(dd, 97.5)), 4) if dd.size else None, "draws_used": int(dd.size)}
    out["mean_first"], out["mean_second"] = round(float(ma), 4), round(float(mb), 4)
    return out


def split_control(values, years, strata, tracks, splits=SPLITS, seed=C.SEED, **kw):
    """The record compared with itself. Its stored tracks are split at random into two halves,
    every sample following its track, and the halves are compared as two records are. Returns
    how many of the intervals include zero, with each difference."""
    values, years = np.asarray(values, float), np.asarray(years)
    names = sorted(set(tracks))
    runs = []
    for k in range(splits):
        order = np.random.default_rng(seed + 1 + k).permutation(len(names))
        half = {names[i] for i in order[: len(names) // 2]}
        m = np.array([t in half for t in tracks])
        d = matched_difference((values[m], years[m], [s for s, x in zip(strata, m) if x]),
                               (values[~m], years[~m], [s for s, x in zip(strata, m) if not x]), seed=seed, **kw)["difference"]
        runs.append(d)
    holds = [d["low"] is not None and d["low"] <= 0.0 <= d["high"] for d in runs]
    return {"splits": splits, "intervals_including_zero": int(sum(holds)), "needed": SPLITS_NEEDED,
            "holds": bool(sum(holds) >= SPLITS_NEEDED), "differences": runs}


def reading(diff, reference, controls_hold):
    """The outcome fixed before the run, from the interval of the matched difference, the difference
    before matching, and whether both negative controls hold. The width is compared in the stored
    decimal precision, so that half a width equal to the reference is readable."""
    if diff["low"] is None or reference is None or reference <= 0 or not controls_hold:
        return OUTCOMES[0]
    if Decimal(str(diff["high"])) - Decimal(str(diff["low"])) > 2 * Decimal(str(reference)):
        return OUTCOMES[0]
    if diff["low"] > 0:
        return OUTCOMES[1]
    return OUTCOMES[2] if diff["high"] >= reference else OUTCOMES[3]


# ---------------- putting it together
def record_triples(obs, values, with_period=False, slots=None):
    """For each record the usable eastern samples inside the count band as values, years, strata
    and track names, kept to the time slots given when a set is given."""
    out = {}
    for rec in (FIRST, SECOND):
        rows = [i for i, o in enumerate(obs) if o["record"] == rec and o["band"] == BAND and np.isfinite(values[i])
                and stratum_of(o, with_period) is not None and (slots is None or C.slot_at(o["year"], o["month"], o["day"], o["hour"]) in slots)]
        out[rec] = (values[rows], np.array([obs[i]["year"] for i in rows]), [stratum_of(obs[i], with_period) for i in rows],
                    [(obs[i]["year"], obs[i]["track_id"]) for i in rows])
    return out


def common_slots(obs, values):
    """The time slots at which both records store a usable eastern sample inside the count band."""
    seen = {rec: set() for rec in (FIRST, SECOND)}
    for i, o in enumerate(obs):
        if o["band"] == BAND and np.isfinite(values[i]) and stratum_of(o) is not None:
            seen[o["record"]].add(C.slot_at(o["year"], o["month"], o["day"], o["hour"]))
    return seen[FIRST] & seen[SECOND]


def compare(obs, values, weighting="overlap", with_period=False, slots=None):
    t = record_triples(obs, values, with_period, slots)
    w = {"overlap": "overlap", FIRST: "first", SECOND: "second"}[weighting]
    return matched_difference(t[FIRST][:3], t[SECOND][:3], weighting=w)


def plain(obs, values):
    """Each record's mean with its own interval, and the difference before matching with an interval
    from the same years drawn for both."""
    t = record_triples(obs, values)
    return {FIRST: B.interval(t[FIRST][0], t[FIRST][1]), SECOND: B.interval(t[SECOND][0], t[SECOND][1]),
            "difference": P.difference(t[FIRST][0], t[FIRST][1], t[SECOND][0], t[SECOND][1])}


def coverage_counts(obs, observed, cover, years):
    """How many eastern samples inside the count band, and how many of their control years, the local
    coverage rule removes for the two windows together."""
    own = np.array([years.index(o["year"]) for o in obs])
    rows = np.array([o["band"] == BAND and stratum_of(o) is not None for o in obs])
    ok = observed & cover[0] & cover[1]
    r = np.arange(len(obs))
    out = {}
    for rec in (FIRST, SECOND):
        m = rows & np.array([o["record"] == rec for o in obs])
        seen, kept = observed[m], ok[m]
        own_seen, own_kept = observed[r, own][m], ok[r, own][m]
        out[rec] = {"samples_observed": int(own_seen.sum()), "samples_with_both_windows_covered": int(own_kept.sum()),
                    "year_slots_observed": int(seen.sum()), "year_slots_with_both_windows_covered": int(kept.sum())}
    return out


def run(product, qtrack_dir, regions_dir, catalogs, coverage_path, latitudes_record, out_path, first=1984, last=2007):
    """catalogs: a list of (name, catalog, retained record path, has coverage), in the order to report."""
    years = [y for y in range(first, last + 1) if y not in C.HELD_OUT]
    F.refuse_held_out(years)
    obs, region_digests = L.load_observations(product, qtrack_dir, regions_dir, years)
    counts_digest = X.digest(os.path.join(HERE, "fields_cloud_systems.py"))
    with open(latitudes_record) as fh:
        lat_doc = json.load(fh)
    if lat_doc["counts_script_sha256"] != counts_digest:
        raise SystemExit(f"REFUSED: {latitudes_record} was not written beside the present fields_cloud_systems.py")
    inputs = {"region_polygons": region_digests,
              "latitudes_record": {"path": os.path.basename(latitudes_record), "sha256": X.digest(latitudes_record)}}
    by_catalog = {}
    for name, catalog, record_path, has_cover in catalogs:
        with open(record_path) as fh:
            retained = json.load(fh)
        if retained["script_sha256"] != counts_digest:
            raise SystemExit(f"REFUSED: {record_path} was not written by the present fields_cloud_systems.py")
        table = coverage_table(coverage_path) if has_cover else None
        cover = covered(obs, table, years) if has_cover else None
        by_catalog[name] = {}
        for cls in C.CLASSES:
            counts, observed = C.profile_counts(obs, catalog, years, cls)
            arrays = C.anomalies(obs, counts, observed, years)
            L.check_against(C.summarize(obs, *arrays), L.split(obs, *arrays), retained["summary"][cls], f"{name}, {cls}")
            counted = sample_values(obs, counts, observed, years)
            for q, (lo, hi) in (("west", C.WINDOWS["west"]),):
                if not np.allclose(counted[q], C.window_sum(arrays[0], lo, hi), equal_nan=True, atol=1e-9):
                    raise SystemExit(f"REFUSED: {name}, {cls}: the window anomaly taken here differs from the one of the counts")
            both = C.window_sum(arrays[0], *C.WINDOWS["west"]) - C.window_sum(arrays[0], *C.WINDOWS["east"])
            if not np.allclose(counted["west_less_east"], both, equal_nan=True, atol=1e-9):
                raise SystemExit(f"REFUSED: {name}, {cls}: WEST less EAST taken here differs from the one of the counts")
            entry = {"as_counted": {q: {"plain": plain(obs, counted[q]), "matched": compare(obs, counted[q])} for q in QUANTITIES}}
            if has_cover:
                kept = sample_values(obs, counts, observed, years, cover)
                slots = common_slots(obs, kept["west_less_east"])
                entry["coverage"] = coverage_counts(obs, observed, cover, years)
                entry["with_coverage"] = {q: {"plain": plain(obs, kept[q]), "matched": compare(obs, kept[q])} for q in QUANTITIES}
                primary = entry["with_coverage"]["west_less_east"]
                primary["sensitivities"] = {
                    "weights of qtrack": compare(obs, kept["west_less_east"], weighting=FIRST),
                    "weights of version 2": compare(obs, kept["west_less_east"], weighting=SECOND),
                    "strata with period": compare(obs, kept["west_less_east"], with_period=True),
                    "common time slots": dict(compare(obs, kept["west_less_east"], slots=slots), slots=len(slots))}
                triples = record_triples(obs, kept["west_less_east"])
                primary["negative_controls"] = {rec: split_control(triples[rec][0], triples[rec][1], triples[rec][2], triples[rec][3])
                                                for rec in (FIRST, SECOND)}
                if cls == READ_CLASS:
                    w = lat_doc["by_stored_latitude"][name][cls][L.GROUPS[1]]
                    reference = round(w[FIRST][BAND]["windows"]["west_less_east"]["mean"] - w[SECOND][BAND]["windows"]["west_less_east"]["mean"], 4)
                    holds = all(c["holds"] for c in primary["negative_controls"].values())
                    primary["reference"], primary["negative_controls_hold"] = reference, holds
                    primary["reading"] = reading(primary["matched"]["difference"], reference, holds)
            by_catalog[name][cls] = entry
        inputs[name] = {"retained_record": os.path.basename(record_path), "sha256": X.digest(record_path)}
    inputs["coverage_catalog"] = {"path": os.path.basename(coverage_path), "sha256": X.digest(coverage_path)}
    doc = {"generated_by": "scripts/fields_cloud_systems_matched.py", "script_sha256": X.digest(os.path.abspath(__file__)),
           "counts_script_sha256": counts_digest, "inputs": inputs,
           "rules": {"band": BAND, "scope": "positions stored inside the count band", "latitude_band": list(C.LAT_BAND),
                     "difference": f"{FIRST} less {SECOND}", "strata_a": {"longitude_edges": list(LON_EDGES), "latitude_split": LAT_SPLIT, "months": list(C.MONTHS)},
                     "strata_b_periods": [list(p) for p in PERIODS], "min_per_stratum": MIN_PER_STRATUM, "weightings": list(WEIGHTINGS),
                     "primary": {"catalog": "GridSat-B1 detections", "class": READ_CLASS, "quantity": "west_less_east", "coverage": True,
                                 "strata": "a", "weighting": "overlap", "slots": "every time slot"},
                     "coverage": {"min_cover": MIN_COVER, "margin_degrees": MARGIN, "applies_to": "the sample's own year and every control year, both windows"},
                     "negative_control": {"splits": SPLITS, "needed": SPLITS_NEEDED, "by": "stored track"},
                     "reference": "the difference between the records before matching, WEST less EAST, inside the band, from the latitudes record",
                     "outcomes": list(OUTCOMES), "years": years, "held_out": list(C.HELD_OUT), "bootstrap": B.BOOTSTRAP, "seed": C.SEED},
           "observations": len(obs), "by_catalog": by_catalog,
           "what_this_is": "The two records compared over strata of place and month that both fill, on the cloud-system counts between 20 "
                           "and 40 E. It describes stored positions and validates neither record."}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for flag in ("--product", "--qtrack-dir", "--regions-dir", "--isccp-small", "--isccp-large", "--isccp-record", "--catalog",
                 "--catalog-record", "--latitudes-record", "--out"):
        ap.add_argument(flag, required=True)
    a = ap.parse_args(argv)
    if os.path.exists(a.out):
        raise SystemExit(f"REFUSED: {a.out} exists")
    years = [y for y in range(1984, 2008) if y not in C.HELD_OUT]
    catalogs = [("GridSat-B1 detections", C.npz_catalog(a.catalog, years), a.catalog_record, True),
                ("ISCCP cloud systems", C.isccp_catalog(a.isccp_small, a.isccp_large, years), a.isccp_record, False)]
    doc = run(a.product, a.qtrack_dir, a.regions_dir, catalogs, a.catalog, a.latitudes_record, a.out)
    e = doc["by_catalog"]["GridSat-B1 detections"][READ_CLASS]["with_coverage"]["west_less_east"]
    d = e["matched"]["difference"]
    print(f"primary: matched difference {d['mean']} ({d['low']} to {d['high']}), reference {e['reference']}, "
          f"negative controls {[c['intervals_including_zero'] for c in e['negative_controls'].values()]} of {SPLITS}, reading {e['reading']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
