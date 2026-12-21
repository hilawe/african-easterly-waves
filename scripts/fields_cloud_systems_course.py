#!/usr/bin/env python3
"""The cloud-system counts of fields_cloud_systems.py between 20 and 40 E, split by the later
course of the stored track.

WHY. Over all stored positions between 20 and 40 E, version 2 shows no excess of large
cloud systems on the western side and QTrack shows one. A set of positions can lack a
relation as a whole while a part of it carries one. This script asks whether the positions
on tracks that are LATER stored farther west carry it, for both records under one rule.

THE SPLIT. For each sample, the later course of its stored track is taken from the
observations of that same track after the sample's time, over the whole stored track.

  PRIMARY      later west of 10 E: some later observation is stored west of 10 E.
  SENSITIVITY  later 15 degrees west: some later observation is stored at least 15
               degrees of longitude west of the sample's own position.

A sample is in the group LATER WEST when its criterion holds, and in the group NOT LATER
WEST otherwise. The split conditions on what a stored track does afterwards. It describes
stored tracks, and it is not a forecast of anything.

WHAT IS COMPUTED. The anomaly of every sample is the one fields_cloud_systems.py computes,
with the same controls and the same seed, and this script only groups the samples. It
stops unless its numbers over every sample equal the retained record of the counts it is
given. For each catalog, size class, record, criterion and latitude scope (positions
stored inside the count band of 5 to 15 N, and every position), it writes for each group
the WEST, EAST and WEST less EAST anomalies with intervals from resampling whole years,
the null, the difference between the two groups with an interval from the same years drawn
for both, and the same by sub-band of position, 20 to 30 E and 30 to 40 E, because a
track that is later farther west may also be stored farther west to begin with.

THE READING, fixed before the run, is made for the large class and positions inside the
count band, separately for each catalog and record, on the primary criterion. A group is READABLE when half the
width of the interval of its WEST anomaly is no more than the reference, which is QTrack's
WEST anomaly over its positions inside the band between 20 and 40 E in the same catalog,
read from the retained record of the latitude split. The outcomes are

  NOT READABLE                   the group LATER WEST is not readable
  NOT SHOWN ON LATER WEST        readable, and its interval includes zero or lies below
                                 it. The interval can still hold the reference, so this
                                 outcome does not exclude an excess of that size
  PRESENT, GROUPS DIFFER         readable, its interval lies above zero, and the interval
                                 of the difference between the groups lies above zero
  PRESENT, DIFFERENCE NOT SHOWN  readable, its interval lies above zero, and the interval
                                 of the difference does not lie above zero or cannot be
                                 taken

Where the outcome is PRESENT, GROUPS DIFFER, the difference is attributed to the later
course only if the group LATER WEST also has the larger WEST anomaly in every sub-band
that holds samples of both groups. Otherwise it is reported as not separated from where
the positions are stored.

The 2005 season is never opened. The counts describe where tracks are stored. They are not
an observation of a wave and validate neither record.

    python3 scripts/fields_cloud_systems_course.py --product <track product dir> \\
        --qtrack-dir <dir> --regions-dir <dir> --isccp-small <nc> --isccp-large <nc> \\
        --isccp-record <json> --catalog <npz> --catalog-record <json> \\
        --latitudes-record <json> --out <json>
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import exact_tracks as X  # noqa: E402
import fields_cloud_systems as C  # noqa: E402
import fields_cloud_systems_latitudes as L  # noqa: E402
import fields_gridsat_sampling as B  # noqa: E402
import fields_storm_association as F  # noqa: E402
import season_metrics as S  # noqa: E402

BAND = "20 E to 40 E"
SUB_BANDS = (("20 E to 30 E", 20.0, 30.0), ("30 E to 40 E", 30.0, 40.0))
REACH_LON = 10.0
TRAVEL = 15.0
CRITERIA = ("later west of 10 E", "later 15 degrees west")
GROUPS = ("later west", "not later west")
SCOPES = ("inside the band", "all latitudes")
READ_CLASS = "large"
OUTCOMES = ("NOT READABLE", "NOT SHOWN ON LATER WEST", "PRESENT, GROUPS DIFFER", "PRESENT, DIFFERENCE NOT SHOWN")


def later_course(track, k):
    """What the stored track does after its observation k, for each criterion."""
    after = track["time"] > track["time"][k]
    lon = track["lon"][after]
    return {CRITERIA[0]: bool((lon < REACH_LON).any()), CRITERIA[1]: bool((lon <= track["lon"][k] - TRAVEL).any())}


def with_course(record, year, tracks, cohort):
    """The samples of fields_cloud_systems.py for one record and season, each with the later
    course of its stored track. Stops on a repeated track identifier or a longitude outside
    -180 to 180, either of which would make the later course wrong."""
    by_id = {}
    for t in tracks:
        if t["id"] in by_id:
            raise SystemExit(f"REFUSED: {record} {year} holds the track identifier {t['id']} twice")
        if t["lon"].size and (t["lon"].min() < -180.0 or t["lon"].max() > 180.0):
            raise SystemExit(f"REFUSED: {record} {year} holds longitudes outside -180 to 180")
        by_id[t["id"]] = t
    out = []
    for o in C.observations(record, year, tracks, cohort):
        t = by_id[o["track_id"]]
        if float(t["lon"][o["obs"]]) != o["lon"] or float(t["time"][o["obs"]]) != o["time_days"]:
            raise SystemExit(f"REFUSED: {record} {year}: a sample does not sit at its own observation of track {o['track_id']}")
        out.append(dict(o, course=later_course(t, o["obs"])))
    return out


def sub_band(lon):
    for name, lo, hi in SUB_BANDS:
        if lo <= lon < hi:
            return name
    return None


def block(anom, null, control, years, mask):
    """The window anomalies of the samples a mask selects, laid out as fields_cloud_systems.py
    lays them out."""
    used = mask & np.isfinite(anom[:, 0])
    nulled = used & np.isfinite(null[:, 0])
    out = {"observations": int(mask.sum()), "used": int(used.sum()), "windows": {}, "null_windows": {}}
    for name, (lo, hi) in C.WINDOWS.items():
        out["windows"][name] = B.interval(C.window_sum(anom[used], lo, hi), years[used])
        out["windows"][name]["mean_control"] = round(float(np.mean(C.window_sum(control[used], lo, hi))), 4) if used.any() else None
        out["null_windows"][name] = B.interval(C.window_sum(null[nulled], lo, hi), years[nulled])
    west, east = C.WINDOWS["west"], C.WINDOWS["east"]
    out["windows"]["west_less_east"] = B.interval(C.window_sum(anom[used], *west) - C.window_sum(anom[used], *east), years[used])
    out["null_windows"]["west_less_east"] = B.interval(C.window_sum(null[nulled], *west) - C.window_sum(null[nulled], *east), years[nulled])
    return out


def difference(values_a, years_a, values_b, years_b, reps=B.BOOTSTRAP, seed=C.SEED):
    """The mean of a less the mean of b, with a 95 percent interval from resampling whole
    years, the same years drawn for both. A draw in which either has no sample is left out,
    and the number of draws used is given."""
    a, b = np.asarray(values_a, float), np.asarray(values_b, float)
    if a.size == 0 or b.size == 0:
        return {"n_a": int(a.size), "n_b": int(b.size), "mean": None, "low": None, "high": None, "draws_used": 0}
    ya, yb = np.asarray(years_a), np.asarray(years_b)
    labels = np.unique(np.concatenate([ya, yb]))
    place = {y: i for i, y in enumerate(labels.tolist())}
    ia, ib = np.array([place[y] for y in ya.tolist()]), np.array([place[y] for y in yb.tolist()])
    n = len(labels)
    sa, ca = np.bincount(ia, weights=a, minlength=n), np.bincount(ia, minlength=n).astype(float)
    sb, cb = np.bincount(ib, weights=b, minlength=n), np.bincount(ib, minlength=n).astype(float)
    draws = np.random.default_rng(seed).integers(n, size=(reps, n))
    na, nb = ca[draws].sum(axis=1), cb[draws].sum(axis=1)
    ok = (na > 0) & (nb > 0)
    d = sa[draws].sum(axis=1)[ok] / na[ok] - sb[draws].sum(axis=1)[ok] / nb[ok]
    return {"n_a": int(a.size), "n_b": int(b.size), "mean": round(float(a.mean() - b.mean()), 4),
            "low": round(float(np.percentile(d, 2.5)), 4) if d.size else None,
            "high": round(float(np.percentile(d, 97.5)), 4) if d.size else None, "draws_used": int(ok.sum())}


def readable(interval, reference):
    """Whether half the width of an interval is no more than the reference effect."""
    if interval["mean"] is None or reference is None or reference <= 0:
        return False
    return (interval["high"] - interval["low"]) / 2.0 <= reference


def reading(later_west, diff, reference):
    """The outcome fixed before the run, from the WEST anomaly of the group LATER WEST, the
    difference between the groups, and the reference effect."""
    if not readable(later_west, reference):
        return OUTCOMES[0]
    if not later_west["low"] > 0:
        return OUTCOMES[1]
    return OUTCOMES[2] if diff["low"] is not None and diff["low"] > 0 else OUTCOMES[3]


def larger_in_each_sub_band(sub_bands):
    """Whether the group LATER WEST has the larger WEST anomaly in every sub-band that holds
    samples of both groups, as point values. None when no sub-band holds both."""
    seen = []
    for groups in sub_bands.values():
        a, b = groups[GROUPS[0]]["windows"]["west"]["mean"], groups[GROUPS[1]]["windows"]["west"]["mean"]
        if a is not None and b is not None:
            seen.append(a > b)
    return all(seen) if seen else None


def quartiles(values):
    v = np.asarray(values, float)
    return [round(float(q), 2) for q in np.percentile(v, [25, 50, 75])] if v.size else None


def scope_masks(obs):
    inside = np.array([L.group_of(o["lat"]) == L.GROUPS[1] for o in obs])
    return {SCOPES[0]: inside, SCOPES[1]: np.ones(len(obs), bool)}


def describe(obs):
    """How many samples and stored tracks each group holds between 20 and 40 E, and where they
    are stored, for each record, criterion and latitude scope."""
    scopes = scope_masks(obs)
    out = {}
    for rec in F.RECORDS:
        out[rec] = {}
        for crit in CRITERIA:
            out[rec][crit] = {}
            for scope in SCOPES:
                out[rec][crit][scope] = {}
                for g, want in zip(GROUPS, (True, False)):
                    mine = [o for o, s in zip(obs, scopes[scope]) if s and o["record"] == rec and o["band"] == BAND and o["course"][crit] is want]
                    out[rec][crit][scope][g] = {"observations": len(mine), "tracks": len({(o["year"], o["track_id"]) for o in mine}),
                                                "mean_year": round(float(np.mean([o["year"] for o in mine])), 2) if mine else None,
                                                "longitude_quartiles": quartiles([o["lon"] for o in mine]),
                                                "latitude_quartiles": quartiles([o["lat"] for o in mine])}
    return out


def split(obs, anom, null, control, n_controls, reference=None):
    """For each record, criterion and latitude scope, the window anomalies of the two groups
    between 20 and 40 E, their difference, the same by sub-band, and, where a reference is
    given, the reading. Also the sub-bands over both groups together."""
    del n_controls
    years = np.array([o["year"] for o in obs])
    in_band = np.array([o["band"] == BAND for o in obs])
    subs = np.array([sub_band(o["lon"]) or "" for o in obs])
    scopes = scope_masks(obs)
    west = C.window_sum(anom, *C.WINDOWS["west"])
    contrast = west - C.window_sum(anom, *C.WINDOWS["east"])
    ok = np.isfinite(anom[:, 0])
    out = {}
    for rec in F.RECORDS:
        mine = np.array([o["record"] == rec for o in obs]) & in_band
        out[rec] = {"sub_bands": {s: {name: block(anom, null, control, years, mine & scopes[s] & (subs == name)) for name, _lo, _hi in SUB_BANDS}
                                  for s in SCOPES}}
        for crit in CRITERIA:
            later = np.array([o["course"][crit] for o in obs])
            out[rec][crit] = {}
            for s in SCOPES:
                masks = {GROUPS[0]: mine & scopes[s] & later, GROUPS[1]: mine & scopes[s] & ~later}
                entry = {"groups": {g: block(anom, null, control, years, m) for g, m in masks.items()},
                         "sub_bands": {name: {g: block(anom, null, control, years, m & (subs == name)) for g, m in masks.items()}
                                       for name, _lo, _hi in SUB_BANDS}}
                a, b = masks[GROUPS[0]] & ok, masks[GROUPS[1]] & ok
                entry["difference_west"] = difference(west[a], years[a], west[b], years[b])
                entry["difference_west_less_east"] = difference(contrast[a], years[a], contrast[b], years[b])
                if reference is not None and s == SCOPES[0]:
                    w = entry["groups"][GROUPS[0]]["windows"]["west"]
                    entry["reference"] = reference
                    entry["later_west_readable"] = readable(w, reference)
                    entry["reading"] = reading(w, entry["difference_west"], reference)
                    entry["later_west_larger_in_each_sub_band"] = larger_in_each_sub_band(entry["sub_bands"])
                out[rec][crit][s] = entry
    return out


def check_blocks(result, retained, label):
    """Stop unless, for each record, the two groups of every criterion and scope add up to the
    samples of the sub-bands, and the two groups over all latitudes add up to the retained
    record's samples between 20 and 40 E."""
    for rec in F.RECORDS:
        want = retained[rec][BAND]["used"]
        for crit in CRITERIA:
            for s in SCOPES:
                e = result[rec][crit][s]
                total = sum(e["groups"][g]["used"] for g in GROUPS)
                by_sub = sum(result[rec]["sub_bands"][s][name]["used"] for name, _lo, _hi in SUB_BANDS)
                if total != by_sub or (s == SCOPES[1] and total != want):
                    raise SystemExit(f"REFUSED: {label}, {rec}, {crit}, {s}: the groups hold {total} used samples, the sub-bands {by_sub}, "
                                     f"the retained record {want}")


def run(product, qtrack_dir, regions_dir, catalogs, latitudes_record, out_path, first=1984, last=2007):
    """catalogs: a list of (name, catalog, retained record path), in the order to report."""
    years = [y for y in range(first, last + 1) if y not in C.HELD_OUT]
    F.refuse_held_out(years)
    regions, region_digests = S.load_regions(regions_dir)
    obs = []
    for rec in F.RECORDS:
        for y in years:
            tracks, first_day, _link = F.load_record(rec, y, product, qtrack_dir)
            obs += with_course(rec, y, tracks, F.cohort_ids(tracks, y, regions, first_day))
    counts_digest = X.digest(os.path.join(HERE, "fields_cloud_systems.py"))
    with open(latitudes_record) as fh:
        lat_doc = json.load(fh)
    if lat_doc["counts_script_sha256"] != counts_digest:
        raise SystemExit(f"REFUSED: {latitudes_record} was not written beside the present fields_cloud_systems.py")
    by_catalog, inputs = {}, {"region_polygons": region_digests,
                              "latitudes_record": {"path": os.path.basename(latitudes_record), "sha256": X.digest(latitudes_record)}}
    for name, catalog, record_path in catalogs:
        with open(record_path) as fh:
            retained = json.load(fh)
        if retained["script_sha256"] != counts_digest:
            raise SystemExit(f"REFUSED: {record_path} was not written by the present fields_cloud_systems.py")
        by_catalog[name] = {}
        for cls in C.CLASSES:
            counts, observed = C.profile_counts(obs, catalog, years, cls)
            arrays = C.anomalies(obs, counts, observed, years)
            L.check_against(C.summarize(obs, *arrays), L.split(obs, *arrays), retained["summary"][cls], f"{name}, {cls}")
            reference = None
            if cls == READ_CLASS:
                reference = lat_doc["by_stored_latitude"][name][cls][L.GROUPS[1]]["qtrack"][BAND]["windows"]["west"]["mean"]
            by_catalog[name][cls] = split(obs, *arrays, reference=reference)
            check_blocks(by_catalog[name][cls], retained["summary"][cls], f"{name}, {cls}")
        inputs[name] = {"retained_record": os.path.basename(record_path), "sha256": X.digest(record_path)}
    doc = {"generated_by": "scripts/fields_cloud_systems_course.py", "script_sha256": X.digest(os.path.abspath(__file__)),
           "counts_script_sha256": counts_digest, "inputs": inputs,
           "rules": {"band": BAND, "sub_bands": [b[0] for b in SUB_BANDS], "criteria": {CRITERIA[0]: f"a later observation stored west of {REACH_LON:g} E",
                                                                                      CRITERIA[1]: f"a later observation stored at least {TRAVEL:g} degrees west of the sample"},
                     "primary_criterion": CRITERIA[0], "groups": list(GROUPS), "scopes": list(SCOPES), "read_scope": SCOPES[0],
                     "read_class": READ_CLASS, "latitude_band": list(C.LAT_BAND),
                     "readable": "half the width of the interval of the WEST anomaly is no more than the reference",
                     "reference": "QTrack's WEST anomaly over positions inside the band between 20 and 40 E, same catalog, from the latitudes record",
                     "outcomes": list(OUTCOMES),
                     "sub_band_condition": "a difference between the groups is attributed to the later course only if the group later west "
                                           "has the larger WEST anomaly in every sub-band holding samples of both groups",
                     "years": years, "held_out": list(C.HELD_OUT), "bootstrap": B.BOOTSTRAP, "seed": C.SEED,
                     "difference": "mean of the group later west less the mean of the other, the same years drawn for both"},
           "observations": len(obs), "course_counts": describe(obs), "by_catalog": by_catalog,
           "what_this_is": "The cloud-system counts between 20 and 40 E grouped by what the stored track does afterwards. It describes "
                           "stored tracks, changes no count, and validates neither record."}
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
    catalogs = [("ISCCP cloud systems", C.isccp_catalog(a.isccp_small, a.isccp_large, years), a.isccp_record),
                ("GridSat-B1 detections", C.npz_catalog(a.catalog, years), a.catalog_record)]
    doc = run(a.product, a.qtrack_dir, a.regions_dir, catalogs, a.latitudes_record, a.out)
    for cat, classes in doc["by_catalog"].items():
        for rec in F.RECORDS:
            for crit in CRITERIA:
                e = classes[READ_CLASS][rec][crit][SCOPES[0]]
                parts = [f"{g} used {e['groups'][g]['used']}, west {e['groups'][g]['windows']['west']['mean']} "
                         f"({e['groups'][g]['windows']['west']['low']} to {e['groups'][g]['windows']['west']['high']})" for g in GROUPS]
                print(f"{cat} | {rec} | {crit}: " + "; ".join(parts) + f"; reading {e['reading']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
