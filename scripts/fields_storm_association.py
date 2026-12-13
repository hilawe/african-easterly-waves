#!/usr/bin/env python3
"""Storm association for two wave-track records, and the developer flag derived from it.

For every North Atlantic storm of the pinned storm-event table, and for two of its events
taken separately (the first point of depression strength or stronger, and the first point
of tropical-storm strength), every stored track of a record with an observation inside a
time window and a radius of the event point is a CANDIDATE. The search follows the rule of
storm_case_candidates.py, under its two settings (500 km and 6 h, 750 km and 24 h), run
here over every season and over two records with one rule, the version 2 ERA5 record and
the published QTrack ERA5 record. QTrack's own storm tags are not used, so that both
records are read the same way.

WHAT IS COUNTED. A storm is counted for a record when its event falls between 1 June 00
UTC and 31 October 18 UTC of its season, the span the QTrack files cover in every year,
and its season is one both records hold. The observations a candidate may be found on lie
in that same span for both records, so that version 2, which is stored for the whole year,
cannot be matched on an observation QTrack could not hold. A track's first recorded
position and its cohort membership are still taken from the whole stored track.

EQUALLY NEAR TRACKS. Both records store tracks that share positions, so several tracks can
lie at exactly the same least distance from an event. Distances are compared before any
rounding, every track at the least distance is kept as a TIED NEAREST track, and no one of
them is taken by its order in the file. Where one track has to stand for the set, the
tied track FIRST RECORDED EARLIEST does (the lowest identifier among equals), and the same
summary is given beside it for the tied track first recorded latest. Those two are
sensitivities to the choice, not bounds over every possible choice.

For each tied set the facts of its stored tracks are kept, namely where and when a track
was first recorded, how long before the event that was, and whether the track is in the
comparison cohort of the version 2 paper (Africa-origin under the archive's region rule,
first recorded in June to September between the equator and 25 N, not at the record's
first time step).

THE FLAG is derived, per event and setting, as "this stored track is a tied nearest track
of at least one storm". It is a statistic of nearness between stored positions. The time
window is two-sided, so a flagged track can be first recorded after the event. The flag
does not establish that a track developed into the storm, or where the storm's precursor
began, and a storm with no candidate is not shown to have had no wave.

No track file of the 2005 season is opened. The cohort counts of 1981 to 2010 are compared
with the counts already on record for the paper, year by year, and a difference stops the
run. Until 2026-12-02 that comparison parsed every yearly record of the paper's folder, the
2005 record among them, and used only the counts of the years asked for. A record of a year
that is not asked for is no longer opened.

    python3 scripts/fields_storm_association.py --product <track product dir> \\
        --qtrack-dir <dir> --regions-dir <dir> --storm-events <json> \\
        --paper-cohort-dir <dir of coast_crossing_YYYY_*.json> --out <json>
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import exact_tracks as X  # noqa: E402
import season_metrics as S  # noqa: E402
import storm_case_candidates as C  # noqa: E402

HELD_OUT = (2005,)
RECORDS = ("version_2", "qtrack")
EVENTS = ("first_depression_or_stronger", "first_tropical_storm")
SETTINGS = C.SETTINGS
# bands of first recorded longitude, the version 2 paper's, each closed on its western edge
LON_BANDS = (("west of 10 W", -1e9, -10.0), ("10 W to 10 E", -10.0, 10.0),
             ("10 E to 30 E", 10.0, 30.0), ("east of 30 E", 30.0, 1e9))
# where the storm's event lies, as context for how many storms could have had a wave at all
EVENT_STRATA = (("east of 40 W", -40.0, 1e9), ("40 to 70 W", -70.0, -40.0), ("west of 70 W", -1e9, -70.0))
EVENT_LAT_SPLIT = 25.0
PERIODS = {"1981 to 2010": (1981, 2010), "1981 to 2024": (1981, 2024)}


def refuse_held_out(years):
    bad = sorted(set(years) & set(HELD_OUT))
    if bad:
        raise SystemExit(f"REFUSED: the held-out season {bad} is never opened")


def day(year, month, dayofmonth, hour=0):
    return float((dt.datetime(year, month, dayofmonth, hour) - dt.datetime(1900, 1, 1)).total_seconds() / 86400.0)


def in_window(event, season):
    """The event lies in the span every QTrack file covers, 1 June 00 UTC to 31 October 18 UTC."""
    t = C.days_since_1900(event["time"])
    return day(season, 6, 1, 0) - 1e-9 <= t <= day(season, 10, 31, 18) + 1e-9


def band_of(lon, bands=LON_BANDS):
    for name, lo, hi in bands:
        if lo <= lon < hi:
            return name
    raise SystemExit(f"REFUSED: longitude {lon} is in no band")


def event_stratum(event):
    return band_of(float(event["lon"]), EVENT_STRATA) + (", south of 25 N" if float(event["lat"]) < EVENT_LAT_SPLIT else ", 25 N or north")


def load_record(record, year, product, qtrack_dir):
    """The year's stored tracks as dicts with id, time in days since 1900, lat and lon, the
    record's first time step, and what was read."""
    refuse_held_out([year])
    import qtrack_pairing_pilot as M
    if record == "version_2":
        tracks, link = C.product_tracks(product, year)
        tracks = [{"id": k, "time": np.asarray(t["time"], float), "lat": np.asarray(t["lat"], float),
                   "lon": np.asarray(t["lon"], float)} for k, t in enumerate(tracks)]
        return tracks, day(year, 1, 1), link
    path = M.strict_path(qtrack_dir, M.QTRACK_FILE, year)
    tracks, meta = M.load_qtrack(path)
    lons = np.concatenate([t["lon"] for t in tracks if t["lon"].size] or [np.zeros(0)])
    if lons.size and (lons.min() < -180.0 or lons.max() > 180.0):
        raise SystemExit(f"REFUSED: QTrack longitudes in {path} are not in -180 to 180")
    return tracks, meta["first_day"], {"path": os.path.basename(path), "sha256": X.digest(path)}


def cohort_ids(tracks, year, regions, record_first_day):
    import coast_crossing_measurement as K
    keep, _outside, _left = K.cohort(tracks, year, regions, record_first_day)
    return {t["id"] for t in keep}


def observation_span(year):
    """The span both records hold in every season, in days since 1900."""
    return day(year, 6, 1, 0), day(year, 10, 31, 18)


def search_candidates(tracks, event, cfg):
    """Every stored track with an observation inside the time window and the radius of the
    event, among observations inside the span both records hold, nearest first by unrounded
    distance and then by position in the file. The real and the moved searches both come
    through here, so they cannot differ."""
    t0 = C.days_since_1900(event["time"])
    lo, hi = observation_span(int(event["time"][:4]))
    out = []
    for i, tr in enumerate(tracks):
        near = (np.abs(tr["time"] - t0) <= cfg["window_hours"] / 24.0 + 1e-9) & (tr["time"] >= lo - 1e-9) & (tr["time"] <= hi + 1e-9)
        if not near.any():
            continue
        d = C.great_circle_km(event["lat"], event["lon"], tr["lat"][near], tr["lon"][near])
        if d.min() <= cfg["radius_km"]:
            k = int(np.argmin(d))
            idx = np.where(near)[0][k]
            out.append({"track_index": i, "distance_km_raw": float(d[k]), "distance_km": round(float(d[k]), 1),
                        "lag_hours": round(float((tr["time"][idx] - t0) * 24.0), 1)})
    out.sort(key=lambda c: (c["distance_km_raw"], c["track_index"]))
    return out


def tied_nearest(cands):
    """The candidates at exactly the least unrounded distance."""
    return [c for c in cands if c["distance_km_raw"] == cands[0]["distance_km_raw"]] if cands else []


def nearest_candidate(tracks, event, cfg, cohort):
    """The candidate count, the tied nearest tracks, and the facts of the tied track first
    recorded earliest and of the one first recorded latest."""
    cands = search_candidates(tracks, event, cfg)
    if not cands:
        return {"n_candidates": 0, "n_tied": 0, "tied_track_ids": [], "nearest": None, "nearest_latest": None}
    t0 = C.days_since_1900(event["time"])
    tied = tied_nearest(cands)

    def facts(c):
        tr = tracks[c["track_index"]]
        return {"track_id": int(tr["id"]), "distance_km": c["distance_km"], "lag_hours": c["lag_hours"],
                "first_lon": float(tr["lon"][0]), "first_lat": float(tr["lat"][0]), "first_band": band_of(float(tr["lon"][0])),
                "hours_recorded_before_event": round(float((t0 - tr["time"][0]) * 24.0), 1), "in_cohort": bool(tr["id"] in cohort)}
    members = [facts(c) for c in tied]
    earliest = min(members, key=lambda m: (-m["hours_recorded_before_event"], m["track_id"]))
    latest = max(members, key=lambda m: (-m["hours_recorded_before_event"], m["track_id"]))
    return {"n_candidates": len(cands), "n_tied": len(tied), "tied_track_ids": sorted(m["track_id"] for m in members),
            "nearest": earliest, "nearest_latest": latest}


def associate_year(year, storms, product, qtrack_dir, regions, records=RECORDS):
    """Per storm of the season and per record, the candidates of each event under each
    setting, with the cohort and its first-longitude bands for the developer shares."""
    refuse_held_out([year])
    out, cohorts, links = {}, {}, {}
    loaded = {}
    for rec in records:
        tracks, first_day, link = load_record(rec, year, product, qtrack_dir)
        ids = cohort_ids(tracks, year, regions, first_day)
        by_id = {t["id"]: t for t in tracks}
        cohorts[rec] = {int(i): band_of(float(by_id[i]["lon"][0])) for i in sorted(ids)}
        loaded[rec] = (tracks, ids)
        links[rec] = link
    for sid, e in storms.items():
        if e["season"] != year:
            continue
        row = {"name": e["name"], "season": year, "class": e["class"], "events": {}, "records": {r: {} for r in records}}
        for ev in EVENTS:
            if e[ev] is None:
                row["events"][ev] = None
                continue
            ok = in_window(e[ev], year)
            row["events"][ev] = {"time": e[ev]["time"], "lat": e[ev]["lat"], "lon": e[ev]["lon"], "in_window": ok,
                                 "stratum": event_stratum(e[ev])}
            if not ok:
                continue
            for rec in records:
                tracks, ids = loaded[rec]
                row["records"][rec][ev] = {name: nearest_candidate(tracks, e[ev], cfg, ids) for name, cfg in SETTINGS.items()}
        out[sid] = row
    return out, cohorts, links


def summarize(storms, cohorts, years, records=RECORDS):
    """Counts over the given seasons. `storms` is {sid: row}, `cohorts` is
    {year: {record: {track_id: band}}}."""
    years = set(years)
    res = {}
    for ev in EVENTS:
        for setting in SETTINGS:
            rows = [r for r in storms.values() if r["season"] in years and r["events"].get(ev) and r["events"][ev]["in_window"]]
            block = {"storms_counted": len(rows), "by_record": {}, "paired": {}, "by_event_stratum": {}}
            for rec in records:
                n = [r["records"][rec][ev][setting]["n_candidates"] for r in rows]
                got = [r["records"][rec][ev][setting] for r in rows if r["records"][rec][ev][setting]["nearest"]]
                season_of = [r["season"] for r in rows if r["records"][rec][ev][setting]["nearest"]]
                flag_sets = {"all_tied": {(y, i) for y, g in zip(season_of, got) for i in g["tied_track_ids"]},
                             "earliest_recorded_only": {(y, g["nearest"]["track_id"]) for y, g in zip(season_of, got)},
                             "latest_recorded_only": {(y, g["nearest_latest"]["track_id"]) for y, g in zip(season_of, got)}}

                def median(values):
                    v = sorted(values)
                    return None if not v else v[len(v) // 2] if len(v) % 2 else round((v[len(v) // 2 - 1] + v[len(v) // 2]) / 2.0, 1)

                def shares_for(flagged):
                    out = {}
                    for band, _lo, _hi in LON_BANDS:
                        members = [(y, i) for y in sorted(years) for i, b in cohorts.get(y, {}).get(rec, {}).items() if b == band]
                        out[band] = {"cohort_tracks": len(members), "flagged": sum(1 for m in members if m in flagged)}
                    return out

                def single(which):
                    near = [g[which] for g in got]
                    return {"first_band": {b: sum(1 for c in near if c["first_band"] == b) for b, _l, _h in LON_BANDS},
                            "in_cohort": sum(1 for c in near if c["in_cohort"]),
                            "median_hours_recorded_before_event": median(c["hours_recorded_before_event"] for c in near),
                            "first_recorded_after_event": sum(1 for c in near if c["hours_recorded_before_event"] < 0)}
                block["by_record"][rec] = {
                    "no_candidate": sum(1 for k in n if k == 0), "one_candidate": sum(1 for k in n if k == 1),
                    "several_candidates": sum(1 for k in n if k >= 2),
                    "tied_nearest": sum(1 for g in got if g["n_tied"] >= 2),
                    "nearest_earliest_recorded": single("nearest"), "nearest_latest_recorded": single("nearest_latest"),
                    "flagged_tracks": len(flag_sets["all_tied"]),
                    "cohort_flag_share_by_first_band": shares_for(flag_sets["all_tied"]),
                    "cohort_flag_share_sensitivity": {k: shares_for(v) for k, v in flag_sets.items() if k != "all_tied"}}
            if len(records) == 2:
                a, b = records
                has = [(r["records"][a][ev][setting]["n_candidates"] > 0, r["records"][b][ev][setting]["n_candidates"] > 0) for r in rows]
                block["paired"] = {"both": sum(1 for x, y in has if x and y), f"only_{a}": sum(1 for x, y in has if x and not y),
                                   f"only_{b}": sum(1 for x, y in has if y and not x), "neither": sum(1 for x, y in has if not x and not y)}
            for r in rows:
                s = block["by_event_stratum"].setdefault(r["events"][ev]["stratum"], {"storms": 0, **{rec: 0 for rec in records}})
                s["storms"] += 1
                for rec in records:
                    s[rec] += int(r["records"][rec][ev][setting]["n_candidates"] > 0)
            res[f"{ev} | {setting}"] = block
    return res


def paper_cohort_counts(directory, years):
    """{year: {record: cohort_n}} from the per-year records made for the version 2 paper, for the
    years asked for and no other. The year is taken from the file's name and a record of another
    year is not opened, so the held-out season's record is never parsed. Until 2026-12-02 every
    yearly record of the folder was parsed and the years were applied afterward."""
    refuse_held_out(years)
    wanted, out = set(years), {}
    for path in sorted(glob.glob(os.path.join(directory, "coast_crossing_[12][0-9][0-9][0-9]_*.json"))):
        year = int(os.path.basename(path).split("_")[2])
        if year not in wanted:
            continue
        d = json.load(open(path))
        if int(d["year"]) != year:
            raise SystemExit(f"REFUSED: {os.path.basename(path)} records the year {d['year']}, not the year of its name")
        out[year] = {"version_2": d["sides"]["this_record"]["cohort_n"], "qtrack": d["sides"]["qtrack"]["cohort_n"]}
    return out


def cohort_check(years, cohorts, known):
    """The cohort counts of this run against the per-year record made for the paper. Every
    season of the run that the paper covers, 1981 to 2010, must have a record and must
    agree with it, or the run stops. Returns the seasons compared and an empty list."""
    missing = sorted({y for y in years if 1981 <= y <= 2010} - set(known))
    if missing:
        raise SystemExit(f"REFUSED: no paper cohort record for seasons {missing}")
    checked, differing = [], []
    for y in years:
        if y in known:
            mine = {r: len(cohorts[y][r]) for r in RECORDS}
            checked.append(y)
            if mine != known[y]:
                differing.append({"year": y, "here": mine, "paper_record": known[y]})
    if differing or not checked:
        raise SystemExit(f"REFUSED: the cohort counts differ from the paper's record, or none could be compared: {differing[:5]}")
    return checked, differing


def run(product, qtrack_dir, regions_dir, storm_events_path, paper_cohort_dir, out_path, first=1981, last=2024):
    table = json.load(open(storm_events_path))
    regions, region_digests = S.load_regions(regions_dir)
    years = [y for y in range(first, last + 1) if y not in HELD_OUT]
    storms, cohorts, links = {}, {}, {}
    for y in years:
        rows, cohorts[y], links[y] = associate_year(y, table["table"], product, qtrack_dir, regions)
        storms.update(rows)
        print(f"{y}: {len(rows)} storms, cohort {len(cohorts[y]['version_2'])} and {len(cohorts[y]['qtrack'])}", flush=True)
    checked, differing = cohort_check(years, cohorts, paper_cohort_counts(paper_cohort_dir, years))
    doc = {"generated_by": "scripts/fields_storm_association.py", "script_sha256": X.digest(os.path.abspath(__file__)),
           "inputs": {"storm_events": {"path": os.path.basename(storm_events_path), "sha256": X.digest(storm_events_path),
                                       "ibtracs": table.get("ibtracs")},
                      "region_polygons": region_digests, "track_files": {str(y): links[y] for y in years}},
           "rules": {"events": list(EVENTS), "settings": SETTINGS, "window": "1 June 00 UTC to 31 October 18 UTC of the storm's season",
                     "held_out": list(HELD_OUT), "first_longitude_bands": [b[0] for b in LON_BANDS],
                     "event_strata": [b[0] for b in EVENT_STRATA], "event_latitude_split": EVENT_LAT_SPLIT,
                     "observation_span": "candidate observations between 1 June 00 UTC and 31 October 18 UTC, for both records",
                     "ties": "tracks at exactly the least unrounded distance are all kept, and where one stands for the set it is the one first recorded earliest, lowest identifier among equals",
                     "flag": "a stored track that is a tied nearest track of at least one storm, per event and setting"},
           "cohort_check": {"years_compared_with_the_paper_record": checked, "differing": differing},
           "seasons": years,
           "summary": {name: summarize(storms, cohorts, [y for y in years if lo <= y <= hi]) for name, (lo, hi) in PERIODS.items()},
           "cohort_sizes": {str(y): {r: len(cohorts[y][r]) for r in RECORDS} for y in years},
           "storms": storms,
           "what_this_is": "Nearness of stored tracks to best-track storm events under one rule for two records. It describes "
                           "stored positions. It does not establish development or a precursor, and it validates neither record."}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--product", required=True)
    ap.add_argument("--qtrack-dir", required=True)
    ap.add_argument("--regions-dir", required=True)
    ap.add_argument("--storm-events", required=True)
    ap.add_argument("--paper-cohort-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    doc = run(a.product, a.qtrack_dir, a.regions_dir, a.storm_events, a.paper_cohort_dir, a.out)
    for period, blocks in doc["summary"].items():
        for key, b in blocks.items():
            v, q = b["by_record"]["version_2"], b["by_record"]["qtrack"]
            n = b["storms_counted"]
            print(f"{period} | {key}: {n} storms; with a candidate, version 2 {n - v['no_candidate']} ({v['tied_nearest']} tied), "
                  f"QTrack {n - q['no_candidate']} ({q['tied_nearest']} tied); paired {b['paired']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
