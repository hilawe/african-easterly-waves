#!/usr/bin/env python3
"""How often a storm event has a candidate track by chance, for the two records of
fields_storm_association.py.

A record that stores more tracks puts a track near more storm events whether or not the
track has anything to do with the storm. In 1990 version 2 stores 1,720 tracks over its
whole tracking domain and QTrack 136, so the two shares of storms with a candidate cannot
be compared, or read at all, without a baseline.

THE BASELINE moves every storm event to the same calendar date, hour and position in a
DIFFERENT season, where the storm did not occur, and runs the same candidate search on that
season's stored tracks. The seasons are taken in order with the held-out one left out, and
each event is moved by one, two and three places along that list, wrapping at the end. The
share of moved events with a candidate is the chance rate for that record, event and
setting. It keeps each record's own number of tracks, their places and their time of year.

THE DEVELOPER FLAG HAS A CHANCE RATE TOO. A long track through the region where storms
form is a tied nearest track of some moved event more often than a short one. So the
cohort tracks that the moved events flag are counted the same way, every tied nearest
track taking the flag, by band of first recorded longitude, for each of the three moves.

An observed share above the baseline exceeds the mean under these three cyclic,
calendar-preserving moves. The comparison keeps the stored tracks and the positions and
dates of the events. It does not establish that every effect of track number, of the
conditions of a season or of the structure of an archive has been controlled, and it
validates neither record.

    python3 scripts/fields_storm_association_null.py --product <track product dir> \\
        --qtrack-dir <dir> --regions-dir <dir> --storm-events <json> --out <json>
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import exact_tracks as X  # noqa: E402
import fields_storm_association as F  # noqa: E402

SHIFTS = (1, 2, 3)


def moved(event, year):
    """The event at the same calendar date, hour and position in another season."""
    return dict(event, time=f"{year:04d}{event['time'][4:]}")


def chance_counts(storms, years, tracks_of, shifts=SHIFTS, records=F.RECORDS, cohort_of=None):
    """{event | setting: {record: {shift: {storms, with_candidate}}, by_event_stratum}} over
    the storms of `years`, each moved along the list of seasons. `tracks_of(record, year)`
    returns that season's stored tracks. With `cohort_of(record, year)`, which returns
    {track id: band of first recorded longitude} for the cohort, the cohort tracks flagged by
    the moved events are counted by band as well, for each move."""
    years = list(years)
    F.refuse_held_out(years)
    if max(shifts) >= len(years):
        raise SystemExit("REFUSED: too few seasons, a moved event would land back in its own season")
    place = {y: i for i, y in enumerate(years)}
    res = {}
    for ev in F.EVENTS:
        for setting, cfg in F.SETTINGS.items():
            block = {rec: {str(k): {"storms": 0, "with_candidate": 0} for k in shifts} for rec in records}
            strata = {}
            flagged = {rec: {k: set() for k in shifts} for rec in records}
            for row in storms.values():
                e = row[ev]
                if row["season"] not in place or e is None or not F.in_window(e, row["season"]):
                    continue
                name = F.event_stratum(e)
                s = strata.setdefault(name, {"moved_events": 0, **{rec: 0 for rec in records}})
                for k in shifts:
                    other = years[(place[row["season"]] + k) % len(years)]
                    s["moved_events"] += 1
                    for rec in records:
                        tracks = tracks_of(rec, other)
                        cands = F.search_candidates(tracks, moved(e, other), cfg)
                        hit = len(cands) > 0
                        for c in F.tied_nearest(cands):
                            flagged[rec][k].add((other, int(tracks[c["track_index"]]["id"])))
                        block[rec][str(k)]["storms"] += 1
                        block[rec][str(k)]["with_candidate"] += int(hit)
                        s[rec] += int(hit)
            for rec in records:
                block[rec]["pooled"] = {"storms": sum(block[rec][str(k)]["storms"] for k in shifts),
                                        "with_candidate": sum(block[rec][str(k)]["with_candidate"] for k in shifts)}
                if cohort_of is not None:
                    shares = {}
                    for band, _lo, _hi in F.LON_BANDS:
                        members = [(y, i) for y in years for i, b in cohort_of(rec, y).items() if b == band]
                        per_move = [sum(1 for m in members if m in flagged[rec][k]) for k in shifts]
                        shares[band] = {"cohort_tracks": len(members), "flagged_by_move": per_move,
                                        "mean_flagged": round(sum(per_move) / len(per_move), 2)}
                    block[rec]["cohort_flag_share_by_first_band"] = shares
            res[f"{ev} | {setting}"] = {"by_record": block, "by_event_stratum": strata}
    return res


def run(product, qtrack_dir, regions_dir, storm_events_path, out_path, first=1981, last=2024):
    table = json.load(open(storm_events_path))
    years = [y for y in range(first, last + 1) if y not in F.HELD_OUT]
    regions, region_digests = F.S.load_regions(regions_dir)
    cache = {}

    def loaded(record, year):
        if (record, year) not in cache:
            tracks, first_day, _link = F.load_record(record, year, product, qtrack_dir)
            by_id = {t["id"]: t for t in tracks}
            ids = F.cohort_ids(tracks, year, regions, first_day)
            cache[(record, year)] = (tracks, {int(i): F.band_of(float(by_id[i]["lon"][0])) for i in sorted(ids)})
        return cache[(record, year)]

    def tracks_of(record, year):
        return loaded(record, year)[0]

    def cohort_of(record, year):
        return loaded(record, year)[1]
    doc = {"generated_by": "scripts/fields_storm_association_null.py", "script_sha256": X.digest(os.path.abspath(__file__)),
           "association_script_sha256": X.digest(os.path.join(HERE, "fields_storm_association.py")),
           "inputs": {"storm_events": {"path": os.path.basename(storm_events_path), "sha256": X.digest(storm_events_path)},
                      "region_polygons": region_digests},
           "rules": {"shifts_in_seasons": list(SHIFTS), "seasons": years, "held_out": list(F.HELD_OUT), "settings": F.SETTINGS,
                     "moved_event": "same calendar date, hour and position, in the season that many places along the list, wrapping"},
           "chance": chance_counts(table["table"], years, tracks_of, cohort_of=cohort_of),
           "what_this_is": "The share of storm events that have a candidate track when moved to a season in which the storm did not occur."}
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
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    doc = run(a.product, a.qtrack_dir, a.regions_dir, a.storm_events, a.out)
    for key, b in doc["chance"].items():
        parts = [f"{rec} {b['by_record'][rec]['pooled']['with_candidate']} of {b['by_record'][rec]['pooled']['storms']}" for rec in F.RECORDS]
        print(f"{key}: moved events with a candidate, " + ", ".join(parts))
    return 0


if __name__ == "__main__":
    sys.exit(main())
