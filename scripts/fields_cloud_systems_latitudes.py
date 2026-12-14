#!/usr/bin/env python3
"""Stored latitudes of the samples of fields_cloud_systems.py, and its counts split by them.

WHY. The counts of fields_cloud_systems.py are taken in a fixed latitude band, 5 to 15 N,
whatever the latitude a track position is stored at. A position stored north of that band
is counted against systems south of it. This script states how many of the samples that
concerns, for each record and each band of position, and repeats the window anomalies
separately for the samples stored south of the band, inside it, and north of it, so that
a difference between records in the counts can be set beside a difference in where their
positions are stored.

ADDED AFTER THE COUNTS WERE SEEN. The fixed band was listed as a limit beforehand, and the
size of that limit was not. Nothing here changes a count. The anomaly of each sample is
the one fields_cloud_systems.py computes, with the same controls and the same seed, and
the split only groups the samples. The script stops if its numbers over every sample
differ in any field from the retained record of the counts it is given, or if the groups
do not add up to that record's observations and samples.

WHAT IS REPORTED, for each record and band of position: how many observations there are,
the quartiles of their stored latitude, the numbers stored south of the band, inside it
and north of it, and, for each catalog, size class and latitude group, the same summary
fields_cloud_systems.py writes. The 2005 season is never opened.

    python3 scripts/fields_cloud_systems_latitudes.py --product <track product dir> \\
        --qtrack-dir <dir> --regions-dir <dir> --isccp-small <nc> --isccp-large <nc> \\
        --isccp-record <json> --catalog <npz> --catalog-record <json> --out <json>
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
import fields_storm_association as F  # noqa: E402
import season_metrics as S  # noqa: E402

GROUPS = ("south of the band", "inside the band", "north of the band")


def group_of(lat, band=C.LAT_BAND):
    """The latitude group of a stored latitude. The band's own edges count as inside."""
    if lat < band[0]:
        return GROUPS[0]
    return GROUPS[2] if lat > band[1] else GROUPS[1]


def describe(obs, band=C.LAT_BAND):
    """Counts, latitude quartiles and the numbers south of, inside and north of the latitude band, by
    record and band of position."""
    out = {}
    for rec in F.RECORDS:
        out[rec] = {}
        for name, _lo, _hi in C.POSITION_BANDS:
            lat = np.array([o["lat"] for o in obs if o["record"] == rec and o["band"] == name], dtype=float)
            if lat.size == 0:
                out[rec][name] = {"observations": 0, "latitude_quartiles": None, "south_of_band": None, "inside_band": None,
                                  "north_of_band": None}
                continue
            groups = [group_of(v, band) for v in lat]
            out[rec][name] = {"observations": int(lat.size),
                              "latitude_quartiles": [round(float(q), 2) for q in np.percentile(lat, [25, 50, 75])],
                              "south_of_band": groups.count(GROUPS[0]), "inside_band": groups.count(GROUPS[1]),
                              "north_of_band": groups.count(GROUPS[2])}
    return out


def split(obs, anom, null, control, n_controls, band=C.LAT_BAND):
    """The summary of fields_cloud_systems.py for each latitude group, from the per-sample arrays."""
    groups = np.array([group_of(o["lat"], band) for o in obs])
    out = {}
    for name in GROUPS:
        m = groups == name
        if m.any():
            out[name] = C.summarize([o for o, k in zip(obs, m) if k], anom[m], null[m], control[m], n_controls[m])
    return out


def check_against(full, by_group, retained, label):
    """Stop unless the whole summary over every sample equals the retained record of the counts,
    field for field, and the groups add up to its observations, its used samples and its
    samples with too few controls, for each record and band. Stored tracks are not added up,
    because one track can be stored in several groups."""
    if json.loads(json.dumps(full)) != retained:
        raise SystemExit(f"REFUSED: {label}: the counts recomputed here differ from the retained record")
    for rec, bands in retained.items():
        for band, e in bands.items():
            for key in ("observations", "used", "too_few_controls"):
                total = sum(groups.get(rec, {}).get(band, {}).get(key, 0) for groups in by_group.values())
                if total != e[key]:
                    raise SystemExit(f"REFUSED: {label}, {rec}, {band}: the latitude groups hold {total} for {key}, the record {e[key]}")


def load_observations(product, qtrack_dir, regions_dir, years):
    regions, region_digests = S.load_regions(regions_dir)
    obs = []
    for rec in F.RECORDS:
        for y in years:
            tracks, first_day, _link = F.load_record(rec, y, product, qtrack_dir)
            obs += C.observations(rec, y, tracks, F.cohort_ids(tracks, y, regions, first_day))
    return obs, region_digests


def run(product, qtrack_dir, regions_dir, catalogs, out_path, first=1984, last=2007):
    """catalogs: a list of (name, catalog, retained record path), in the order to report."""
    years = [y for y in range(first, last + 1) if y not in C.HELD_OUT]
    F.refuse_held_out(years)
    obs, region_digests = load_observations(product, qtrack_dir, regions_dir, years)
    by_catalog, inputs = {}, {"region_polygons": region_digests}
    for name, catalog, record_path in catalogs:
        with open(record_path) as fh:
            retained = json.load(fh)
        if retained["script_sha256"] != X.digest(os.path.join(HERE, "fields_cloud_systems.py")):
            raise SystemExit(f"REFUSED: {record_path} was not written by the present fields_cloud_systems.py")
        by_catalog[name] = {}
        for cls in C.CLASSES:
            counts, observed = C.profile_counts(obs, catalog, years, cls)
            arrays = C.anomalies(obs, counts, observed, years)
            by_group = split(obs, *arrays)
            check_against(C.summarize(obs, *arrays), by_group, retained["summary"][cls], f"{name}, {cls}")
            by_catalog[name][cls] = by_group
        inputs[name] = {"retained_record": os.path.basename(record_path), "sha256": X.digest(record_path)}
    doc = {"generated_by": "scripts/fields_cloud_systems_latitudes.py", "script_sha256": X.digest(os.path.abspath(__file__)),
           "counts_script_sha256": X.digest(os.path.join(HERE, "fields_cloud_systems.py")), "inputs": inputs,
           "rules": {"latitude_band": list(C.LAT_BAND), "latitude_groups": list(GROUPS), "band_edges": "inside",
                     "track_latitude": list(C.TRACK_LAT), "months": list(C.MONTHS), "years": years, "held_out": list(C.HELD_OUT),
                     "position_bands": [b[0] for b in C.POSITION_BANDS], "seed": C.SEED},
           "observations": len(obs), "stored_latitudes": describe(obs), "by_stored_latitude": by_catalog,
           "what_this_is": "Where the samples of the cloud-system counts are stored in latitude, and the same counts by latitude "
                           "group. Added after the counts were seen. It describes stored positions and changes no count."}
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
    ap.add_argument("--isccp-small", required=True)
    ap.add_argument("--isccp-large", required=True)
    ap.add_argument("--isccp-record", required=True)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--catalog-record", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    years = [y for y in range(1984, 2008) if y not in C.HELD_OUT]
    catalogs = [("ISCCP cloud systems", C.isccp_catalog(a.isccp_small, a.isccp_large, years), a.isccp_record),
                ("GridSat-B1 detections", C.npz_catalog(a.catalog, years), a.catalog_record)]
    doc = run(a.product, a.qtrack_dir, a.regions_dir, catalogs, a.out)
    for rec, bands in doc["stored_latitudes"].items():
        for name, e in bands.items():
            print(rec, name, e)
    for cat, classes in doc["by_stored_latitude"].items():
        for group, recs in classes["large"].items():
            for rec, bands in recs.items():
                for band, e in bands.items():
                    w = e["windows"]["west"]
                    print(f"{cat} | large | {group} | {rec} | {band}: used {e['used']}, west {w['mean']} ({w['low']} to {w['high']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
