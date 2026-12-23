#!/usr/bin/env python3
"""The cloud-system comparison of the two records, as it stands, run on seasons it was not
made on.

Nothing about the comparison is new. The counts are those of fields_cloud_systems.py, the
split by stored latitude that of fields_cloud_systems_latitudes.py, and the matched
difference with its negative control and its reading that of
fields_cloud_systems_matched.py, each called here with other years. This script adds what
those calls need. It first requires the merged files of gridsat_cs_extended.py to hold every
scheduled image of both image sets and to agree with their coverage rows, so that a month
lost on the way cannot pass. It cuts a catalog for a period from them, it sets the two periods of strata B for the years at hand, since the
matched script names those of 1984 to 2007, and it runs the three steps in their order with
the GridSat catalog alone, because the ISCCP files end before the new seasons.

Three periods are run. FIRST is July to September of 1984 to 2007, the seasons the method
was made on. Its catalog has to equal the retained catalog in every array, and its matched
record the retained one in every number, or the run stops. NEW is 2008 to 2024, which no step of the method has seen. POOLED is 1984 to
2024. The 2005 season is never opened.

The REPLICATION READING is fixed in REPLICATION_OUTCOMES and decided by replication_reading
from the two matched records alone.

    python3 scripts/fields_cloud_systems_replication.py --product <dir> --qtrack-dir <dir> \
        --regions-dir <dir> --server <merged dir> --laptop <merged dir> --retained <matched json> \
        --retained-catalog <npz> --out-dir <dir> --periods first new pooled
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import exact_tracks as X  # noqa: E402
import gridsat_cs_extended as E  # noqa: E402
import fields_cloud_systems as C  # noqa: E402
import fields_cloud_systems_latitudes as L  # noqa: E402
import fields_cloud_systems_matched as M  # noqa: E402
import fields_storm_association as F  # noqa: E402

NAME = "GridSat-B1 detections"
PERIODS = {"first": (1984, 2007, ((1984, 1995), (1996, 2007))),
           "new": (2008, 2024, ((2008, 2015), (2016, 2024))),
           "pooled": (1984, 2024, ((1984, 2004), (2006, 2024)))}
CATALOG_KEYS = ("time_days", "lat", "lon", "radius_km", "min_tb", "cls")
REPLICATION_OUTCOMES = ("NOT READABLE", "REPLICATED", "NOT REPLICATED, FIRST ESTIMATE EXCLUDED", "UNDECIDED")


def years_of(first, last):
    return [y for y in range(first, last + 1) if y not in C.HELD_OUT]


def period_catalog(folders, years, out_path):
    """The systems, the observed slots and the local coverage of July to September of the given
    years, from the merged catalogs of several folders, in time order, written as one catalog in
    the form the comparison reads. A year with no observed slot stops it."""
    F.refuse_held_out(years)
    parts = [np.load(os.path.join(f, "catalog_all.npz"), allow_pickle=False) for f in folders]
    edges = parts[0]["coverage_edges"]
    spans = [(F.day(y, C.MONTHS[0], 1), F.day(y, C.MONTHS[-1] + 1, 1)) for y in years]
    rows = {k: [] for k in CATALOG_KEYS}
    slots, cover = [], []
    for p in parts:
        if not np.array_equal(p["coverage_edges"], edges) or not np.array_equal(p["coverage_lat"], parts[0]["coverage_lat"]):
            raise SystemExit("REFUSED: the folders keep local coverage on different columns")
        keep = np.zeros(p["time_days"].size, bool)
        keep_slot = np.zeros(p["observed_slots"].size, bool)
        for lo, hi in spans:
            keep |= (p["time_days"] >= lo) & (p["time_days"] < hi)
            keep_slot |= (p["observed_slots"] >= round(lo * 8)) & (p["observed_slots"] < round(hi * 8))
        for k in CATALOG_KEYS:
            rows[k].append(p[k][keep])
        slots.append(p["observed_slots"][keep_slot]), cover.append(p["coverage"][keep_slot])
    slots, cover = np.concatenate(slots), np.concatenate(cover)
    order = np.argsort(slots, kind="stable")
    slots, cover = slots[order], cover[order]
    if (np.diff(slots) <= 0).any():
        raise SystemExit("REFUSED: the folders hold the same observed image twice")
    for (lo, hi), y in zip(spans, years):
        if not ((slots >= round(lo * 8)) & (slots < round(hi * 8))).any():
            raise SystemExit(f"REFUSED: no observed image in July to September of {y}")
    # a folder with no system in the period gives empty arrays, left out so that the types hold
    cat = {k: np.concatenate([a for a in v if a.size] or [v[0]]) for k, v in rows.items()}
    if cat["time_days"].size and not np.isin(C.slot_of(cat["time_days"]), slots).all():
        raise SystemExit("REFUSED: a system stands at a time with no observed image")
    order = np.argsort(cat["time_days"], kind="stable")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(out_path, **{k: v[order] for k, v in cat.items()}, observed_slots=slots, coverage=cover,
                        coverage_edges=edges, coverage_lat=parts[0]["coverage_lat"])
    return {"systems": int(cat["cls"].size), "observed_slots": int(slots.size)}


def run_period(tag, product, qtrack_dir, regions_dir, catalog_path, out_dir):
    """The three steps for one period. Nothing is overwritten."""
    first, last, halves = PERIODS[tag]
    years = years_of(first, last)
    paths = {k: os.path.join(out_dir, f"{k}_{tag}_{first}_{last}.json") for k in ("counts", "latitudes", "matched")}
    for p in paths.values():
        if os.path.exists(p):
            raise SystemExit(f"REFUSED: {p} exists")
    catalog = C.npz_catalog(catalog_path, years)
    C.run(product, qtrack_dir, regions_dir, catalog, NAME, paths["counts"], first=first, last=last,
          inputs={"catalog": {"path": os.path.basename(catalog_path), "sha256": X.digest(catalog_path)}})
    L.run(product, qtrack_dir, regions_dir, [(NAME, catalog, paths["counts"])], paths["latitudes"], first=first, last=last)
    kept = M.PERIODS
    M.PERIODS = halves
    try:
        doc = M.run(product, qtrack_dir, regions_dir, [(NAME, catalog, paths["counts"], True)], catalog_path, paths["latitudes"],
                    paths["matched"], first=first, last=last)
    finally:
        M.PERIODS = kept
    return paths, doc


def same_catalog(path, retained_path):
    """Whether a period catalog equals a retained catalog in every array the comparison reads."""
    a, b = np.load(path, allow_pickle=False), np.load(retained_path, allow_pickle=False)
    return all(k in b.files and a[k].shape == b[k].shape and np.array_equal(a[k], b[k])
               for k in CATALOG_KEYS + ("observed_slots", "coverage", "coverage_edges", "coverage_lat"))


def primary_of(doc):
    return doc["by_catalog"][NAME][M.READ_CLASS]["with_coverage"]["west_less_east"]


def same_as_retained(doc, retained):
    """Whether the GridSat part of a matched record equals a retained one in every number, with
    the same rules and the same number of observations."""
    return (doc["by_catalog"][NAME] == retained["by_catalog"][NAME]
            and all(k in doc and k in retained and doc[k] == retained[k] for k in ("rules", "observations")))


def replication_reading(first_primary, new_primary):
    """The outcome fixed before the new seasons were run. The first period's matched estimate is
    the size to be found again. NOT READABLE when the new period's own reading is not readable.
    REPLICATED when it is readable and its interval lies above zero. NOT REPLICATED, FIRST
    ESTIMATE EXCLUDED when it is readable, its interval reaches zero or lies below it, and its
    upper end is below the first estimate. UNDECIDED otherwise, which is an interval that holds
    both zero and the first estimate."""
    d, estimate = new_primary["matched"]["difference"], first_primary["matched"]["difference"]["mean"]
    if new_primary.get("reading") in (None, M.OUTCOMES[0]) or d["low"] is None or estimate is None:
        return REPLICATION_OUTCOMES[0]
    if d["low"] > 0:
        return REPLICATION_OUTCOMES[1]
    return REPLICATION_OUTCOMES[2] if d["high"] < estimate else REPLICATION_OUTCOMES[3]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for flag in ("--product", "--qtrack-dir", "--regions-dir", "--server", "--laptop", "--retained", "--retained-catalog", "--out-dir"):
        ap.add_argument(flag, required=True)
    ap.add_argument("--periods", nargs="+", choices=tuple(PERIODS), required=True)
    a = ap.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    with open(a.retained) as fh:
        retained = json.load(fh)
    E.check_merged(a.server, "server"), E.check_merged(a.laptop, "laptop")
    primary = {}
    for tag in a.periods:
        first, last, _halves = PERIODS[tag]
        catalog_path = os.path.join(a.out_dir, f"catalog_{tag}_{first}_{last}.npz")
        if os.path.exists(catalog_path):
            raise SystemExit(f"REFUSED: {catalog_path} exists")
        made = period_catalog([a.server, a.laptop], years_of(first, last), catalog_path)
        if tag == "first" and not same_catalog(catalog_path, a.retained_catalog):
            raise SystemExit("REFUSED: the first period's catalog does not equal the retained catalog")
        _paths, doc = run_period(tag, a.product, a.qtrack_dir, a.regions_dir, catalog_path, a.out_dir)
        p = primary[tag] = primary_of(doc)
        d = p["matched"]["difference"]
        print(f"{tag}: {made['systems']} systems, {made['observed_slots']} observed slots, matched difference {d['mean']} "
              f"({d['low']} to {d['high']}), reading {p['reading']}", flush=True)
        if tag == "first" and not same_as_retained(doc, retained):
            raise SystemExit("REFUSED: the first period does not equal the retained matched record")
    if "first" in primary and "new" in primary:
        print(f"declared replication outcome: {replication_reading(primary['first'], primary['new'])}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
