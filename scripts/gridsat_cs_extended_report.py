#!/usr/bin/env python3
"""The tables of the extended cloud-system catalog, from the merged files of
gridsat_cs_extended.py for the two image sets, and the two comparisons that stand beside it.

The two sets share no month, so they are joined in time order and every table is over both.
A year's row gives the scheduled images, those present as files, those that passed the
observed rule, the mean valid share of the sector over the present images, the mean valid
share of the count band in three bands of longitude, and the systems of each class with the
large class also per observed image. Shares by hour and by month are given from a named
first year, because the first years have little coverage east of the prime meridian.

Two comparisons are reported and neither is a comparison of the two image sets, which have
no file in common. REPRODUCTION holds the laptop set's catalog against an earlier catalog of
the same images. MACHINES holds the monthly files of one year made on a second machine
against those made on the first, from the same images.

    python3 scripts/gridsat_cs_extended_report.py --server <dir> --laptop <dir> --json <out.json> \
        [--earlier <npz>] [--second-machine <dir> --year 1990]
"""
import argparse
import datetime as dt
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

EPOCH = dt.datetime(1900, 1, 1)
BANDS = (("20W_0", -20.0, 0.0), ("0_20E", 0.0, 20.0), ("20E_40E", 20.0, 40.0))
COVERAGE_KEYS = ("slot", "present", "share_image", "share_sector", "observed", "columns")
CATALOG_KEYS = ("time_days", "lat", "lon", "radius_km", "min_tb", "cls")
BAND_SEEN = 0.8
HELD_OUT = (2005,)


def joined(folders):
    """Coverage rows and systems of several merged folders in time order. Two folders that
    hold the same scheduled image are refused."""
    cov = {k: np.concatenate([np.load(os.path.join(f, "coverage_all.npz"))[k] for f in folders]) for k in COVERAGE_KEYS}
    order = np.argsort(cov["slot"], kind="stable")
    cov = {k: v[order] for k, v in cov.items()}
    if (np.diff(cov["slot"]) <= 0).any():
        raise SystemExit("REFUSED: the folders hold the same scheduled image twice")
    tables = [np.load(os.path.join(f, "coverage_all.npz")) for f in folders]
    edges = tables[0]["coverage_edges"]
    if not all(np.array_equal(t["coverage_edges"], edges) and np.array_equal(t["coverage_lat"], tables[0]["coverage_lat"]) for t in tables):
        raise SystemExit("REFUSED: the folders keep local coverage on different columns or latitudes")
    cat = {k: np.concatenate([np.load(os.path.join(f, "catalog_all.npz"))[k] for f in folders]) for k in CATALOG_KEYS}
    return cov, cat, edges


def when_of(slots):
    return [EPOCH + dt.timedelta(hours=3 * int(s)) for s in slots]


def band_shares(cov, edges):
    """The mean valid share of each band of longitude, one value per scheduled image, NaN
    where the file is not there."""
    centers = 0.5 * (edges[:-1] + edges[1:])
    out = {}
    for name, west, east in BANDS:
        cols = cov["columns"][:, (centers > west) & (centers < east)]
        share = np.full(cols.shape[0], np.nan)
        share[cov["present"]] = np.nanmean(cols[cov["present"]], axis=1)
        out[name] = share
    return out


def by_year(cov, cat, edges):
    when = when_of(cov["slot"])
    year = np.array([w.year for w in when])
    cat_year = np.array([(EPOCH + dt.timedelta(days=float(t))).year for t in cat["time_days"]], int)
    bands = band_shares(cov, edges)
    rows = []
    for y in sorted(set(year.tolist())):
        k = year == y
        there, seen = k & cov["present"], k & cov["observed"]
        small, large = int(((cat_year == y) & (cat["cls"] == "small")).sum()), int(((cat_year == y) & (cat["cls"] == "large")).sum())
        row = {"year": y, "scheduled": int(k.sum()), "present": int(there.sum()), "observed": int(seen.sum()),
               "observed_share": round(float(seen.sum() / k.sum()), 4),
               "mean_share_sector": round(float(cov["share_sector"][there].mean()), 4) if there.any() else None}
        for name, _w, _e in BANDS:
            row["band_" + name] = round(float(bands[name][there].mean()), 4) if there.any() else None
            row["band_seen_" + name] = round(float((np.nan_to_num(bands[name][k], nan=0.0) >= BAND_SEEN).sum() / k.sum()), 4)
        row.update({"small": small, "large": large, "large_per_observed": round(large / int(seen.sum()), 2) if seen.any() else None})
        rows.append(row)
    return rows


def shares_from(cov, first_year):
    """The observed share of the scheduled images by hour and by month, from a first year."""
    when = when_of(cov["slot"])
    keep = np.array([w.year >= first_year for w in when])
    hour, month = np.array([w.hour for w in when]), np.array([w.month for w in when])
    return {"first_year": first_year,
            "by_hour": {int(h): [int((keep & (hour == h)).sum()), round(float(cov["observed"][keep & (hour == h)].mean()), 4)] for h in sorted(set(hour[keep].tolist()))},
            "by_month": {int(m): [int((keep & (month == m)).sum()), round(float(cov["observed"][keep & (month == m)].mean()), 4)] for m in sorted(set(month[keep].tolist()))}}


def differences(a, b):
    """How two arrays differ: None when equal in every entry, else the count of entries that
    differ and, for numbers, the largest absolute difference among entries that are numbers on
    both sides, None when there is no such entry. Shapes that differ are named."""
    if a.shape != b.shape:
        return {"shape": [list(a.shape), list(b.shape)]}
    if a.dtype.kind in "US" or b.dtype.kind in "US":
        n = int((a != b).sum())
        return {"differ": n} if n else None
    same = (a == b) | (np.isnan(a.astype(float)) & np.isnan(b.astype(float)))
    if same.all():
        return None
    both = ~same & np.isfinite(a.astype(float)) & np.isfinite(b.astype(float))
    largest = float(np.max(np.abs(a[both].astype(float) - b[both].astype(float)))) if both.any() else None
    return {"differ": int((~same).sum()), "largest": largest}


def compared(a, b, keys):
    """Per key, None for equal or the differences. A key one side lacks is named as absent."""
    return {k: (differences(a[k], b[k]) if k in a.files and k in b.files else "absent") for k in keys}


def machines(first, second, year):
    """The monthly files of one year on two machines, every array of every file. The held-out
    season is refused before any file is opened, and so are two folders that do not hold the
    same monthly files of that year."""
    if year in HELD_OUT:
        raise SystemExit(f"REFUSED: the held-out season {year} is never opened")
    names, there = (sorted(os.path.basename(p) for p in glob.glob(os.path.join(f, f"c*_{year:04d}_[0-9][0-9].npz"))) for f in (second, first))
    if not names:
        raise SystemExit("REFUSED: the second machine's folder holds no monthly file of that year")
    if names != there:
        raise SystemExit("REFUSED: the two machines do not hold the same monthly files of that year")
    out = {}
    for n in names:
        a, b = np.load(os.path.join(first, n)), np.load(os.path.join(second, n))
        if sorted(a.files) != sorted(b.files):
            raise SystemExit(f"REFUSED: {n} holds different arrays on the two machines")
        out[n] = {k: v for k, v in compared(a, b, a.files).items() if v is not None}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--server", required=True)
    ap.add_argument("--laptop", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--first-year", type=int, default=1982)
    ap.add_argument("--earlier")
    ap.add_argument("--second-machine")
    ap.add_argument("--year", type=int)
    a = ap.parse_args(argv)
    import gridsat_cs_extended as E
    E.check_merged(a.server, "server"), E.check_merged(a.laptop, "laptop")
    cov, cat, edges = joined([a.server, a.laptop])
    out = {"totals": {"scheduled": int(cov["slot"].size), "present": int(cov["present"].sum()), "observed": int(cov["observed"].sum()),
                      "not_observed": int((cov["present"] & ~cov["observed"]).sum()), "missing": int((~cov["present"]).sum()),
                      "systems": int(cat["cls"].size), "small": int((cat["cls"] == "small").sum()), "large": int((cat["cls"] == "large").sum())},
           "per_set": {name: {"scheduled": int(c["slot"].size), "observed": int(c["observed"].sum()), "systems": int(k["cls"].size)}
                       for name, folder in (("server", a.server), ("laptop", a.laptop))
                       for c, k in [(np.load(os.path.join(folder, "coverage_all.npz")), np.load(os.path.join(folder, "catalog_all.npz")))]},
           "band_seen_threshold": BAND_SEEN, "by_year": by_year(cov, cat, edges), "shares": shares_from(cov, a.first_year)}
    if a.earlier:
        new = np.load(os.path.join(a.laptop, "catalog_all.npz"))
        out["reproduction"] = {"earlier": os.path.basename(a.earlier),
                               "arrays": compared(new, np.load(a.earlier), CATALOG_KEYS + ("observed_slots", "coverage", "coverage_edges", "coverage_lat", "missing_files", "unobserved_images"))}
    if a.second_machine:
        out["machines"] = {"year": a.year, "files": machines(a.laptop, a.second_machine, a.year)}
    with open(a.json, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: out[k] for k in ("totals", "per_set", "shares") }, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
