#!/usr/bin/env python3
"""Coverage of every scheduled GridSat-B1 image and a catalog of cloud systems, month by
month, over an image set that reaches beyond the seasons gridsat_cs_catalog.py was run on.

Nothing about the detection is new. Every image is read and judged by gridsat_cs_catalog.py
as it stands (the reader, the observed rule, the coarsening, the detector and the two size
classes), and the catalog of each month is written by its build. This script adds three
things around it. It names the months each image set holds. It runs the months side by side.
And it keeps a coverage row for EVERY scheduled image, where the catalog keeps one only for
an image that passed the observed rule, so that a missing file, an image that failed the
rule and an image that passed are told apart, and the valid share of each is on record. It
also reads the time each image file states for itself and stops when that is not the time of
the file's name.

Two image sets are named. The set on the compute server holds June to October of 1980 to
2025 at 00, 06, 12 and 18 UTC, without July to September of 1984 to 2007. The set on the
laptop holds July to September of 1984 to 2007. They share no file. The 2005 season is never
opened, in either set.

A coverage row holds, for one scheduled image, whether the file is there, the share of valid
pixels in the whole image, the share in the sector the observed rule reads, whether the rule
passed, and the share in each half-degree column of the widened count band. A file that is
not there has NaN shares and is never read as an image without cloud.

    python3 scripts/gridsat_cs_extended.py run --imagery <dir> --image-set server --out <dir> --workers 32
    python3 scripts/gridsat_cs_extended.py merge --out <dir>
"""
import argparse
import calendar
import datetime as dt
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import gridsat_cs_catalog as G  # noqa: E402

HELD_OUT = G.F.HELD_OUT
SERVER_YEARS, LAPTOP_YEARS = (1980, 2025), (1984, 2007)


def months_of(image_set, year):
    """The months an image set holds in one year, in order. None for a year it does not hold."""
    if image_set == "server":
        if not SERVER_YEARS[0] <= year <= SERVER_YEARS[1]:
            return ()
        return (6, 10) if LAPTOP_YEARS[0] <= year <= LAPTOP_YEARS[1] else (6, 7, 8, 9, 10)
    if image_set == "laptop":
        return (7, 8, 9) if LAPTOP_YEARS[0] <= year <= LAPTOP_YEARS[1] else ()
    raise SystemExit(f"REFUSED: unknown image set {image_set!r}")


def tasks_of(image_set, years=None):
    """(year, month) of every month the set holds, the held-out season left out."""
    lo, hi = SERVER_YEARS if image_set == "server" else LAPTOP_YEARS
    wanted = range(lo, hi + 1) if years is None else years
    return [(y, m) for y in dict.fromkeys(wanted) if y not in HELD_OUT for m in months_of(image_set, y)]


def slots_of(year, month):
    """(day, hour) of every scheduled image of one month."""
    return [(d, h) for d in range(1, calendar.monthrange(year, month)[1] + 1) for h in G.HOURS]


def image_time(path):
    """The time an image file states for itself, as a datetime. A file without exactly one time
    stops the run."""
    import netCDF4 as nc
    with nc.Dataset(path) as d:
        v = d.variables.get("time")
        if v is None or v.size != 1:
            raise SystemExit(f"REFUSED: {path} does not state one image time")
        t = nc.num2date(v[:].ravel()[0], v.units, calendar=getattr(v, "calendar", "standard"))
    return dt.datetime(t.year, t.month, t.day, t.hour, t.minute, t.second)


def coverage_row(path, when=None):
    """(present, share of the image, share of the sector, observed, column shares) of one file.
    When the scheduled time is given, a file that states another time for itself stops the run,
    because its systems would be counted at a time the satellite did not see them."""
    n = G.COVER_EDGES.size - 1
    if not os.path.exists(path):
        return False, np.nan, np.nan, False, np.full(n, np.nan, np.float32)
    if when is not None and image_time(path) != when:
        raise SystemExit(f"REFUSED: {path} states the time {image_time(path)}, not the {when} of its name")
    tb, lat, lon = G.read_image(path)
    west, east, south, north = G.K.OBSERVED_BOX
    box = tb[np.ix_((lat >= south) & (lat <= north), (lon >= west) & (lon <= east))]
    sector = float(np.isfinite(box).mean()) if box.size else np.nan
    observed = bool(box.size and sector >= G.MIN_VALID)
    return True, float(np.isfinite(tb).mean()), sector, observed, G.coverage_columns(tb, lat, lon).astype(np.float32)


def month_coverage(imagery, year, month):
    G.F.refuse_held_out([year])
    rows = [(G.K.slot_at(year, month, d, h),) + coverage_row(os.path.join(imagery, f"gridsat_{year:04d}{month:02d}{d:02d}{h:02d}.nc"),
                                                              dt.datetime(year, month, d, h))
            for d, h in slots_of(year, month)]
    return {"slot": np.array([r[0] for r in rows], np.int64), "present": np.array([r[1] for r in rows], bool),
            "share_image": np.array([r[2] for r in rows]), "share_sector": np.array([r[3] for r in rows]),
            "observed": np.array([r[4] for r in rows], bool), "columns": np.array([r[5] for r in rows], np.float32)}


def run_month(job):
    """One month: the catalog by the existing build, and the coverage rows. The two must agree
    on how many images are missing and how many passed the observed rule, or the month fails."""
    imagery, year, month, out = job
    start = time.time()
    counts = G.build(imagery, [year], os.path.join(out, f"catalog_{year:04d}_{month:02d}.npz"), months=(month,))
    cov = month_coverage(imagery, year, month)
    seen = int(cov["observed"].sum())
    absent = int((~cov["present"]).sum())
    rejected = int((cov["present"] & ~cov["observed"]).sum())
    if (seen, absent, rejected) != (counts["observed_images"], counts["missing_files"], counts["unobserved_images"]):
        raise SystemExit(f"REFUSED: {year}-{month:02d} coverage rows ({seen}, {absent}, {rejected}) disagree with the catalog {counts}")
    np.savez_compressed(os.path.join(out, f"coverage_{year:04d}_{month:02d}.npz"), **cov)
    return {"year": year, "month": month, "seconds": round(time.time() - start, 1), **counts}


def run(imagery, image_set, out, workers, years=None):
    os.makedirs(out, exist_ok=True)
    jobs = [(imagery, y, m, out) for y, m in tasks_of(image_set, years)]
    if not jobs:
        raise SystemExit("REFUSED: no month to run")
    if workers > 1:
        import multiprocessing as mp
        with mp.Pool(workers) as pool:
            done = pool.map(run_month, jobs, chunksize=1)
    else:
        done = [run_month(j) for j in jobs]
    with open(os.path.join(out, f"run_{image_set}.json"), "w") as f:
        json.dump({"image_set": image_set, "imagery": imagery, "months": done}, f, indent=1)
    return done


def arrays_of(path):
    """Every array of an archive, read and the file closed."""
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def pair_problem(cat, cov, expected_slots):
    """What is wrong between a catalog and the coverage rows of the same scheduled images, or
    None. The coverage rows must be the schedule, the observed images must be the present ones
    that pass the sector rule, and the catalog must hold those slots, their columns and no system
    at any other time."""
    if not np.array_equal(cov["slot"], expected_slots):
        return "the coverage rows are not the scheduled images"
    passed = cov["present"] & (np.nan_to_num(cov["share_sector"], nan=-1.0) >= G.MIN_VALID)
    if not np.array_equal(cov["observed"], passed):
        return "an image is marked observed against the sector rule"
    if not np.array_equal(cat["observed_slots"], cov["slot"][passed]):
        return "the catalog's observed images are not those of the coverage rows"
    if cat["coverage"].shape != cov["columns"][passed].shape or not np.array_equal(cat["coverage"], cov["columns"][passed], equal_nan=True):
        return "the catalog's local coverage differs from the coverage rows at the same images"
    if not (np.array_equal(cat["coverage_edges"], G.COVER_EDGES) and np.array_equal(cat["coverage_lat"], np.array(G.COVER_LAT))):
        return "the local coverage is not on the columns and latitudes of the catalog script"
    if cat["time_days"].size and not np.isin(G.K.slot_of(cat["time_days"]), cov["slot"][passed]).all():
        return "a system stands at a time with no observed image"
    return None


def scheduled_slots(image_set):
    return np.array([G.K.slot_at(y, m, d, h) for y, m in tasks_of(image_set) for d, h in slots_of(y, m)], np.int64)


def check_merged(folder, image_set):
    """Stops unless the merged catalog and coverage of a folder hold every scheduled image of the
    image set, no other, and agree with each other."""
    cat, cov = arrays_of(os.path.join(folder, "catalog_all.npz")), arrays_of(os.path.join(folder, "coverage_all.npz"))
    problem = pair_problem(cat, cov, scheduled_slots(image_set))
    if problem:
        raise SystemExit(f"REFUSED: {folder}: {problem}")


def merge(out):
    """One catalog and one coverage table from the monthly files of a folder, in time order,
    and a table by year. A month whose two files are not both there, whose files disagree, or
    whose name is of the held-out season stops the merge, the last before any file is opened."""
    cats = sorted(glob.glob(os.path.join(out, "catalog_[0-9]*.npz")))
    covs = sorted(glob.glob(os.path.join(out, "coverage_[0-9]*.npz")))
    if not cats or [os.path.basename(c)[8:] for c in cats] != [os.path.basename(c)[9:] for c in covs]:
        raise SystemExit("REFUSED: the monthly catalog and coverage files do not pair")
    months = [tuple(int(x) for x in os.path.basename(c)[8:-4].split("_")) for c in cats]
    G.F.refuse_held_out([y for y, _m in months])
    C = [arrays_of(c) for c in cats]
    V = [arrays_of(c) for c in covs]
    for (y, m), c, v in zip(months, C, V):
        problem = pair_problem(c, v, np.array([G.K.slot_at(y, m, d, h) for d, h in slots_of(y, m)], np.int64))
        if problem:
            raise SystemExit(f"REFUSED: {y}-{m:02d}: {problem}")
    keys = ("time_days", "lat", "lon", "radius_km", "min_tb", "cls")
    # a month without a system stores empty arrays of no fixed type, so those are left out
    cat = {k: np.concatenate([c[k] for c in C if c[k].size] or [np.array([], "U5" if k == "cls" else float)]) for k in keys}
    cov = {k: np.concatenate([v[k] for v in V]) for k in ("slot", "present", "share_image", "share_sector", "observed", "columns")}
    if (np.diff(cov["slot"]) <= 0).any():
        raise SystemExit("REFUSED: the scheduled images are not in strict time order")
    observed_slots = np.concatenate([c["observed_slots"] for c in C])
    if observed_slots.tolist() != cov["slot"][cov["observed"]].tolist():
        raise SystemExit("REFUSED: the observed images of the catalogs and of the coverage rows differ")
    np.savez_compressed(os.path.join(out, "catalog_all.npz"), **cat, observed_slots=observed_slots,
                        coverage=np.concatenate([c["coverage"] for c in C]), coverage_edges=G.COVER_EDGES,
                        coverage_lat=np.array(G.COVER_LAT), missing_files=np.array(int((~cov["present"]).sum())),
                        unobserved_images=np.array(int((cov["present"] & ~cov["observed"]).sum())))
    np.savez_compressed(os.path.join(out, "coverage_all.npz"), **cov, coverage_edges=G.COVER_EDGES, coverage_lat=np.array(G.COVER_LAT))
    epoch = dt.datetime(1900, 1, 1)
    year_of = np.array([(epoch + dt.timedelta(hours=3 * int(s))).year for s in cov["slot"]])
    cat_year = np.array([(epoch + dt.timedelta(days=float(t))).year for t in cat["time_days"]], int)
    table = []
    for y in sorted(set(year_of.tolist())):
        k = year_of == y
        there = k & cov["present"]
        table.append({"year": y, "scheduled": int(k.sum()), "present": int(there.sum()), "observed": int((k & cov["observed"]).sum()),
                      "mean_share_image": round(float(cov["share_image"][there].mean()), 4) if there.any() else None,
                      "mean_share_sector": round(float(cov["share_sector"][there].mean()), 4) if there.any() else None,
                      "lowest_share_sector": round(float(cov["share_sector"][there].min()), 4) if there.any() else None,
                      "small": int(((cat_year == y) & (cat["cls"] == "small")).sum()),
                      "large": int(((cat_year == y) & (cat["cls"] == "large")).sum())})
    with open(os.path.join(out, "by_year.json"), "w") as f:
        json.dump(table, f, indent=1)
    return table


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--imagery", required=True)
    r.add_argument("--image-set", required=True, choices=("server", "laptop"))
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=1)
    r.add_argument("--years", type=int, nargs="*")
    m = sub.add_parser("merge")
    m.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        done = run(a.imagery, a.image_set, a.out, a.workers, a.years)
        print(f"{len(done)} months, {sum(d['systems'] for d in done)} systems, {sum(d['observed_images'] for d in done)} observed images, "
              f"{sum(d['missing_files'] for d in done)} missing files, {sum(d['unobserved_images'] for d in done)} not observed")
    else:
        for row in merge(a.out):
            print(row)
    return 0


if __name__ == "__main__":
    sys.exit(main())
