#!/usr/bin/env python3
"""Cloud systems counted in trough-relative longitude around stored track positions, by
size class, against the same place and calendar time in other years.

WHY THIS AND NOT A COLD-PIXEL SHARE. A share of cold pixels in a square centered on the
trough mixes every system size and both sides of the trough. Semunegus et al. (2017) found
the two size classes behaving differently, the weak and disorganized systems of 50 to 100
km radius most common on the southerly side of waves over East Africa, and the mesoscale
systems above 100 km increasing within and west of the trough over West Africa. A signal
on one side of the trough is diluted in a centered square, so the count is taken here by
size class and by longitude relative to the trough.

WHAT IS COUNTED. For each observation of a comparison-cohort track of a record (the cohort
of fields_storm_association.py) at a July to September time, stored between the equator
and 25 N, the cloud systems of one size class at that same time in each bin of longitude
relative to the stored position, from 15 degrees west to 15 degrees east in bins of 2.5,
within a fixed latitude band of 5 to 15 N. The fixed band is the one the existing
trough-relative counts of this project use.

THE CONTROL for a sample is the count in the same bins, at the same absolute longitudes,
on the same calendar date and hour in every other year, and at least ten are needed. A
time slot counts as observed when the catalog holds at least one system of any class
between 30 W and 50 E and between the equator and 25 N at that slot, and a slot that is
not observed is never a sample or a control. The ANOMALY is the sample's count less the
mean of its controls. The NULL puts one control year, drawn at random, in the sample's
place, and is summarized over the same samples as the anomaly.

WHAT AVAILABILITY DOES NOT ESTABLISH. It is assessed over the broad sector and does not
establish satellite coverage of every count window. A zero means that the catalog holds no
qualifying system in that window at an accepted time. Differences in local coverage
between a sample's year and its control years are not excluded as a contributor to an
anomaly or to a difference between records. The control removes a mean that is the same
in every year. It does not remove a change of the catalog across the years, so the mean
number of systems in a fixed eastern box is written for each season beside the counts.

THREE WINDOWS are summed from the bins, WEST of the stored position (7.5 degrees west to
it), EAST (it to 7.5 degrees east), and their difference, WEST less EAST. On a wave the
northerlies lie west of the trough and the southerlies east of it.

Intervals come from resampling whole years. The 2005 season is never opened. The counts
describe where tracks are stored. They are not an observation of a wave and validate
neither record.

A CATALOG is a set of systems as parallel arrays of time (days since 1900), latitude,
longitude and size class. Two builders are given, one for the original ISCCP cloud-system
files of this project, which are point lists already split by class, and one for a
catalog made from GridSat-B1 by gridsat_cs_catalog.py.

    python3 scripts/fields_cloud_systems.py --product <track product dir> --qtrack-dir <dir> \\
        --regions-dir <dir> --isccp-small <nc> --isccp-large <nc> --out <json>
    python3 scripts/fields_cloud_systems.py ... --catalog <npz> --out <json>
"""
import argparse
import datetime as dt
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import exact_tracks as X  # noqa: E402
import fields_gridsat_sampling as B  # noqa: E402
import fields_storm_association as F  # noqa: E402
import season_metrics as S  # noqa: E402

HELD_OUT = F.HELD_OUT
MONTHS = (7, 8, 9)
CLASSES = ("small", "large")            # 50 to 100 km radius, and above 100 km
EDGES = np.arange(-15.0, 15.0 + 1e-9, 2.5)
LAT_BAND = (5.0, 15.0)
TRACK_LAT = (0.0, 25.0)
POSITION_BANDS = (("20 W to 0", -20.0, 0.0), ("0 to 20 E", 0.0, 20.0), ("20 E to 40 E", 20.0, 40.0))
OBSERVED_BOX = (-30.0, 50.0, 0.0, 25.0)  # west, east, south, north
YEAR_BOX = (20.0, 40.0, 5.0, 15.0)       # the eastern band of position and the count band
MIN_CONTROLS = 10
WINDOWS = {"west": (-7.5, 0.0), "east": (0.0, 7.5)}
SEED = 20261112
EPOCH = dt.datetime(1900, 1, 1)


def slot_of(days):
    """The 3-hourly slot number of a time in days since 1900."""
    return np.round(np.asarray(days, float) * 8.0).astype(np.int64)


def slot_at(year, month, day, hour):
    return int(round(F.day(year, month, day, hour) * 8.0))


def make_catalog(time_days, lat, lon, cls):
    """{class: {slot: (lat, lon)}} with the set of observed slots. `cls` holds a class name
    for every system."""
    time_days, lat, lon, cls = (np.asarray(a) for a in (time_days, lat, lon, cls))
    slots = slot_of(time_days)
    west, east, south, north = OBSERVED_BOX
    seen = (lon >= west) & (lon <= east) & (lat >= south) & (lat <= north)
    out = {"observed": set(np.unique(slots[seen]).tolist()), "classes": {}}
    for name in CLASSES:
        m = cls == name
        order = np.argsort(slots[m], kind="stable")
        s, la, lo = slots[m][order], lat[m][order].astype(float), lon[m][order].astype(float)
        uniq, start = np.unique(s, return_index=True)
        stop = np.append(start[1:], s.size)
        out["classes"][name] = {int(u): (la[a:b], lo[a:b]) for u, a, b in zip(uniq, start, stop)}
    return out


def isccp_catalog(small_path, large_path, years):
    """The catalog from the project's original ISCCP cloud-system point files. Their time is
    in days since 1800, in the variable named time."""
    import netCDF4 as nc
    F.refuse_held_out(years)
    shift = float((dt.datetime(1900, 1, 1) - dt.datetime(1800, 1, 1)).days)
    t, la, lo, cl = [], [], [], []
    for name, path in (("small", small_path), ("large", large_path)):
        with nc.Dataset(path) as d:
            days = np.ma.filled(d.variables["time"][:], np.nan).astype(float) - shift
            lat = np.ma.filled(d.variables["lat"][:], np.nan).astype(float)
            lon = np.ma.filled(d.variables["lon"][:], np.nan).astype(float)
        ok = np.isfinite(days) & np.isfinite(lat) & np.isfinite(lon)
        frac = (days[ok] * 8.0) % 1.0
        if not np.all((frac < 1e-6) | (frac > 1.0 - 1e-6)):
            raise SystemExit(f"REFUSED: {path} holds times off the 3-hour grid")
        keep = np.zeros(int(ok.sum()), bool)
        for y in years:
            keep |= (days[ok] >= F.day(y, 7, 1)) & (days[ok] < F.day(y, 10, 1))
        t.append(days[ok][keep]), la.append(lat[ok][keep]), lo.append(lon[ok][keep]), cl.append(np.full(int(keep.sum()), name))
    return make_catalog(np.concatenate(t), np.concatenate(la), np.concatenate(lo), np.concatenate(cl))


def npz_catalog(path, years):
    F.refuse_held_out(years)
    d = np.load(path, allow_pickle=False)
    keep = np.zeros(d["time_days"].size, bool)
    for y in years:
        keep |= (d["time_days"] >= F.day(y, 7, 1)) & (d["time_days"] < F.day(y, 10, 1))
    cat = make_catalog(d["time_days"][keep], d["lat"][keep], d["lon"][keep], d["cls"][keep])
    if "observed_slots" in d.files:
        cat["observed"] = set(int(s) for s in d["observed_slots"])
    return cat


def position_band(lon):
    for name, lo, hi in POSITION_BANDS:
        if lo <= lon < hi:
            return name
    return None


def observations(record, year, tracks, cohort):
    """The cohort observations of one season at July to September times on the six-hour grid,
    stored inside the latitude range and one of the position bands."""
    keep = []
    for t in tracks:
        if t["id"] not in cohort:
            continue
        for k in range(t["time"].size):
            when = EPOCH + dt.timedelta(days=float(t["time"][k]))
            lat, lon = float(t["lat"][k]), float(t["lon"][k])
            if when.year != year or when.month not in MONTHS or when.minute or when.second or when.hour % 3:
                continue
            if not (TRACK_LAT[0] <= lat <= TRACK_LAT[1]) or position_band(lon) is None:
                continue
            keep.append({"record": record, "year": year, "track_id": int(t["id"]), "obs": k, "time_days": float(t["time"][k]),
                         "month": when.month, "day": when.day, "hour": when.hour, "lat": lat, "lon": lon, "band": position_band(lon)})
    return keep


def profile_counts(obs, catalog, years, cls):
    """counts[n, years, bins] of systems of one class in each relative-longitude bin, and
    observed[n, years] saying whether that year's slot was observed at all."""
    F.refuse_held_out(years)
    n, nb = len(obs), EDGES.size - 1
    counts = np.zeros((n, len(years), nb), np.int32)
    observed = np.zeros((n, len(years)), bool)
    by_time = {}
    for i, o in enumerate(obs):
        by_time.setdefault((o["month"], o["day"], o["hour"]), []).append(i)
    points = catalog["classes"][cls]
    for (m, d, h), members in by_time.items():
        lons = np.array([obs[i]["lon"] for i in members])
        for j, y in enumerate(years):
            slot = slot_at(y, m, d, h)
            if slot not in catalog["observed"]:
                continue
            observed[members, j] = True
            if slot not in points:
                continue
            la, lo = points[slot]
            inside = (la >= LAT_BAND[0]) & (la <= LAT_BAND[1])
            if not inside.any():
                continue
            rel = lo[inside][None, :] - lons[:, None]
            k = np.searchsorted(EDGES, rel, side="right") - 1
            good = (rel >= EDGES[0]) & (rel < EDGES[-1])
            for row, i in enumerate(members):
                counts[i, j] = np.bincount(k[row][good[row]], minlength=nb)[:nb]
    return counts, observed


def anomalies(obs, counts, observed, years, seed=SEED):
    """For each observation and bin, the anomaly and the null anomaly, NaN where they cannot
    be taken, with the control mean and the number of controls."""
    rng = np.random.default_rng(seed)
    index = {y: j for j, y in enumerate(years)}
    n, _ny, nb = counts.shape
    anom = np.full((n, nb), np.nan)
    null = np.full((n, nb), np.nan)
    control = np.full((n, nb), np.nan)
    n_controls = np.zeros(n, int)
    for i, o in enumerate(obs):
        own = index[o["year"]]
        ctl = [j for j in range(len(years)) if j != own and observed[i, j]]
        n_controls[i] = len(ctl)
        if len(ctl) < MIN_CONTROLS:
            continue
        control[i] = counts[i, ctl].mean(axis=0)
        pick = ctl[int(rng.integers(len(ctl)))]
        rest = [j for j in ctl if j != pick]
        null[i] = counts[i, pick] - counts[i, rest].mean(axis=0)
        if observed[i, own]:
            anom[i] = counts[i, own] - control[i]
    return anom, null, control, n_controls


def window_sum(values, lo, hi):
    """The sum over the bins lying inside [lo, hi), for each observation."""
    centers = 0.5 * (EDGES[:-1] + EDGES[1:])
    return values[:, (centers > lo) & (centers < hi)].sum(axis=1)


def summarize(obs, anom, null, control, n_controls):
    out = {}
    centers = (0.5 * (EDGES[:-1] + EDGES[1:])).tolist()
    years = np.array([o["year"] for o in obs])
    for rec in sorted({o["record"] for o in obs}):
        out[rec] = {}
        for band, _lo, _hi in POSITION_BANDS:
            mine = np.array([o["record"] == rec and o["band"] == band for o in obs])
            used = mine & np.isfinite(anom[:, 0])
            nulled = used & np.isfinite(null[:, 0])
            if not mine.any():
                continue
            entry = {"observations": int(mine.sum()), "used": int(used.sum()), "too_few_controls": int((mine & (n_controls < MIN_CONTROLS)).sum()),
                     "tracks_used": len({(o["year"], o["track_id"]) for o, u in zip(obs, used) if u}),
                     "bin_centers": centers,
                     "mean_control_count": [round(float(x), 4) for x in np.nanmean(control[used], axis=0)] if used.any() else None,
                     "profile": [B.interval(anom[used, b], years[used]) for b in range(anom.shape[1])] if used.any() else None,
                     "windows": {}, "null_windows": {}}
            for name, (lo, hi) in WINDOWS.items():
                entry["windows"][name] = B.interval(window_sum(anom[used], lo, hi), years[used])
                entry["null_windows"][name] = B.interval(window_sum(null[nulled], lo, hi), years[nulled])
                entry["windows"][name]["mean_control"] = round(float(np.mean(window_sum(control[used], lo, hi))), 4) if used.any() else None
            west, east = WINDOWS["west"], WINDOWS["east"]
            entry["windows"]["west_less_east"] = B.interval(window_sum(anom[used], *west) - window_sum(anom[used], *east), years[used])
            entry["null_windows"]["west_less_east"] = B.interval(window_sum(null[nulled], *west) - window_sum(null[nulled], *east), years[nulled])
            out[rec][band] = entry
    return out


def box_counts_by_year(catalog, years, cls, box=YEAR_BOX):
    """For each season, the observed six-hourly slots of July to September and the mean number
    of systems of one class per slot inside a fixed box (west, east, south, north), with the
    slope of a straight line through those means in systems per slot per year."""
    F.refuse_held_out(years)
    west, east, south, north = box
    points, out = catalog["classes"][cls], {}
    for y in years:
        lo, hi = slot_at(y, MONTHS[0], 1, 0), slot_at(y, MONTHS[-1] + 1, 1, 0)
        slots = [s for s in catalog["observed"] if lo <= s < hi and s % 2 == 0]
        total = 0
        for s in slots:
            if s in points:
                la, lon = points[s]
                total += int(((la >= south) & (la <= north) & (lon >= west) & (lon < east)).sum())
        out[str(y)] = {"slots": len(slots), "mean_systems": round(total / len(slots), 4) if slots else None}
    have = [(int(y), e["mean_systems"]) for y, e in out.items() if e["mean_systems"] is not None]
    slope = round(float(np.polyfit([a for a, _ in have], [b for _, b in have], 1)[0]), 5) if len(have) >= 2 else None
    return {"box": list(box), "by_year": out, "slope_per_year": slope}


def run(product, qtrack_dir, regions_dir, catalog, catalog_name, out_path, first=1984, last=2007, inputs=None):
    years = [y for y in range(first, last + 1) if y not in HELD_OUT]
    F.refuse_held_out(years)
    regions, region_digests = S.load_regions(regions_dir)
    obs = []
    for rec in F.RECORDS:
        for y in years:
            tracks, first_day, _link = F.load_record(rec, y, product, qtrack_dir)
            obs += observations(rec, y, tracks, F.cohort_ids(tracks, y, regions, first_day))
    print(f"{len(obs)} observations, {len(catalog['observed'])} observed slots", flush=True)
    summary = {}
    for cls in CLASSES:
        counts, observed = profile_counts(obs, catalog, years, cls)
        summary[cls] = summarize(obs, *anomalies(obs, counts, observed, years))
    doc = {"generated_by": "scripts/fields_cloud_systems.py", "script_sha256": X.digest(os.path.abspath(__file__)),
           "catalog": catalog_name, "inputs": dict(inputs or {}, region_polygons=region_digests),
           "rules": {"classes": {"small": "radius 50 to 100 km", "large": "radius above 100 km"}, "bin_edges": EDGES.tolist(),
                     "latitude_band": list(LAT_BAND), "track_latitude": list(TRACK_LAT), "months": list(MONTHS), "years": years,
                     "held_out": list(HELD_OUT), "min_controls": MIN_CONTROLS, "observed_box": list(OBSERVED_BOX),
                     "windows": {k: list(v) for k, v in WINDOWS.items()}, "position_bands": [b[0] for b in POSITION_BANDS],
                     "bootstrap": B.BOOTSTRAP, "seed": SEED, "intervals": "whole years resampled"},
           "observations": len(obs), "summary": summary,
           "eastern_box_counts_by_year": {cls: box_counts_by_year(catalog, years, cls) for cls in CLASSES},
           "what_this_is": "Counts of cloud systems around stored track positions against the same place and date in other years. "
                           "They describe where tracks are stored. They are not an observation of waves and validate neither record."}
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
    ap.add_argument("--isccp-small")
    ap.add_argument("--isccp-large")
    ap.add_argument("--catalog")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    years = [y for y in range(1984, 2008) if y not in HELD_OUT]
    if a.catalog:
        catalog, name = npz_catalog(a.catalog, years), "GridSat-B1 detections"
        inputs = {"catalog": {"path": os.path.basename(a.catalog), "sha256": X.digest(a.catalog)}}
    elif a.isccp_small and a.isccp_large:
        catalog, name = isccp_catalog(a.isccp_small, a.isccp_large, years), "ISCCP cloud systems"
        inputs = {"small": {"path": os.path.basename(a.isccp_small), "sha256": X.digest(a.isccp_small)},
                  "large": {"path": os.path.basename(a.isccp_large), "sha256": X.digest(a.isccp_large)}}
    else:
        raise SystemExit("REFUSED: give either --catalog or both ISCCP class files")
    doc = run(a.product, a.qtrack_dir, a.regions_dir, catalog, name, a.out, inputs=inputs)
    for cls, recs in doc["summary"].items():
        for rec, bands in recs.items():
            for band, e in bands.items():
                w = e["windows"]
                print(f"{cls} | {rec} | {band}: used {e['used']}, west {w['west']['mean']} ({w['west']['low']} to {w['west']['high']}), "
                      f"east {w['east']['mean']} ({w['east']['low']} to {w['east']['high']}), null west {e['null_windows']['west']['mean']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
