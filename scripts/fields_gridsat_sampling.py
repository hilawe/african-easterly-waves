#!/usr/bin/env python3
"""Cold-cloud cover sampled along stored tracks from GridSat-B1, against the same place
and calendar time in other years.

WHAT IS SAMPLED. For each observation of a comparison-cohort track of a record (the
cohort of fields_storm_association.py), at a time in July to September of a year the
retained imagery covers, the share of valid infrared pixels colder than 240 K in a square
of 5 degrees half-width around the stored position. The threshold and the square are the
ones of gridsat_case_sequence.py, and a test holds this script's counts equal to that
tool's readings. A sample is used only when its square lies wholly inside the imagery and
at most a fifth of its pixels are missing. The others are counted, never filled.

THE CONTROL for a sample is the same square at the same calendar date and hour in every
other retained year, each under the same missing-pixel rule, and at least ten are needed.
The ANOMALY is the sample's cold share minus the mean of its controls. It says whether
stored track positions sit under more cold cloud than that place and date usually has.
It is not an observation of a wave, and a positive mean does not validate a record.

THE NULL uses the same squares with one control year, drawn at random, put in the
sample's place and the remaining controls kept. Its mean anomaly shows what the procedure
returns where no stored track is being sampled.

Intervals come from resampling whole tracks, and separately whole years, because the
observations of one track, and the tracks of one season, are not independent.

The 2005 season is never opened, as tracks or as imagery.

    python3 scripts/fields_gridsat_sampling.py --product <track product dir> --qtrack-dir <dir> \\
        --regions-dir <dir> --imagery <dir of gridsat_YYYYMMDDHH.nc> [--association <json>] \\
        --out <json> --samples-out <csv.gz>
"""
import argparse
import csv
import datetime as dt
import gzip
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import exact_tracks as X  # noqa: E402
import fields_storm_association as F  # noqa: E402
import gridsat_case_sequence as G  # noqa: E402
import season_metrics as S  # noqa: E402

HELD_OUT = F.HELD_OUT
COLD_K = G.COLD_K
HALF = G.HALF_WIDTH_DEG
MONTHS = (7, 8, 9)
MAX_MISSING = 0.2
MIN_CONTROLS = 10
POSITION_BANDS = (("40 W to 20 W", -40.0, -20.0), ("20 W to 0", -20.0, 0.0), ("0 to 20 E", 0.0, 20.0),
                  ("20 E to 40 E", 20.0, 40.0), ("40 E to 70 E", 40.0, 70.0001))
FLAG_KEY = "first_depression_or_stronger"
FLAG_SETTING = "wider"
BOOTSTRAP = 2000
SEED = 20261112
EPOCH = dt.datetime(1900, 1, 1)


def years_of(first, last):
    return [y for y in range(first, last + 1) if y not in HELD_OUT]


def image_tables(path):
    """Summed-area tables of valid and of cold pixels for one image, with its coordinates.
    A pixel is valid when it is not the file's fill value, and cold when its decoded
    brightness temperature is below the threshold."""
    import netCDF4 as nc
    with nc.Dataset(path) as d:
        v = d.variables["irwin_cdr"]
        v.set_auto_maskandscale(False)
        raw = np.asarray(v[0])
        fill = getattr(v, "_FillValue", None)
        scale, offset = float(getattr(v, "scale_factor", 1.0)), float(getattr(v, "add_offset", 0.0))
        lat = np.asarray(d.variables["lat"][:], float)
        lon = np.asarray(d.variables["lon"][:], float)
    if lat[0] > lat[-1]:
        lat, raw = lat[::-1], raw[::-1]
    if lon[0] > lon[-1]:
        lon, raw = lon[::-1], raw[:, ::-1]
    if not (np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0)):
        raise SystemExit(f"REFUSED: the coordinates of {path} are not monotonic")
    valid = np.isfinite(raw) if raw.dtype.kind == "f" else np.ones(raw.shape, bool)
    if fill is not None:
        valid &= raw != fill
    cold = valid & (raw.astype(np.float64) * scale + offset < COLD_K)

    def table(mask):
        t = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), np.int64)
        t[1:, 1:] = np.cumsum(np.cumsum(mask, axis=0, dtype=np.int64), axis=1)
        return t
    return {"lat": lat, "lon": lon, "valid": table(valid), "cold": table(cold)}


def box_edges(coords, center, half=HALF):
    """Index range of the coordinates inside center plus or minus half, both ends included."""
    return int(np.searchsorted(coords, center - half, "left")), int(np.searchsorted(coords, center + half, "right"))


def box_counts(tables, lat, lon, half=HALF):
    """(cells, valid, cold) in the square around a position."""
    r0, r1 = box_edges(tables["lat"], lat, half)
    c0, c1 = box_edges(tables["lon"], lon, half)

    def total(t):
        return int(t[r1, c1] - t[r0, c1] - t[r1, c0] + t[r0, c0])
    return (r1 - r0) * (c1 - c0), total(tables["valid"]), total(tables["cold"])


def inside(extent, lat, lon, half=HALF):
    return extent["south"] <= lat - half and lat + half <= extent["north"] and extent["west"] <= lon - half and lon + half <= extent["east"]


def position_band(lon):
    for name, lo, hi in POSITION_BANDS:
        if lo <= lon < hi:
            return name
    return None


def observations(record, year, tracks, cohort, extent):
    """The cohort observations of one season at July to September times, split into those
    whose square lies inside the imagery and a count of those that do not."""
    keep, outside = [], 0
    for t in tracks:
        if t["id"] not in cohort:
            continue
        for k in range(t["time"].size):
            when = EPOCH + dt.timedelta(days=float(t["time"][k]))
            if when.year != year or when.month not in MONTHS or when.minute or when.second or when.hour % 3:
                continue
            lat, lon = float(t["lat"][k]), float(t["lon"][k])
            if not inside(extent, lat, lon) or position_band(lon) is None:
                outside += 1
                continue
            keep.append({"record": record, "year": year, "track_id": int(t["id"]), "obs": k, "time_days": float(t["time"][k]),
                         "month": when.month, "day": when.day, "hour": when.hour, "lat": lat, "lon": lon, "band": position_band(lon)})
    return keep, outside


def image_path(imagery, year, month, day, hour):
    path = os.path.join(imagery, f"gridsat_{year:04d}{month:02d}{day:02d}{hour:02d}.nc")
    return path if os.path.exists(path) else None


def sample_all(obs, imagery, years):
    """cells[n], valid[n, years], cold[n, years] for every observation's square in every
    year's image of that calendar date and hour. A missing image leaves valid at -1."""
    n = len(obs)
    cells = np.zeros(n, np.int64)
    valid = np.full((n, len(years)), -1, np.int64)
    cold = np.zeros((n, len(years)), np.int64)
    by_time = {}
    for i, o in enumerate(obs):
        by_time.setdefault((o["month"], o["day"], o["hour"]), []).append(i)
    for (m, d, h), members in sorted(by_time.items()):
        for j, y in enumerate(years):
            path = image_path(imagery, y, m, d, h)
            if path is None:
                continue
            tables = image_tables(path)
            for i in members:
                cells[i], valid[i, j], cold[i, j] = box_counts(tables, obs[i]["lat"], obs[i]["lon"])
    return cells, valid, cold


def anomalies(obs, cells, valid, cold, years, seed=SEED):
    """For each observation, the sample's cold share, its control mean and count, the
    anomaly, and the null anomaly from one control year put in the sample's place."""
    rng = np.random.default_rng(seed)
    index = {y: j for j, y in enumerate(years)}
    rows = []
    for i, o in enumerate(obs):
        usable = (valid[i] >= 0) & (cells[i] > 0) & ((1.0 - np.maximum(valid[i], 0) / max(cells[i], 1)) <= MAX_MISSING + 1e-12) & (valid[i] > 0)
        share = np.where(usable, cold[i] / np.maximum(valid[i], 1), np.nan)
        own = index[o["year"]]
        controls = [j for j in range(len(years)) if j != own and usable[j]]
        row = dict(o)
        row.update({"cells": int(cells[i]), "image_present": bool(valid[i, own] >= 0),
                    "missing_fraction": None if valid[i, own] < 0 or cells[i] == 0 else round(1.0 - valid[i, own] / cells[i], 4),
                    "cold_fraction": None, "control_mean": None, "n_controls": len(controls), "anomaly": None, "null_anomaly": None})
        if len(controls) >= MIN_CONTROLS:
            row["control_mean"] = float(np.mean(share[controls]))
            pick = controls[int(rng.integers(len(controls)))]
            rest = [j for j in controls if j != pick]
            row["null_anomaly"] = float(share[pick] - np.mean(share[rest]))
            if usable[own]:
                row["cold_fraction"] = float(share[own])
                row["anomaly"] = float(share[own] - row["control_mean"])
        elif usable[own]:
            row["cold_fraction"] = float(share[own])
        rows.append(row)
    return rows


def interval(values, units, reps=BOOTSTRAP, seed=SEED):
    """The mean with a 95 percent interval from resampling whole units (tracks, or years)."""
    values = np.asarray(values, float)
    if values.size == 0:
        return {"n": 0, "units": 0, "mean": None, "low": None, "high": None}
    labels, inverse = np.unique(np.asarray(units), return_inverse=True, axis=0)
    sums = np.bincount(inverse.ravel(), weights=values, minlength=len(labels))
    counts = np.bincount(inverse.ravel(), minlength=len(labels)).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(len(labels), size=(reps, len(labels)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return {"n": int(values.size), "units": int(len(labels)), "mean": round(float(values.mean()), 4),
            "low": round(float(np.percentile(means, 2.5)), 4), "high": round(float(np.percentile(means, 97.5)), 4)}


def summarize(rows, outside):
    out = {}
    for rec in sorted({r["record"] for r in rows}):
        block = {"observations_with_square_outside_imagery": outside.get(rec, 0), "by_position_band": {}}
        for band, _lo, _hi in POSITION_BANDS:
            mine = [r for r in rows if r["record"] == rec and r["band"] == band]
            if not mine:
                continue
            used = [r for r in mine if r["anomaly"] is not None]
            null = [r for r in mine if r["null_anomaly"] is not None]
            track = [f"{r['year']}-{r['track_id']}" for r in used]
            entry = {"observations": len(mine), "no_image": sum(1 for r in mine if not r["image_present"]),
                     "too_much_missing": sum(1 for r in mine if r["image_present"] and r["missing_fraction"] is not None and r["missing_fraction"] > MAX_MISSING),
                     "too_few_controls": sum(1 for r in mine if r["n_controls"] < MIN_CONTROLS),
                     "used": len(used), "tracks_used": len(set(track)),
                     "mean_cold_fraction": round(float(np.mean([r["cold_fraction"] for r in used])), 4) if used else None,
                     "mean_control": round(float(np.mean([r["control_mean"] for r in used])), 4) if used else None,
                     "anomaly_by_track": interval([r["anomaly"] for r in used], track),
                     "anomaly_by_year": interval([r["anomaly"] for r in used], [r["year"] for r in used]),
                     "null_by_track": interval([r["null_anomaly"] for r in null], [f"{r['year']}-{r['track_id']}" for r in null]),
                     "null_by_year": interval([r["null_anomaly"] for r in null], [r["year"] for r in null]),
                     "by_period_missing_share": {}}
            for name, lo, hi in (("1984 to 1997", 1984, 1997), ("1998 to 2007", 1998, 2007)):
                part = [r for r in mine if lo <= r["year"] <= hi]
                bad = [r for r in part if not r["image_present"] or (r["missing_fraction"] is not None and r["missing_fraction"] > MAX_MISSING)]
                entry["by_period_missing_share"][name] = {"observations": len(part), "not_usable": len(bad)}
            for name, test in (("flagged_before_event", lambda r: r.get("flag") and r.get("hours_to_event") is not None and r["hours_to_event"] < 0),
                               ("not_flagged", lambda r: r.get("flag") is False)):
                part = [r for r in used if test(r)]
                entry[name] = interval([r["anomaly"] for r in part], [f"{r['year']}-{r['track_id']}" for r in part])
            block["by_position_band"][band] = entry
        out[rec] = block
    return out


def flags_from(association):
    """{(record, year, track_id): earliest event time in days} for the nearest candidates
    under the one event and setting used for the flag split."""
    out = {}
    for row in association["storms"].values():
        ev = row["events"].get(FLAG_KEY)
        if not ev or not ev["in_window"]:
            continue
        for rec, per in row["records"].items():
            near = per.get(FLAG_KEY, {}).get(FLAG_SETTING, {}).get("nearest")
            if near:
                key = (rec, row["season"], near["track_id"])
                t = F.C.days_since_1900(ev["time"])
                out[key] = min(out.get(key, t), t)
    return out


def run(product, qtrack_dir, regions_dir, imagery, association_path, out_path, samples_path, first=1984, last=2007):
    years = years_of(first, last)
    F.refuse_held_out(years)
    regions, region_digests = S.load_regions(regions_dir)
    probe = next((image_path(imagery, y, 8, 1, 0) for y in years if image_path(imagery, y, 8, 1, 0)), None)
    if probe is None:
        raise SystemExit("REFUSED: no image of 1 August 00 UTC was found, so the imagery extent is unknown")
    t = image_tables(probe)
    extent = {"south": float(t["lat"][0]), "north": float(t["lat"][-1]), "west": float(t["lon"][0]), "east": float(t["lon"][-1])}
    flags = flags_from(json.load(open(association_path))) if association_path else None
    obs, outside = [], {}
    for rec in F.RECORDS:
        for y in years:
            tracks, first_day, _link = F.load_record(rec, y, product, qtrack_dir)
            keep, n_out = observations(rec, y, tracks, F.cohort_ids(tracks, y, regions, first_day), extent)
            obs += keep
            outside[rec] = outside.get(rec, 0) + n_out
    print(f"{len(obs)} observations to sample over {len(years)} years", flush=True)
    cells, valid, cold = sample_all(obs, imagery, years)
    rows = anomalies(obs, cells, valid, cold, years)
    for r in rows:
        if flags is None:
            r["flag"], r["hours_to_event"] = None, None
        else:
            t_event = flags.get((r["record"], r["year"], r["track_id"]))
            r["flag"] = t_event is not None
            r["hours_to_event"] = None if t_event is None else round((r["time_days"] - t_event) * 24.0, 1)
    fields = ["record", "year", "track_id", "obs", "time_days", "lat", "lon", "band", "cells", "image_present", "missing_fraction",
              "cold_fraction", "control_mean", "n_controls", "anomaly", "null_anomaly", "flag", "hours_to_event"]
    os.makedirs(os.path.dirname(os.path.abspath(samples_path)), exist_ok=True)
    with gzip.open(samples_path, "wt", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r[k] is None else (round(r[k], 5) if isinstance(r[k], float) else r[k])) for k in fields})
    doc = {"generated_by": "scripts/fields_gridsat_sampling.py", "script_sha256": X.digest(os.path.abspath(__file__)),
           "inputs": {"imagery_extent": extent, "region_polygons": region_digests,
                      "association": None if not association_path else {"path": os.path.basename(association_path), "sha256": X.digest(association_path)}},
           "rules": {"cold_k": COLD_K, "half_width_deg": HALF, "months": list(MONTHS), "years": years, "held_out": list(HELD_OUT),
                     "max_missing": MAX_MISSING, "min_controls": MIN_CONTROLS, "position_bands": [b[0] for b in POSITION_BANDS],
                     "flag": f"nearest candidate under {FLAG_KEY}, {FLAG_SETTING}", "bootstrap": BOOTSTRAP, "seed": SEED},
           "samples": {"path": os.path.basename(samples_path), "sha256": X.digest(samples_path), "rows": len(rows)},
           "summary": summarize(rows, outside),
           "what_this_is": "Cold-cloud cover at stored track positions against the same place and date in other years. "
                           "It describes stored tracks. It is not an observation of waves and validates neither record."}
    with open(out_path, "w") as fh:
        json.dump(doc, fh, indent=1, sort_keys=True)
        fh.write("\n")
    return doc


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--product", required=True)
    ap.add_argument("--qtrack-dir", required=True)
    ap.add_argument("--regions-dir", required=True)
    ap.add_argument("--imagery", required=True)
    ap.add_argument("--association")
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples-out", required=True)
    a = ap.parse_args(argv)
    doc = run(a.product, a.qtrack_dir, a.regions_dir, a.imagery, a.association, a.out, a.samples_out)
    for rec, block in doc["summary"].items():
        for band, e in block["by_position_band"].items():
            print(f"{rec} | {band}: used {e['used']} of {e['observations']}, anomaly {e['anomaly_by_track']['mean']} "
                  f"({e['anomaly_by_year']['low']} to {e['anomaly_by_year']['high']} by year), null {e['null_by_track']['mean']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
