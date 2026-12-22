#!/usr/bin/env python3
"""A catalog of cloud systems detected in GridSat-B1 images, in the two size classes of the
original ISCCP cloud-system files, for fields_cloud_systems.py.

Each image is coarsened by block means to about 0.28 degrees, near the ISCCP sampling, and
cold-cloud systems are detected there by the project's existing detector (connected pixels
at or below 245 K, sized by equivalent radius). Two classes are kept, following the
definitions the original files were made with. SMALL is a radius of 50 to 100 km. LARGE is
a radius above 100 km with at least one pixel at or below 220 K. No system is linked from
one image to the next, because the counts need none.

An image counts as OBSERVED when at least four fifths of its pixels between 30 W and 50 E
and between the equator and 25 N are valid. An image that is not observed gives no systems
and is listed as such, so that it is never read as an image without convection.

That rule is about the broad sector and says nothing of one count window. So for every
observed image the catalog also keeps its LOCAL COVERAGE, the share of valid pixels in each
half-degree column of longitude between 2.5 and 17.5 N, which is the count band of
fields_cloud_systems.py widened by 2.5 degrees on each side. A reader can then ask of any
window whether the satellite saw it. Scheduled images that are missing as files and images
that fail the observed rule are counted separately.

The 2005 season is never opened.

    python3 scripts/gridsat_cs_catalog.py --imagery <dir of gridsat_YYYYMMDDHH.nc> --out <npz>
"""
import argparse
import datetime as dt
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "src"))

import fields_cloud_systems as K  # noqa: E402
import fields_storm_association as F  # noqa: E402
from aew.data import gridsat_track as T  # noqa: E402

FACTOR = 4
SHIELD_K, CORE_K = 245.0, 220.0
SMALL_KM, LARGE_KM = (50.0, 100.0), 100.0
MIN_VALID = 0.8
HOURS = (0, 6, 12, 18)
COVER_MARGIN = 2.5
COVER_LAT = (K.LAT_BAND[0] - COVER_MARGIN, K.LAT_BAND[1] + COVER_MARGIN)
COVER_EDGES = np.arange(-40.0, 60.0 + 1e-9, 0.5)


def block_mean(tb, factor=FACTOR):
    """Mean of the valid pixels in each factor-by-factor block, the trailing edge trimmed, a
    block with no valid pixel left missing."""
    nr, nc = (tb.shape[0] // factor) * factor, (tb.shape[1] // factor) * factor
    blocks = tb[:nr, :nc].reshape(nr // factor, factor, nc // factor, factor)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(blocks, axis=(1, 3))


def block_coords(coord, factor=FACTOR):
    n = (coord.size // factor) * factor
    return coord[:n].reshape(n // factor, factor).mean(axis=1)


def read_image(path):
    """Brightness temperature in kelvin with missing pixels as NaN, and the coordinates. The
    counts are decoded here by hand from the scale, the offset and the fill value. The
    library's own masking also applies the file's valid range, which is written in kelvin
    while the stored counts are not, and that masks almost every pixel."""
    import netCDF4 as nc
    with nc.Dataset(path) as d:
        v = d.variables["irwin_cdr"]
        v.set_auto_maskandscale(False)
        raw = np.asarray(v[0])
        fill = getattr(v, "_FillValue", None)
        scale, offset = float(getattr(v, "scale_factor", 1.0)), float(getattr(v, "add_offset", 0.0))
        lat = np.asarray(d.variables["lat"][:], float)
        lon = np.asarray(d.variables["lon"][:], float)
    tb = raw.astype(float) * scale + offset
    if fill is not None:
        tb[raw == fill] = np.nan
    return tb, lat, lon


def coverage_columns(tb, lat, lon):
    """The share of valid pixels in each half-degree column of longitude between the latitudes
    of COVER_LAT, both included. A column that holds no pixel is NaN."""
    rows = (lat >= COVER_LAT[0]) & (lat <= COVER_LAT[1])
    n = COVER_EDGES.size - 1
    inside = (lon >= COVER_EDGES[0]) & (lon < COVER_EDGES[-1])
    k = np.searchsorted(COVER_EDGES, lon[inside], side="right") - 1
    valid = np.isfinite(tb[rows][:, inside]).sum(axis=0)
    total = np.bincount(k, minlength=n) * int(rows.sum())
    good = np.bincount(k, weights=valid, minlength=n)
    return np.where(total > 0, good / np.maximum(total, 1), np.nan)


def systems_of(tb, lat, lon):
    """(lat, lon, radius_km, min_tb, class) of the systems of one image, and whether the
    image is observed."""
    west, east, south, north = K.OBSERVED_BOX
    box = tb[np.ix_((lat >= south) & (lat <= north), (lon >= west) & (lon <= east))]
    observed = bool(box.size and np.isfinite(box).mean() >= MIN_VALID)
    if not observed:
        return [], False
    coarse = block_mean(tb)
    _labels, props = T.detect_frame(coarse, block_coords(lat), block_coords(lon), shield=SHIELD_K, core=CORE_K)
    out = []
    for p in props.values():
        r = p["radius_km"]
        if SMALL_KM[0] <= r <= SMALL_KM[1]:
            out.append((p["lat"], p["lon"], r, p["min_tb"], "small"))
        elif r > LARGE_KM and p["has_core"]:
            out.append((p["lat"], p["lon"], r, p["min_tb"], "large"))
    return out, True


def build(imagery, years, out_path, months=K.MONTHS):
    F.refuse_held_out(years)
    rows, observed_slots, cover, missing_files, unobserved = [], [], [], 0, 0
    for y in years:
        day = dt.datetime(y, months[0], 1)
        while day.month in months:
            for h in HOURS:
                path = os.path.join(imagery, f"gridsat_{y:04d}{day.month:02d}{day.day:02d}{h:02d}.nc")
                if not os.path.exists(path):
                    missing_files += 1
                    continue
                tb, lat, lon = read_image(path)
                found, observed = systems_of(tb, lat, lon)
                if not observed:
                    unobserved += 1
                    continue
                cover.append(coverage_columns(tb, lat, lon))
                t = F.day(y, day.month, day.day, h)
                observed_slots.append(K.slot_at(y, day.month, day.day, h))
                rows += [(t,) + s for s in found]
            day += dt.timedelta(days=1)
        print(f"{y}: {len(rows)} systems so far", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(out_path, time_days=np.array([r[0] for r in rows]), lat=np.array([r[1] for r in rows]),
                        lon=np.array([r[2] for r in rows]), radius_km=np.array([r[3] for r in rows]),
                        min_tb=np.array([r[4] for r in rows]), cls=np.array([r[5] for r in rows]),
                        observed_slots=np.array(observed_slots, np.int64),
                        coverage=np.array(cover, np.float32).reshape(len(observed_slots), COVER_EDGES.size - 1),
                        coverage_edges=COVER_EDGES, coverage_lat=np.array(COVER_LAT),
                        missing_files=np.array(missing_files), unobserved_images=np.array(unobserved))
    return {"systems": len(rows), "observed_images": len(observed_slots), "missing_files": missing_files, "unobserved_images": unobserved}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--imagery", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    years = [y for y in range(1984, 2008) if y not in F.HELD_OUT]
    print(build(a.imagery, years, a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
