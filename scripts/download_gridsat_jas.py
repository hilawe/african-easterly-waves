#!/usr/bin/env python
"""Download GridSat-B1 Tb for chosen months of multiple years over the AEW box (S3 + crop).

The defaults are the first download, July to September of 1984 to 2007 at all eight
three-hourly images of a day. The stored tracks hold positions at 0000, 0600, 1200 and 1800
UTC only, so a download for them asks for those four with --hours 0,6,12,18. A file already
on disk is skipped, so a stopped run is started again with the same command.
"""
import argparse
from aew.data.gridsat import HOURS, download_month

ap = argparse.ArgumentParser()
ap.add_argument("--years", default="1984-2007")
ap.add_argument("--months", default="7,8,9")
ap.add_argument("--hours", default=",".join(str(h) for h in HOURS),
                help="the UTC hours of a day to fetch, from the eight the archive holds")
ap.add_argument("--out-dir", default="data/gridsat_jas")
a = ap.parse_args()
if "-" in a.years:
    lo, hi = a.years.split("-"); years = range(int(lo), int(hi) + 1)
else:
    years = [int(y) for y in a.years.split(",")]
months = [int(m) for m in a.months.split(",")]
try:
    hours = tuple(int(h) for h in a.hours.split(","))
except ValueError:
    ap.error(f"--hours takes whole hours separated by commas, got {a.hours!r}")
if len(set(hours)) != len(hours) or not set(hours) <= set(HOURS):
    ap.error(f"--hours takes distinct hours from {HOURS}, got {a.hours}")
total = 0
for y in years:
    for m in months:
        paths = download_month(y, m, out_dir=a.out_dir, hours=hours)
        total += len(paths)
        print(f"{y}-{m:02d}: {len(paths)} files (cumulative {total})", flush=True)
print("DONE", total)
