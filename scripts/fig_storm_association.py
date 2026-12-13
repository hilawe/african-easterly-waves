#!/usr/bin/env python3
"""The storm-association figure for two wave-track records, drawn from the retained records
of fields_storm_association.py and fields_storm_association_null.py.

(a) The share of storms with a candidate track, by where the storm's event lies, for each
record, with the share of moved events marked on every bar. (b) The band of first recorded
longitude of the stored track nearest each storm, as a share of the storms with a
candidate, the tied track first recorded earliest standing for a tied set and a triangle
showing the share when the one first recorded latest stands for it. (c) The share of cohort
tracks carrying the nearness flag, every tied nearest track flagged, by band of first
recorded longitude, with a circle for the earliest-recorded track of each tied set alone, a
triangle for the latest-recorded alone, and the moved-event count marked as a share of the
same cohort.

Every value comes from the two records, which must describe one cohort and one set of storm
events, and the script stops when they do not. One event and one setting are drawn, named in
the call, so that the caption can state them. The figure is drawn at the size it is printed
at, 6.0 by 6.3 inches, with no label under 7 points. The first version was 8.2 inches high
and was reduced to 72 percent on the page, which put its count labels under 5 points.

    python3 scripts/fig_storm_association.py --association <json> --chance <json> --out <pdf or png>
"""
import argparse
import json
import os
import sys

COLORS = {"version_2": "#1f5fa8", "qtrack": "#c8552d"}
LABELS = {"version_2": "version 2", "qtrack": "QTrack"}
RECORDS = ("version_2", "qtrack")
PERIOD = "1981 to 2024"
TITLES = {"a": "Storm events with a candidate track, by position of the event",
          "b": "Where the track nearest each storm event was first recorded",
          "c": "Cohort tracks carrying the nearness flag, by first recorded longitude"}
OTHER_MARKERS = ("o", "^")       # the earliest-recorded and the latest-recorded track of a tied set
STRATA = ("east of 40 W, south of 25 N", "40 to 70 W, south of 25 N", "west of 70 W, south of 25 N",
          "east of 40 W, 25 N or north", "40 to 70 W, 25 N or north", "west of 70 W, 25 N or north")


def panel_values(association, chance, event="first_depression_or_stronger", setting="prototype"):
    """The numbers each panel draws, as plain dicts, so that they can be checked against the
    records without drawing anything."""
    key = f"{event} | {setting}"
    block, null = association["summary"][PERIOD][key], chance["chance"][key]
    bands = association["rules"]["first_longitude_bands"]
    a = []
    for name in STRATA:
        s = block["by_event_stratum"].get(name)
        c = null["by_event_stratum"].get(name)
        if not s:
            continue
        if not c or c["moved_events"] <= 0 or c["moved_events"] % s["storms"]:
            raise SystemExit(f"REFUSED: the moved events of {name!r} are not a whole number of moves of its "
                             f"{s['storms']} storms, so the two records do not describe the same events")
        a.append({"stratum": name, "storms": s["storms"],
                  **{rec: 100.0 * s[rec] / s["storms"] for rec in RECORDS},
                  **{f"{rec}_chance": (100.0 * c[rec] / c["moved_events"] if c and c["moved_events"] else None) for rec in RECORDS}})
    b, c_panel = [], []
    for band in bands:
        row_b, row_c = {"band": band}, {"band": band}
        for rec in RECORDS:
            r = block["by_record"][rec]
            n = block["storms_counted"] - r["no_candidate"]
            first, last = r["nearest_earliest_recorded"]["first_band"][band], r["nearest_latest_recorded"]["first_band"][band]
            row_b[rec] = {"count": first, "of": n, "percent": 100.0 * first / n if n else None,
                          "other_percents": [100.0 * last / n] if n else []}
            sh = r["cohort_flag_share_by_first_band"][band]
            ch = null["by_record"][rec]["cohort_flag_share_by_first_band"][band]
            of = sh["cohort_tracks"]
            if ch["cohort_tracks"] != of:
                raise SystemExit(f"REFUSED: the two records give different cohort sizes for {rec} in {band!r}, "
                                 f"{of} and {ch['cohort_tracks']}")
            singles = [r["cohort_flag_share_sensitivity"][k][band]["flagged"] for k in ("earliest_recorded_only", "latest_recorded_only")]
            row_c[rec] = {"count": sh["flagged"], "of": of, "percent": 100.0 * sh["flagged"] / of if of else None,
                          "other_percents": [100.0 * x / of for x in singles] if of else [],
                          "chance_percent": 100.0 * ch["mean_flagged"] / of if of else None}
        b.append(row_b), c_panel.append(row_c)
    return {"event": event, "setting": setting, "storms_counted": block["storms_counted"], "a": a, "b": b, "c": c_panel}


def render(values, out, size=(6.0, 6.3), dpi=300):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker  # noqa: F401
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    from aew.plotting import panel_label
    plt.rcParams.update({"axes.unicode_minus": False, "axes.labelsize": 7.5, "xtick.labelsize": 7.0, "ytick.labelsize": 7.0,
                         "axes.titlesize": 8.0})
    fig, axes = plt.subplots(3, 1, figsize=size)
    off = {"version_2": -0.2, "qtrack": 0.2}

    def chance_mark(ax, x, y):
        if y is not None:
            ax.plot([x - 0.19, x + 0.19], [y, y], color="black", lw=1.4, solid_capstyle="butt", zorder=3)

    ax = axes[0]
    x = np.arange(len(values["a"]))
    for rec in RECORDS:
        ax.bar(x + off[rec], [row[rec] for row in values["a"]], width=0.4, color=COLORS[rec], label=LABELS[rec])
        for k, row in enumerate(values["a"]):
            chance_mark(ax, x[k] + off[rec], row[f"{rec}_chance"])
    ax.plot([], [], color="black", lw=1.4, label="moved events")
    ax.set_xticks(x)
    ax.set_xticklabels([row["stratum"].replace(", ", "\n") + f"\n{row['storms']} storms" for row in values["a"]], fontsize=7.0)
    ax.set_ylabel("percent of storm events")
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_title(TITLES["a"])
    ax.legend(fontsize=7.0, frameon=False, ncol=3, loc="upper right")
    panel_label(ax, "a", size=10)

    for ax, key, title, ylab, letter in ((axes[1], "b", TITLES["b"], "percent of events with a candidate", "b"),
                                         (axes[2], "c", TITLES["c"], "percent of cohort tracks in band", "c")):
        rows = values[key]
        xb = np.arange(len(rows))
        top = max(r[rec]["percent"] or 0.0 for r in rows for rec in RECORDS)
        for rec in RECORDS:
            pc = [r[rec]["percent"] or 0.0 for r in rows]
            ax.bar(xb + off[rec], pc, width=0.4, color=COLORS[rec], label=LABELS[rec])
            for k, r in enumerate(rows):
                ax.text(xb[k] + off[rec], max([pc[k]] + r[rec]["other_percents"]) + 0.035 * top, f"{r[rec]['count']} of {r[rec]['of']}",
                        ha="center", va="bottom", fontsize=7.0)
                # panel (b) holds one other choice, the latest-recorded track, and panel (c) holds both single choices
                marks = OTHER_MARKERS[-len(r[rec]["other_percents"]):] if r[rec]["other_percents"] else ()
                for mark, y in zip(marks, r[rec]["other_percents"]):
                    ax.plot([xb[k] + off[rec]], [y], mark, ms=3.4, mfc="white", mec="black", mew=0.8, zorder=4)
                if key == "c":
                    chance_mark(ax, xb[k] + off[rec], r[rec]["chance_percent"])
        if key == "c":
            ax.plot([], [], OTHER_MARKERS[0], ms=3.4, mfc="white", mec="black", mew=0.8, label="earliest-recorded only")
        ax.plot([], [], OTHER_MARKERS[1], ms=3.4, mfc="white", mec="black", mew=0.8,
                label="latest-recorded tied track" if key == "b" else "latest-recorded only")
        if key == "c":
            ax.plot([], [], color="black", lw=1.4, label="moved events")
        ax.set_xticks(xb)
        ax.set_xticklabels([r["band"] for r in rows], fontsize=7.5)
        ax.set_xlabel("band of first recorded longitude")
        ax.set_ylabel(ylab)
        # panel (c) has five legend entries, set in two rows so that they clear the panel label
        ax.set_ylim(0, (1.85 if key == "c" else 1.5) * top)
        ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(nbins=5, integer=True))
        ax.set_title(title)
        ax.legend(fontsize=7.0, frameon=False, ncol=3, loc="upper right", columnspacing=0.8, handletextpad=0.4)
        panel_label(ax, letter, size=10)
    fig.tight_layout()
    fmt = os.path.splitext(out)[1].lstrip(".") or "png"
    with open(out, "xb") as fh:                              # never overwritten
        fig.savefig(fh, format=fmt, dpi=dpi)
    plt.close(fig)
    return {"strata": len(values["a"]), "bands": len(values["b"])}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--association", required=True)
    ap.add_argument("--chance", required=True)
    ap.add_argument("--event", default="first_depression_or_stronger")
    ap.add_argument("--setting", default="prototype")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    values = panel_values(json.load(open(a.association)), json.load(open(a.chance)), a.event, a.setting)
    try:
        drawn = render(values, a.out)
    except FileExistsError:
        raise SystemExit(f"REFUSED: {a.out} exists and figures are never overwritten")
    print(f"wrote {a.out}: {drawn}, {values['storms_counted']} storms, {a.event}, {a.setting}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
