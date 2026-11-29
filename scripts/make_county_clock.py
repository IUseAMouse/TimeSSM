"""Hours each US county's standard time is behind Eastern standard time -> scripts/us_county_clock.csv,
the table `collect_first.buildings_weather` reads to put the weather of a county (kept in its
local standard time) on the clock of the building loads (kept in Eastern standard time for
the whole country).

Not run by the build: the table is committed. To make it again:

    pip install timezonefinder
    # https://www2.census.gov/geo/docs/maps-data/data/gazetteer/2018_Gazetteer/2018_Gaz_counties_national.zip
    python scripts/make_county_clock.py --gazetteer 2018_Gaz_counties_national.txt --out scripts/us_county_clock.csv

A county is given the time zone of its internal point (the Census Bureau's gazetteer); a
county cut by a zone boundary gets the zone of that point. Counties are named as NHGIS names
them in the building data: G, the state code, 0, the county code, 0.
"""
import argparse
import csv
from datetime import datetime
from zoneinfo import ZoneInfo

# Counties of the 2010 census that the 2018 gazetteer names otherwise: old code -> new code.
RENAMED = {"46113": "46102",      # Shannon County, SD -> Oglala Lakota County (2015)
           "02270": "02158",      # Wade Hampton Census Area, AK -> Kusilvak Census Area (2015)
           "51515": "51019"}      # Bedford city, VA -> Bedford County (2013)
WINTER = datetime(2018, 1, 15, 12)    # a day of standard time everywhere


def gisjoin(geoid: str) -> str:
    return f"G{geoid[:2]}0{geoid[2:]}0"


def hours_behind_eastern(zone: str) -> int:
    offset = ZoneInfo(zone).utcoffset(WINTER).total_seconds() / 3600
    if offset != int(offset):
        raise ValueError(f"{zone}: standard time is not a whole number of hours from UTC")
    return int(-5 - offset)


def main():
    from timezonefinder import TimezoneFinder
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gazetteer", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    finder = TimezoneFinder()
    rows = {}
    with open(a.gazetteer, encoding="latin-1") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            r = {k.strip(): v.strip() for k, v in r.items()}
            if r["USPS"] in ("PR", "VI", "GU", "AS", "MP"):
                continue
            zone = finder.timezone_at(lat=float(r["INTPTLAT"]), lng=float(r["INTPTLONG"]))
            if zone is None:
                raise ValueError(f"no time zone at the internal point of {r['GEOID']} {r['NAME']}")
            rows[r["GEOID"]] = (gisjoin(r["GEOID"]), r["USPS"], r["NAME"], zone, hours_behind_eastern(zone))
    for old, new in RENAMED.items():
        g, usps, name, zone, hours = rows[new]
        rows[old] = (gisjoin(old), usps, name + " (as named in 2010)", zone, hours)
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["county", "state", "name", "zone", "hours_behind_eastern"])
        for geoid in sorted(rows):
            w.writerow(rows[geoid])
    print(len(rows), "counties ->", a.out)


if __name__ == "__main__":
    main()
