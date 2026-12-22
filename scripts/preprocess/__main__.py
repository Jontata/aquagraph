"""Preprocessing steps run by hand.

    python scripts/preprocess paved [--orthophoto PATH] [--geodanmark PATH] [--output PATH]
    python scripts/preprocess buildings [--bbr PATH] [--geodanmark PATH] [--output PATH]
    python scripts/preprocess crossings DEM [--geodanmark PATH] [--csv PATH]

paved: classify the whole orthophoto into paved polygons (~100 s for the 11.5 x 22.4 km area) and write them to
data/land_surface/paved.gpkg, which build_inputs(paved=...) and the RL environment read per study area.
The output must not exist yet; delete it to rebuild after refetching the orthophoto or GeoDanmark.

buildings: match BBR buildings to GeoDanmark footprints, price their flood damage and mark the footprints that the
height data has no building on, into data/land_surface/buildings.gpkg, which the RL environment and the explorer read.
The output is replaced; run it again after refetching BBR, GeoDanmark or the elevation.

crossings: check a finished DEM for stream crossings that roads or railways still dam, ranked by the stream length
behind them. Run it after building a DEM or refetching GeoDanmark.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/, for the preprocess package
from preprocess.bbr import write_priced_buildings  # noqa: E402
from preprocess.orthophoto_paved import write_paved_layer  # noqa: E402
from preprocess.stream_crossings import OPEN_M, check_crossings  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data"
GEODANMARK = DATA / "land_surface/geodanmark.gpkg"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
steps = parser.add_subparsers(dest="step", required=True)
paved = steps.add_parser("paved")
paved.add_argument("--orthophoto", type=Path, default=DATA / "imagery/orthophoto.tif")
paved.add_argument("--geodanmark", type=Path, default=GEODANMARK)
paved.add_argument("--output", type=Path, default=DATA / "land_surface/paved.gpkg")
buildings = steps.add_parser("buildings")
buildings.add_argument("--bbr", type=Path, default=DATA / "land_surface/bbr.json")
buildings.add_argument("--geodanmark", type=Path, default=GEODANMARK)
buildings.add_argument("--output", type=Path, default=DATA / "land_surface/buildings.gpkg")
crossings = steps.add_parser("crossings")
crossings.add_argument("dem", type=Path)
crossings.add_argument("--geodanmark", type=Path, default=GEODANMARK)
crossings.add_argument("--csv", type=Path, help="write every crossing to this CSV")
args = parser.parse_args()

start = time.perf_counter()
if args.step == "paved":
    write_paved_layer(args.orthophoto, args.geodanmark, args.output)
    print(f"wrote {args.output} in {time.perf_counter() - start:.0f} s")
elif args.step == "buildings":
    priced = write_priced_buildings(
        args.bbr, args.geodanmark, DATA / "elevation/terrain.tif", DATA / "elevation/surface.tif", args.output,
    )
    missing = priced[~priced.has_wall]
    print(f"wrote {args.output} in {time.perf_counter() - start:.0f} s: {len(priced)} buildings, "
          f"{priced.damage_dkk.sum() / 1e6:.1f} MDKK; {len(missing)} not in the height data, "
          f"{missing.damage_dkk.sum() / 1e6:.1f} MDKK")
else:
    table = check_crossings(args.dem, args.geodanmark)
    if args.csv:
        table.to_csv(args.csv, index=False)
    blocked = table[~table.is_open].sort_values("upstream_km", ascending=False)
    print(f"{len(table)} stream crossings, {len(blocked)} dammed by more than {OPEN_M} m "
          f"({time.perf_counter() - start:.0f} s)")
    if not blocked.empty:
        print(blocked.drop(columns="is_open").to_string(index=False))
