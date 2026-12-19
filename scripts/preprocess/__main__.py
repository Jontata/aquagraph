"""One-off preprocessing steps whose results are kept in data/.

    python scripts/preprocess paved [--orthophoto PATH] [--geodanmark PATH] [--output PATH]

paved: classify the whole orthophoto into paved polygons (~100 s for the 11.5 x 22.4 km area) and write them to
data/land_surface/paved.gpkg, which build_inputs(paved=...) and the RL environment read per study area.
The output must not exist yet; delete it to rebuild after refetching the orthophoto or GeoDanmark.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/, for the preprocess package
from preprocess.orthophoto_paved import write_paved_layer  # noqa: E402

DATA = Path(__file__).resolve().parents[2] / "data"

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("step", choices=["paved"])
parser.add_argument("--orthophoto", type=Path, default=DATA / "imagery/orthophoto.tif")
parser.add_argument("--geodanmark", type=Path, default=DATA / "land_surface/geodanmark.gpkg")
parser.add_argument("--output", type=Path, default=DATA / "land_surface/paved.gpkg")
args = parser.parse_args()

start = time.perf_counter()
write_paved_layer(args.orthophoto, args.geodanmark, args.output)
print(f"wrote {args.output} in {time.perf_counter() - start:.0f} s")
