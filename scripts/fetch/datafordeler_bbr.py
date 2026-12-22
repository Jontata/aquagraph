"""BBR, the Danish building register, from Datafordeler: use code, built area, status and point per building."""

import json
from datetime import datetime, timezone
from pathlib import Path

from shapely.geometry import box

from common import datafordeler_api_key, post_json

URL = "https://graphql.datafordeler.dk/BBR/v3"
PAGE_SIZE = 1000
# Without both times, a building is returned once per historical version.
QUERY = """query($after: String) {
  BBR_Bygning(first: %d, after: $after, registreringstid: "%s", virkningstid: "%s",
              where: {byg404Koordinat: {within: {wkt: "%s", crs: 25832}}}) {
    pageInfo { hasNextPage endCursor }
    nodes {
      id_lokalId status kommunekode byg021BygningensAnvendelse byg041BebyggetAreal
      byg404Koordinat { wkt } byg406Koordinatsystem
    }
  }
}"""


def bbr_buildings(bbox, api_key: str) -> list[dict]:
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    query = QUERY % (PAGE_SIZE, now, now, box(*bbox).wkt)
    buildings, cursor, has_next_page = [], None, True
    while has_next_page:
        answer = post_json(URL, {"apiKey": api_key}, {"query": query, "variables": {"after": cursor}})
        if answer.get("errors"):
            raise RuntimeError(f"BBR query failed: {answer['errors']}")
        page = answer["data"]["BBR_Bygning"]
        buildings += [{**node, "byg404Koordinat": node["byg404Koordinat"]["wkt"]} for node in page["nodes"]]
        has_next_page, cursor = page["pageInfo"]["hasNextPage"], page["pageInfo"]["endCursor"]
    if len({building["id_lokalId"] for building in buildings}) != len(buildings):
        raise RuntimeError("BBR returned several versions of a building.")
    return buildings


def fetch(source: str, bbox, data_dir: Path) -> None:
    buildings = bbr_buildings(bbox, datafordeler_api_key())
    target = data_dir / "land_surface" / "bbr.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(buildings), encoding="utf-8")
    print(f"{target.parent.name}/{target.name}: {len(buildings)} buildings")
