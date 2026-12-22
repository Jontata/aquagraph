"""Shared helpers for the fetch scripts: area, API key, HTTP with retries and paged WFS requests."""

import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = REPO_ROOT / "data"
DEFAULT_BBOX = (545400, 6288500, 556900, 6310900)
CRS_URN = "urn:ogc:def:crs:EPSG::25832"
TIMEOUT_SECONDS = 300
MAX_ATTEMPTS = 6
BACKOFF_SECONDS = 10
CHUNK_BYTES = 1024 * 1024


def datafordeler_api_key() -> str:
    key = os.environ.get("DATAFORDELER_API_KEY")
    env_file = REPO_ROOT / ".env"
    if not key and env_file.exists():
        for line in env_file.read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() == "DATAFORDELER_API_KEY":
                key = value.strip().strip("\"'")
    if not key:
        sys.exit(f"Set DATAFORDELER_API_KEY in the environment or in {env_file}")
    return key


def with_retries(action, label: str):
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return action()
        except OSError as error:
            if attempt == MAX_ATTEMPTS:
                raise
            print(f"retry {attempt}/{MAX_ATTEMPTS - 1} {label}: {error}", file=sys.stderr)
            retry_after = getattr(error, "headers", None) and error.headers.get("Retry-After")
            time.sleep(int(retry_after) if retry_after and retry_after.isdigit() else BACKOFF_SECONDS * 2 ** (attempt - 1))


def get_bytes(url: str, params: dict) -> bytes:
    def request():
        with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=TIMEOUT_SECONDS) as response:
            return response.read()
    return with_retries(request, url)


def get_json(url: str, params: dict) -> dict:
    return json.loads(get_bytes(url, params))


def post_json(url: str, params: dict, body: dict) -> dict:
    def request():
        post = urllib.request.Request(f"{url}?{urllib.parse.urlencode(params)}", json.dumps(body).encode(),
                                      {"Content-Type": "application/json"})
        with urllib.request.urlopen(post, timeout=TIMEOUT_SECONDS) as response:
            return json.load(response)
    return with_retries(request, url)


def download_file(url: str, params: dict, target: Path, expected_bytes: int) -> None:
    partial = target.with_name(target.name + ".part")

    def request():
        with urllib.request.urlopen(f"{url}?{urllib.parse.urlencode(params)}", timeout=TIMEOUT_SECONDS) as response, \
                partial.open("wb") as file:
            while chunk := response.read(CHUNK_BYTES):
                file.write(chunk)
        if partial.stat().st_size != expected_bytes:
            raise OSError(f"got {partial.stat().st_size} bytes, expected {expected_bytes}")

    with_retries(request, target.name)
    partial.replace(target)


def wfs_features(url: str, layer: str, bbox, page_size: int, sort_by: str | None = None, **params) -> list[dict]:
    """Paging needs a stable order: a unique sort_by field, or None where GeoServer sorts by primary key."""
    if sort_by:
        params["sortBy"] = sort_by
    features = []
    while True:
        page = get_json(url, {
            "service": "WFS", "version": "2.0.0", "request": "GetFeature", "typeNames": layer,
            "bbox": ",".join(map(str, bbox)) + f",{CRS_URN}", "srsName": CRS_URN,
            "outputFormat": "application/json", "count": page_size, "startIndex": len(features), **params,
        })
        features += page["features"]
        if len(page["features"]) < page_size:
            return features


def save_geojson(features: list[dict], target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    collection = {"type": "FeatureCollection", "crs": {"type": "name", "properties": {"name": CRS_URN}},
                  "features": features}
    target.write_text(json.dumps(collection), encoding="utf-8")
    print(f"{target.parent.name}/{target.name}: {len(features)} features")
