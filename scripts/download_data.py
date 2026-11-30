"""Download Sen1Floods11 v1.1 from the public Google Cloud Storage bucket.

Mirrors the bucket layout under the data root so every other script can use
the same relative paths. Files that already exist with the right size are
skipped, so the script can be rerun after an interrupted download.

    python scripts/download_data.py                 # hand-labeled chips (~1.8 GB)
    python scripts/download_data.py --weak          # + weakly labeled S1 chips (~7.4 GB)

Standard library only, so it runs before the environment is set up.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

BUCKET = "sen1floods11"
LIST_URL = f"https://storage.googleapis.com/storage/v1/b/{BUCKET}/o"
FILE_URL = f"https://storage.googleapis.com/{BUCKET}/"

HAND = "v1.1/data/flood_events/HandLabeled/"
WEAK = "v1.1/data/flood_events/WeaklyLabeled/"

GROUPS = {
    "meta": ["v1.1/splits/", "v1.1/Sen1Floods11_Metadata.geojson"],
    "hand": [HAND + d for d in ("S1Hand/", "LabelHand/", "JRCWaterHand/", "S1OtsuLabelHand/")],
    "hand_s2": [HAND + "S2Hand/"],
    "weak": [WEAK + d for d in ("S1Weak/", "S1OtsuLabelWeak/", "S2IndexLabelWeak/")],
    # 25.7 GB and not used by any model in the proposal; opt-in only.
    "weak_s2": [WEAK + "S2Weak/"],
}


def default_root() -> Path:
    return Path(os.environ.get("SEN1FLOODS11_ROOT", Path.home() / "data" / "sen1floods11"))


def list_objects(prefix: str) -> list[tuple[str, int]]:
    """Return (object name, size in bytes) for every object under a prefix."""
    objects, token = [], None
    while True:
        query = {"prefix": prefix, "maxResults": "1000", "fields": "items(name,size),nextPageToken"}
        if token:
            query["pageToken"] = token
        with urllib.request.urlopen(LIST_URL + "?" + urllib.parse.urlencode(query), timeout=60) as resp:
            page = json.load(resp)
        objects += [(item["name"], int(item["size"])) for item in page.get("items", [])]
        token = page.get("nextPageToken")
        if not token:
            return objects


def wanted(name: str) -> bool:
    base = name.rsplit("/", 1)[-1]
    return bool(base) and not base.startswith(".")  # the bucket holds a stray .DS_Store


def fetch(name: str, size: int, root: Path, retries: int = 5) -> int:
    """Download one object. Returns bytes written (0 if it was already there)."""
    dest = root / name
    if dest.exists() and dest.stat().st_size == size:
        return 0
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    url = FILE_URL + urllib.parse.quote(name)
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=120) as resp, open(part, "wb") as out:
                while chunk := resp.read(1 << 20):
                    out.write(chunk)
            if part.stat().st_size != size:
                raise OSError(f"size mismatch for {name}")
            part.replace(dest)
            return size
        except (urllib.error.URLError, OSError, TimeoutError):
            if attempt == retries - 1:
                raise
            time.sleep(2**attempt)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=default_root(), help="data root (default: %(default)s)")
    parser.add_argument("--no-s2", action="store_true", help="skip the hand-labeled Sentinel-2 chips (1.0 GB)")
    parser.add_argument("--weak", action="store_true", help="also fetch weakly labeled S1 chips and labels (7.4 GB)")
    parser.add_argument("--weak-s2", action="store_true", help="also fetch weakly labeled S2 chips (25.7 GB)")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()

    groups = ["meta", "hand"]
    if not args.no_s2:
        groups.append("hand_s2")
    if args.weak:
        groups.append("weak")
    if args.weak_s2:
        groups.append("weak_s2")

    objects: list[tuple[str, int]] = []
    for group in groups:
        for prefix in GROUPS[group]:
            objects += [obj for obj in list_objects(prefix) if wanted(obj[0])]
    total = sum(size for _, size in objects)
    print(f"{len(objects)} files, {total / 1e9:.2f} GB -> {args.root}", flush=True)

    done_bytes, done_files, failed, started = 0, 0, [], time.time()
    with ThreadPoolExecutor(args.workers) as pool:
        futures = {pool.submit(fetch, name, size, args.root): name for name, size in objects}
        for future in as_completed(futures):
            done_files += 1
            try:
                done_bytes += future.result()
            except Exception as exc:  # report every failure at the end rather than stopping
                failed.append((futures[future], repr(exc)))
            if done_files % 500 == 0 or done_files == len(objects):
                rate = done_bytes / 1e6 / max(time.time() - started, 1e-6)
                print(f"  {done_files}/{len(objects)} files, {done_bytes / 1e9:.2f} GB new, {rate:.1f} MB/s", flush=True)

    for name, error in failed:
        print(f"FAILED {name}: {error}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
