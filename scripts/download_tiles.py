"""Download real satellite (Esri World Imagery JPEG) and OSM map tiles for offline use."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

# Ensure project root is importable when invoked as a standalone script
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from backend import config, paths  # noqa: E402

TILE_SOURCES: Dict[str, Dict[str, str]] = {
    "sat": {
        "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        "ext": "jpg",
    },
    "osm": {
        "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        "ext": "png",
    },
}

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
REQUEST_TIMEOUT_SEC = 20
MAX_RETRIES = 3
MAX_WORKERS = 4
MIN_JPEG_BYTES = 4096
JPEG_MAGIC = b"\xff\xd8\xff"
PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def is_valid_tile_bytes(source: str, data: bytes) -> bool:
    """Validate downloaded bytes match expected magic header and minimum size."""
    if source == "sat":
        return data.startswith(JPEG_MAGIC) and len(data) > MIN_JPEG_BYTES
    if source == "osm":
        return data.startswith(PNG_MAGIC) and len(data) > 512
    return len(data) > 0


def is_valid_tile_file(source: str, path: Path) -> bool:
    """Return True if an existing file on disk is a valid cached tile for source."""
    if not path.is_file():
        return False
    size = path.stat().st_size
    if source == "sat":
        if size <= MIN_JPEG_BYTES:
            return False
        with path.open("rb") as fh:
            return fh.read(3) == JPEG_MAGIC
    if source == "osm":
        if size <= 512:
            return False
        with path.open("rb") as fh:
            return fh.read(8) == PNG_MAGIC
    return size > 0


def cleanup_sat_placeholders(sat_dir: Path) -> int:
    """Remove legacy .png placeholders or invalid/truncated files under data/tiles/sat."""
    if not sat_dir.exists():
        return 0
    removed = 0
    for fpath in list(sat_dir.rglob("*")):
        if not fpath.is_file():
            continue
        if fpath.suffix.lower() != ".jpg" or not is_valid_tile_file("sat", fpath):
            try:
                fpath.unlink()
                removed += 1
            except OSError:
                pass
    return removed


def deg2num(lat_deg: float, lon_deg: float, zoom: int) -> Tuple[int, int]:
    """Convert (lat, lon) in degrees to Slippy Map tile (x, y) at given zoom."""
    lat_rad = math.radians(lat_deg)
    n = 2.0 ** zoom
    xtile = int((lon_deg + 180.0) / 360.0 * n)
    ytile = int((1.0 - math.asinh(math.tan(lat_rad)) / math.pi) / 2.0 * n)
    return xtile, ytile


def padded_bounds(pad_frac: float = 0.15) -> Tuple[float, float, float, float]:
    """Return (south, north, west, east) expanded by pad_frac on each side."""
    south, north, west, east = config.BOUNDS
    dlat = (north - south) * pad_frac
    dlon = (east - west) * pad_frac
    return (south - dlat, north + dlat, west - dlon, east + dlon)


def iter_tile_coords(
    bounds: Tuple[float, float, float, float], min_zoom: int, max_zoom: int
) -> Iterable[Tuple[int, int, int]]:
    """Yield (z, x, y) tiles covering bounds across zoom levels."""
    south, north, west, east = bounds
    for z in range(min_zoom, max_zoom + 1):
        x0, y0 = deg2num(north, west, z)
        x1, y1 = deg2num(south, east, z)
        x_min, x_max = min(x0, x1), max(x0, x1)
        y_min, y_max = min(y0, y1), max(y0, y1)
        for x in range(x_min, x_max + 1):
            for y in range(y_min, y_max + 1):
                yield z, x, y


def _fetch_single_tile(
    source: str,
    url_template: str,
    ext: str,
    z: int,
    x: int,
    y: int,
    tiles_dir: Path,
    timeout_sec: int,
    retries: int,
    backoff_sec: float,
) -> Tuple[str, int, str]:
    """Download one tile with retries + backoff and magic-byte/size validation."""
    out_path = tiles_dir / source / str(z) / str(x) / f"{y}.{ext}"
    if is_valid_tile_file(source, out_path):
        return "skipped", out_path.stat().st_size, ""

    # Remove invalid partial file if present before re-downloading
    if out_path.exists():
        try:
            out_path.unlink()
        except OSError:
            pass

    url = url_template.format(z=z, x=x, y=y)
    last_err = "unknown error"

    for attempt in range(retries + 1):
        if attempt > 0:
            time.sleep(backoff_sec * (2 ** (attempt - 1)))
        req = urllib.request.Request(
            url,
            headers={
                "User-Agent": USER_AGENT,
                "Accept": "image/jpeg,image/png,image/*,*/*;q=0.8",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
                data = resp.read()
            if not is_valid_tile_bytes(source, data):
                last_err = (
                    f"invalid {source} tile payload "
                    f"(len={len(data)}, magic={data[:4].hex() if data else 'empty'})"
                )
                continue
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = out_path.with_suffix(f".{ext}.tmp")
            tmp_path.write_bytes(data)
            tmp_path.replace(out_path)
            return "downloaded", len(data), ""
        except Exception as exc:
            last_err = f"{type(exc).__name__}: {exc}"

    return "failed", 0, f"{source}/{z}/{x}/{y}: {last_err}"


def download_tiles(
    sources: Tuple[str, ...] = ("sat",),
    min_zoom: int = 12,
    max_zoom: int = 17,
    pad_frac: float = 0.15,
    timeout_sec: int = REQUEST_TIMEOUT_SEC,
    retries: int = MAX_RETRIES,
    backoff_sec: float = 0.5,
    max_workers: int = MAX_WORKERS,
) -> Dict[str, Any]:
    """Download validated tiles for the simulation area (+15% padding) into data/tiles/<source>/<z>/<x>/<y>.<ext>."""
    paths.ensure_data_dirs()
    workers = max(1, min(int(max_workers), MAX_WORKERS))
    bounds = padded_bounds(pad_frac)
    coords = list(iter_tile_coords(bounds, min_zoom, max_zoom))

    if "sat" in sources:
        removed = cleanup_sat_placeholders(paths.TILES_DIR / "sat")
        if removed:
            print(f"Removed {removed} invalid/placeholder file(s) from {paths.TILES_DIR / 'sat'}")

    tasks: List[Tuple[str, str, str, int, int, int]] = []
    for source in sources:
        cfg = TILE_SOURCES.get(source)
        if not cfg:
            print(f"Unknown source: {source}")
            continue
        for z, x, y in coords:
            tasks.append((source, cfg["url"], cfg["ext"], z, x, y))

    total = len(tasks)
    print(f"Target bounds (padded +{int(pad_frac * 100)}%): {bounds}", flush=True)
    print(
        f"Downloading tiles ({', '.join(sources)}) across zooms {min_zoom}-{max_zoom}: "
        f"{total} tiles (max_workers={workers}, timeout={timeout_sec}s, retries={retries})",
        flush=True,
    )

    downloaded = 0
    skipped = 0
    failed = 0
    total_bytes = 0
    downloaded_bytes = 0
    done_count = 0
    lock = threading.Lock()
    t0 = time.perf_counter()

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(
                _fetch_single_tile,
                src,
                url_tpl,
                ext,
                z,
                x,
                y,
                paths.TILES_DIR,
                timeout_sec,
                retries,
                backoff_sec,
            )
            for (src, url_tpl, ext, z, x, y) in tasks
        ]
        for fut in as_completed(futures):
            status, nbytes, err_msg = fut.result()
            with lock:
                done_count += 1
                total_bytes += nbytes
                if status == "downloaded":
                    downloaded += 1
                    downloaded_bytes += nbytes
                elif status == "skipped":
                    skipped += 1
                else:
                    failed += 1
                    if err_msg:
                        print(f"Failed {err_msg}", flush=True)
                if done_count % 200 == 0 or done_count == total:
                    elapsed = time.perf_counter() - t0
                    print(
                        f"Progress: {done_count}/{total} "
                        f"(downloaded={downloaded}, skipped={skipped}, failed={failed}, "
                        f"{elapsed:.1f}s)",
                        flush=True,
                    )

    total_mb = total_bytes / (1024.0 * 1024.0)
    downloaded_mb = downloaded_bytes / (1024.0 * 1024.0)
    print(
        f"Done. Downloaded: {downloaded} ({downloaded_mb:.2f} MB), "
        f"Skipped: {skipped}, Failed: {failed}, Total MB: {total_mb:.2f} MB",
        flush=True,
    )
    return {
        "downloaded": downloaded,
        "skipped": skipped,
        "failed": failed,
        "downloaded_mb": round(downloaded_mb, 3),
        "total_mb": round(total_mb, 3),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Download offline map tiles for Fireline.")
    parser.add_argument("--min-zoom", type=int, default=12)
    parser.add_argument("--max-zoom", type=int, default=17)
    parser.add_argument("--timeout", type=int, default=REQUEST_TIMEOUT_SEC)
    parser.add_argument("--retries", type=int, default=MAX_RETRIES)
    parser.add_argument("--backoff", type=float, default=0.5)
    parser.add_argument("--workers", type=int, default=MAX_WORKERS)
    parser.add_argument("--sources", nargs="+", default=["sat"])
    args = parser.parse_args(argv)

    summary = download_tiles(
        sources=tuple(args.sources),
        min_zoom=args.min_zoom,
        max_zoom=args.max_zoom,
        timeout_sec=args.timeout,
        retries=args.retries,
        backoff_sec=args.backoff,
        max_workers=args.workers,
    )
    if summary["failed"] > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
