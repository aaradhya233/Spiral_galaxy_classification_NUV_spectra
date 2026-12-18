"""Download GALEX NUV images from NASA SkyView's batch interface (no browser automation needed).

Same request as the original Selenium notebook: survey "GALEX Near UV", SkyView defaults
(300x300 pixels, 0.125 deg field, nearest-neighbour resampling of the GALEX Atlas tiles).
Already-downloaded files are skipped, so the command can be re-run after an interruption.
"""
import time
from concurrent.futures import ThreadPoolExecutor

import requests

from . import config
from .catalog import file_stem, load_galaxies

SKYVIEW = "https://skyview.gsfc.nasa.gov/current/cgi/runquery.pl"


def fetch_one(name: str, out_dir=config.SKYVIEW_DIR) -> str:
    path = out_dir / f"{file_stem(name)}.fits"
    if path.exists() and path.stat().st_size > 100_000:
        return "cached"
    for attempt in range(3):
        try:
            r = requests.get(SKYVIEW, params={"Position": name, "Survey": "GALEX Near UV", "Return": "FITS"},
                             timeout=180)
            if r.status_code == 200 and r.content[:6] == b"SIMPLE":
                path.write_bytes(r.content)
                return "ok"
        except requests.RequestException:
            pass
        time.sleep(5 * (attempt + 1))
    return "failed"


def download_all(workers: int = 4):
    config.SKYVIEW_DIR.mkdir(parents=True, exist_ok=True)
    names = load_galaxies()["name"].tolist()
    with ThreadPoolExecutor(workers) as ex:
        status = list(ex.map(fetch_one, names))
    failed = [n for n, s in zip(names, status) if s == "failed"]
    print(f"{len(names) - len(failed)}/{len(names)} images ready in {config.SKYVIEW_DIR}")
    if failed:
        print("failed (re-run to retry):", failed)
