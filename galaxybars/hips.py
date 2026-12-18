"""Fast GALEX NUV (and DESI Legacy Surveys optical) cutouts from the CDS hips2fits service.

SkyView needs ~1 min per image; hips2fits needs ~2 s. The NUV cutout uses the same grid as the
original project (300x300 pixels, 1.5"/pixel, TAN, north up) from the GALEX GR6/7 NUV HiPS.
On the Atlas galaxies it matches SkyView in flux (median ratio 0.99-1.04) but not pixel for pixel
(different resampling), so check_against_skyview() compares the derived features before use.
"""
import io
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import requests
from astropy.io import fits

HIPS2FITS = "https://alasky.cds.unistra.fr/hips-image-services/hips2fits"
NUV_HIPS = "CDS/P/GALEXGR6_7/NUV"
PIXEL_DEG = 0.00041666666
NPIX = 300


def fetch(ra: float, dec: float, path: Path, hips: str = NUV_HIPS, npix: int = NPIX,
          pixel_deg: float = PIXEL_DEG) -> str:
    """Save one FITS cutout. Skips files that already exist, so runs can be resumed."""
    path = Path(path)
    if path.exists() and path.stat().st_size > 10_000:
        return "cached"
    params = dict(hips=hips, width=npix, height=npix, projection="TAN", fov=npix * pixel_deg,
                  ra=ra, dec=dec, format="fits")
    for attempt in range(4):
        try:
            r = requests.get(HIPS2FITS, params=params, timeout=120)
            if r.status_code == 200 and r.content[:6] == b"SIMPLE":
                data = fits.open(io.BytesIO(r.content))[0].data
                if data is None or not np.isfinite(data).any() or np.nanmax(data) <= 0:
                    return "empty"  # no GALEX coverage here
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(r.content)
                return "ok"
        except requests.RequestException:
            pass
        time.sleep(3 * (attempt + 1))
    return "failed"


def fetch_many(rows, out_dir: Path, workers: int = 6, **kw) -> dict:
    """rows: iterable of (stem, ra, dec). Returns {stem: status}."""
    rows = list(rows)
    with ThreadPoolExecutor(workers) as ex:
        status = list(ex.map(lambda r: fetch(r[1], r[2], Path(out_dir) / f"{r[0]}.fits", **kw), rows))
    return {r[0]: s for r, s in zip(rows, status)}
