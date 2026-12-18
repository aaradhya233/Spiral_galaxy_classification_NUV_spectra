"""Make SkyView-identical 300x300 NUV images locally from GALEX Atlas tiles.

SkyView builds its "GALEX Near UV" image by nearest-neighbour resampling of the Atlas
intensity map (h_<id>-nd-int.fits.gz) onto a 300x300 TAN grid with 1.5"/pixel centred on
the galaxy. Doing the same here takes milliseconds instead of ~1 min per SkyView request.
"""
import re

import numpy as np
import requests
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS

from . import config

ATLAS_URL = "https://archive.stsci.edu/missions/hlsp/galex_atlas/{id}/"
PIXEL_DEG = 0.00041666666
NPIX = 300


def atlas_path(atlas_id: str):
    return config.DATA / "atlas_nuv" / f"{atlas_id}.fits.gz"


def fetch_atlas(atlas_id: str) -> str:
    """Download one Atlas NUV intensity map. Large galaxies use short names (h_m31-...), so read the listing."""
    path = atlas_path(atlas_id)
    if path.exists() and path.stat().st_size > 0:
        return "cached"
    folder = ATLAS_URL.format(id=atlas_id)
    r = requests.get(folder + f"h_{atlas_id}-nd-int.fits.gz", timeout=300)
    if r.status_code == 404:
        hit = re.search(r'href="([^"]*-nd-int\.fits\.gz)"', requests.get(folder, timeout=60).text)
        if not hit:
            return "missing"
        r = requests.get(folder + hit.group(1).split("/")[-1], timeout=600)
    if r.status_code != 200:
        return f"HTTP {r.status_code}"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(r.content)
    return "ok"


def target_wcs(ra_deg: float, dec_deg: float, npix: int = NPIX) -> WCS:
    w = WCS(naxis=2)
    w.wcs.ctype = ["RA---TAN", "DEC--TAN"]
    w.wcs.crval = [ra_deg, dec_deg]
    w.wcs.crpix = [npix / 2 + 0.5, npix / 2 + 0.5]
    w.wcs.cdelt = [-PIXEL_DEG, PIXEL_DEG]
    return w


def resample_nearest(tile: np.ndarray, tile_wcs: WCS, out_wcs: WCS, npix: int = NPIX) -> np.ndarray:
    """SkyView's NNSampler: each output pixel takes the value of the input pixel its centre falls in."""
    yy, xx = np.mgrid[0:npix, 0:npix]
    world = out_wcs.pixel_to_world(xx, yy)
    ix, iy = tile_wcs.world_to_pixel(world)
    ix, iy = np.floor(ix + 0.5).astype(int), np.floor(iy + 0.5).astype(int)
    ok = (ix >= 0) & (iy >= 0) & (ix < tile.shape[1]) & (iy < tile.shape[0])
    out = np.zeros((npix, npix), dtype=np.float32)  # SkyView fills off-tile pixels with 0
    out[ok] = tile[iy[ok], ix[ok]]
    return out


def skyview_like(atlas_id: str, ra_deg: float, dec_deg: float, npix: int = NPIX):
    with fits.open(atlas_path(atlas_id)) as h:
        tile, tw = h[0].data.astype(np.float32), WCS(h[0].header)
    ow = target_wcs(ra_deg, dec_deg, npix)
    return resample_nearest(np.nan_to_num(tile), tw, ow, npix), ow


def radec_deg(ra: str, dec: str):
    c = SkyCoord(ra, dec, unit=("hourangle", "deg"))
    return c.ra.deg, c.dec.deg
