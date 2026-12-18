"""Can a person see the galaxy's shape in this NUV image? Label-blind image measurements used to drop cutouts.

For each galaxy (raw hips2fits image, same centre and crop as galaxybars.prepare):
  vis_snr     peak of the PSF-smoothed image near the centre, in units of the smoothed background noise
  det_r_fwhm  radius of the detected galaxy (>= 2 sigma, connected to the centre) in GALEX resolution elements
              (FWHM 5.3"); a bar needs several resolution elements to be visible
  det_area_beams  detected area in PSF beams
  comp_flux   flux of the brightest OTHER source inside the crop (half-width 1.4 r), relative to the target's flux
  comp_peak   its peak brightness relative to the target's peak
  overflow    detected target radius / catalogue radius (>> 1: a neighbour has merged into the target)
"""
import numpy as np
from scipy.ndimage import gaussian_filter, label

from .preprocess import background, galaxy_radius, recentre

FWHM_ARCSEC = 5.3


def measure(raw, scale_arcsec, size_r_arcsec=None, r_bounds=None):
    img = np.nan_to_num(raw.astype(np.float32), nan=0.0)
    bg, noise = background(img)
    r = galaxy_radius(img, bg, noise, min_r=8)
    if r_bounds is not None:
        r = int(np.clip(r, *r_bounds))
    cy, cx = recentre(img, bg, r, img.shape[0] / 2 - 0.5, img.shape[1] / 2 - 0.5)
    sig = max(FWHM_ARCSEC / 2.355 / scale_arcsec, 0.8)  # PSF sigma in pixels
    sm = gaussian_filter(img - bg, sig)
    h, w = img.shape
    e = min(40, h // 8)
    corners = np.concatenate([sm[:e, :e].ravel(), sm[:e, -e:].ravel(), sm[-e:, :e].ravel(), sm[-e:, -e:].ravel()])
    med = np.median(corners)
    nsm = 1.4826 * np.median(np.abs(corners - med)) + 1e-12
    yy, xx = np.mgrid[0:h, 0:w]
    dist = np.hypot(yy - cy, xx - cx)
    near = dist < max(0.3 * r, 3)
    vis = float((sm[near].max() - med) / nsm)
    lab, n = label((sm - med) > 2 * nsm)
    tid = lab[int(round(cy)), int(round(cx))]
    if tid == 0:  # centre pixel below 2 sigma: take the region with the most pixels near the centre
        ids, cnt = np.unique(lab[near & (lab > 0)], return_counts=True)
        tid = ids[np.argmax(cnt)] if len(ids) else 0
    out = dict(vis_snr=vis, det_r_fwhm=0.0, det_area_beams=0.0, comp_flux=0.0, comp_peak=0.0, overflow=np.nan)
    if tid == 0:
        return out
    tmask = lab == tid
    det_r = np.percentile(dist[tmask], 95)
    beam = 1.133 * (FWHM_ARCSEC / scale_arcsec) ** 2
    out["det_r_fwhm"] = float(det_r * scale_arcsec / FWHM_ARCSEC)
    out["det_area_beams"] = float(tmask.sum() / beam)
    tflux, tpeak = float((sm - med)[tmask].sum()), float((sm - med)[tmask & near].max())
    search = (np.abs(yy - cy) < 1.4 * r) & (np.abs(xx - cx) < 1.4 * r)  # the square cutout itself
    best_f, best_p = 0.0, 0.0
    for i in np.unique(lab[search & (lab > 0)]):
        if i == tid:
            continue
        m = lab == i
        best_f = max(best_f, float((sm - med)[m].sum()) / (tflux + 1e-12))
        best_p = max(best_p, float((sm - med)[m].max()) / (tpeak + 1e-12))
    out["comp_flux"], out["comp_peak"] = best_f, best_p
    if size_r_arcsec and np.isfinite(size_r_arcsec):
        out["overflow"] = float(det_r * scale_arcsec / size_r_arcsec)
    return out
