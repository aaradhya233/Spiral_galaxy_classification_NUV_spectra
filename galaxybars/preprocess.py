"""From a raw GALEX NUV image to a centred 224 x 224 galaxy cutout.

1. background and noise from sigma-clipped image corners
2. the galaxy: the bright connected region nearest the centre -> radius (90th percentile of its pixels),
   bounded by the catalogue size when one is known (stops the detector from picking a neighbour)
3. re-centred on the galaxy's light (bar measurements are made around the cutout centre)
4. square crop of 2.8 x radius, resized to 224 x 224
5. two stretches: linear (background-subtracted, divided by the peak, nothing clipped at the top) for the bar
   measurements, and asinh for Zoobot (keeps the bright core and the faint disc)
"""
import cv2
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import binary_dilation, gaussian_filter, label, median_filter

from . import config


def background(img):
    h, w = img.shape
    e = min(40, h // 8, w // 8)
    corners = np.concatenate([img[:e, :e].ravel(), img[:e, -e:].ravel(), img[-e:, :e].ravel(), img[-e:, -e:].ravel()])
    _, median, std = sigma_clipped_stats(corners, sigma=2.5, maxiters=5)
    return median, std


def galaxy_radius(img, bg, noise, min_r=8):
    """Radius in pixels of the central object: bright, connected and close to the image centre."""
    cy, cx = img.shape[0] // 2, img.shape[1] // 2
    clean = np.clip(img - bg, 0, None)
    enhanced = (median_filter(clean, 3) + median_filter(clean, 5)) / 2
    mask = enhanced > max(2.5 * noise, np.percentile(enhanced, 75))
    if not mask.any():
        return 50
    labels, n = label(binary_dilation(mask, iterations=2))
    best, best_score = 0, -1.0
    for i in range(1, n + 1):
        region = labels == i
        if region.sum() < 50:
            continue
        ys, xs = np.nonzero(region)
        dist = np.hypot(xs.mean() - cx, ys.mean() - cy)
        score = enhanced[region].sum() / (1 + dist / 10)  # bright and central wins
        if score > best_score:
            best, best_score = i, score
    if best == 0:
        return 50
    ys, xs = np.nonzero(labels == best)
    radius = int(np.percentile(np.hypot(xs - cx, ys - cy), 90))
    return max(min_r, min(radius, min(img.shape) // 2 - 10))


def recentre(img, bg, r, cy, cx, iters=5):
    """Light-weighted centroid inside radius r of a lightly smoothed, background-subtracted image.
    A shift larger than r/4 and 6" means the centroid ran towards a neighbour: keep the catalogue position."""
    sm = gaussian_filter(np.clip(img - bg, 0, None), 1.5)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    y0, x0 = cy, cx
    for _ in range(iters):
        w = sm * (np.hypot(yy - cy, xx - cx) < max(0.5 * r, 4))
        if w.sum() <= 0:
            break
        cy, cx = (w * yy).sum() / w.sum(), (w * xx).sum() / w.sum()
    if np.hypot(cy - y0, cx - x0) > max(0.25 * r, 4):
        return y0, x0
    return cy, cx


def cutout(img, size=config.CUTOUT_SIZE, min_r=8, r_bounds=None):
    """Returns (linear, asinh, radius_px, crop_px, aperture S/N).
    r_bounds=(lo, hi): crop-radius limits in pixels from the catalogue size, when known."""
    img = np.nan_to_num(img.astype(np.float32), nan=0.0)
    bg, noise = background(img)
    r = galaxy_radius(img, bg, noise, min_r=min_r)
    if r_bounds is not None:
        r = int(np.clip(r, *r_bounds))
    cy, cx = recentre(img, bg, r, img.shape[0] / 2 - 0.5, img.shape[1] / 2 - 0.5)
    crop = int(r * 2 * 1.4)
    crop += crop % 2
    crop = max(min(crop, min(img.shape)), 8)
    # sub-pixel crop around (cx, cy); pixels outside the image are filled with the background
    cut = cv2.getRectSubPix(img - bg, (crop, crop), (float(cx), float(cy)), patchType=cv2.CV_32F)
    interp = cv2.INTER_AREA if cut.shape[0] > size else cv2.INTER_LINEAR  # linear: no overshoot rings
    resized = np.clip(cv2.resize(cut, (size, size), interpolation=interp), 0, None)
    linear = resized / (resized.max() + 1e-12)
    st = np.arcsinh(resized / (3 * max(noise, 1e-6)))
    asinh = st / (st.max() + 1e-12)
    yy, xx = np.mgrid[0:img.shape[0], 0:img.shape[1]]
    ap = np.hypot(yy - cy, xx - cx) < r
    snr = float((img[ap] - bg).sum() / (max(noise, 1e-9) * np.sqrt(ap.sum())))
    return linear.astype(np.float32), asinh.astype(np.float32), r, crop, snr


def load_raw(path):
    with fits.open(path) as h:
        return h[0].data.astype(np.float32)
