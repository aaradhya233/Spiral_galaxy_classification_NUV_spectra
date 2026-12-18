"""Galaxy detection, cropping and normalisation (algorithm of 04_cropped + 03_preprocess, tidied).

1. background + noise from sigma-clipped image corners
2. find the bright connected region nearest the centre -> galaxy radius (90th percentile of its pixels)
3. square cutout of 2.8 x radius around the centre, resized to 224x224
4. min-max normalise between the 1st and 99th percentile
"""
import cv2
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from scipy.ndimage import binary_dilation, label, median_filter

from . import config


def background(img):
    h, w = img.shape
    e = min(40, h // 8, w // 8)
    corners = np.concatenate([img[:e, :e].ravel(), img[:e, -e:].ravel(), img[-e:, :e].ravel(), img[-e:, -e:].ravel()])
    _, median, std = sigma_clipped_stats(corners, sigma=2.5, maxiters=5)
    return median, std


def galaxy_radius(img, bg, noise):
    """Radius in pixels of the central object (same scoring as the original notebook)."""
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
    return max(30, min(radius, min(img.shape) // 2 - 10))


def normalise(img):
    img = np.nan_to_num(img, nan=0.0)
    lo, hi = np.percentile(img, [1, 99])
    return np.clip((img - lo) / (hi - lo + 1e-10), 0, 1)


def make_cutout(img, size=config.CUTOUT_SIZE):
    """Returns (normalised 224x224 cutout, radius_px, crop_px) for a raw SkyView image."""
    img = np.nan_to_num(img.astype(np.float32), nan=0.0)
    bg, noise = background(img)
    r = galaxy_radius(img, bg, noise)
    crop = int(r * 2 * 1.4)
    crop += crop % 2
    crop = min(crop, min(img.shape))
    cy, cx = img.shape[0] // 2, img.shape[1] // 2
    half = crop // 2
    cut = img[cy - half: cy - half + crop, cx - half: cx - half + crop]
    interp = cv2.INTER_AREA if cut.shape[0] > size else cv2.INTER_CUBIC
    resized = cv2.resize(cut, (size, size), interpolation=interp)
    return normalise(resized).astype(np.float32), r, crop


def make_cutout_v3(img, size=config.CUTOUT_SIZE):
    """v3: same centre/radius/crop as make_cutout, but no 1st-99th percentile clip.

    The original stretch flattens the brightest 1% of pixels (median 8% of the central bar zone on the
    Atlas set), i.e. the bar core. Here:
      linear: (img - background) / peak, negatives (noise) set to 0, nothing clipped at the top -> features
      asinh : asinh((img - background) / (3 * noise)) / its peak -> Zoobot embeddings (keeps core + faint disc)
    Upsampling uses linear interpolation (cubic can overshoot and invent ring structure).
    Returns (linear, asinh, radius_px, crop_px).
    """
    img = np.nan_to_num(img.astype(np.float32), nan=0.0)
    bg, noise = background(img)
    r = galaxy_radius(img, bg, noise)
    crop = int(r * 2 * 1.4)
    crop += crop % 2
    crop = min(crop, min(img.shape))
    cy, cx = img.shape[0] // 2, img.shape[1] // 2
    half = crop // 2
    cut = img[cy - half: cy - half + crop, cx - half: cx - half + crop] - bg
    interp = cv2.INTER_AREA if cut.shape[0] > size else cv2.INTER_LINEAR
    resized = np.clip(cv2.resize(cut, (size, size), interpolation=interp), 0, None)
    linear = resized / (resized.max() + 1e-12)
    st = np.arcsinh(resized / (3 * max(noise, 1e-6)))
    asinh = st / (st.max() + 1e-12)
    return linear.astype(np.float32), asinh.astype(np.float32), r, crop


def load_raw(path):
    with fits.open(path) as h:
        return h[0].data.astype(np.float32)
