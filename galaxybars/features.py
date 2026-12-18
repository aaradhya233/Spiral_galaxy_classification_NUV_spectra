"""New bar features (v2): deprojected, rotation-invariant, measured ring by ring.

Why: a tilted round disc looks elongated, so a plain m=2 Fourier amplitude mixes up "bar" and
"inclined galaxy"; and features sampled along the image axes miss bars at 45 degrees.

Method (standard in bar studies, e.g. Aguerri et al. 2000; Laurikainen & Salo 2002):
  1. outer-disc axis ratio q and position angle from light-weighted second moments between R50 and R90
  2. deproject: stretch the image along the minor axis by 1/q (q floored at 0.35; edge-on discs flagged)
  3. in rings out to R90 measure Fourier amplitudes A1..A4 relative to A0, and the m=2 phase
  4. a bar = an inner peak of A2 whose phase stays constant over a range of radii, plus an
     isophote-ellipticity peak inside the disc that is misaligned with the outer disc.
Every feature is invariant to rotating or flipping the image.
"""
import cv2
import numpy as np

V2_NAMES = [
    "outer_q", "edge_on", "A2_max", "r_A2max", "A2_mean_inner", "A2_outer", "A2_contrast",
    "A4_at_bar", "phase_const_len", "phase_spread", "e_max_inner", "e_outer", "e_drop",
    "pa_twist", "A1_mean", "A3_mean", "concentration", "gini", "m20", "asym180", "r50_frac", "r90_frac",
]


def _radial(img):
    h, w = img.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = (h - 1) / 2, (w - 1) / 2
    return yy - cy, xx - cx


def light_radii(img, fracs=(0.2, 0.5, 0.8, 0.9)):
    dy, dx = _radial(img)
    r = np.hypot(dx, dy).ravel()
    order = np.argsort(r)
    cum = np.cumsum(img.ravel()[order])
    cum /= cum[-1] + 1e-12
    return [float(r[order][np.searchsorted(cum, f)]) for f in fracs]


def moments_shape(img, mask):
    """Axis ratio q (<=1) and position angle (radians) from light-weighted second moments inside mask."""
    dy, dx = _radial(img)
    w = img * mask
    s = w.sum() + 1e-12
    mxx, myy, mxy = (w * dx * dx).sum() / s, (w * dy * dy).sum() / s, (w * dx * dy).sum() / s
    t = np.sqrt(((mxx - myy) / 2) ** 2 + mxy ** 2)
    lam1, lam2 = (mxx + myy) / 2 + t, (mxx + myy) / 2 - t
    q = np.sqrt(max(lam2, 1e-12) / max(lam1, 1e-12))
    pa = 0.5 * np.arctan2(2 * mxy, mxx - myy)
    return float(q), float(pa)


def deproject(img, q, pa):
    """Rotate the major axis onto x, stretch y by 1/q, rotate back (about the image centre)."""
    h, w = img.shape
    c = ((w - 1) / 2, (h - 1) / 2)
    rot = cv2.getRotationMatrix2D(c, np.degrees(pa), 1.0)
    out = cv2.warpAffine(img, rot, (w, h), flags=cv2.INTER_LINEAR)
    stretch = np.float32([[1, 0, 0], [0, 1 / q, c[1] * (1 - 1 / q)]])
    out = cv2.warpAffine(out, stretch, (w, h), flags=cv2.INTER_LINEAR)
    back = cv2.getRotationMatrix2D(c, -np.degrees(pa), 1.0)
    return cv2.warpAffine(out, back, (w, h), flags=cv2.INTER_LINEAR)


def fourier_profile(img, r_max, n_rings=24):
    dy, dx = _radial(img)
    r, th = np.hypot(dx, dy), np.arctan2(dy, dx)
    edges = np.linspace(2, max(r_max, 6), n_rings + 1)
    rows = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (r >= a) & (r < b)
        I, t = img[m], th[m]
        a0 = I.sum() + 1e-12
        amps = [np.abs((I * np.exp(1j * k * t)).sum()) / a0 for k in (1, 2, 3, 4)]
        phase2 = np.angle((I * np.exp(2j * t)).sum()) / 2
        rows.append(((a + b) / 2, *amps, phase2))
    return np.array(rows)  # columns: r, A1, A2, A3, A4, phase2


def ellipticity_profile(img, r_max, n_rings=12):
    dy, dx = _radial(img)
    r = np.hypot(dx, dy)
    edges = np.linspace(3, max(r_max, 8), n_rings + 1)
    out = []
    for a, b in zip(edges[:-1], edges[1:]):
        q, pa = moments_shape(img, (r >= a) & (r < b) | (r < a))
        out.append(((a + b) / 2, 1 - q, pa))
    return np.array(out)


def _angle_diff(a, b):
    """Difference of two axis angles (period pi), in [0, pi/2]."""
    d = np.abs((a - b) % np.pi)
    return float(min(d, np.pi - d))


def gini(img):
    v = np.sort(img.ravel())
    v = v[v > 0]
    if v.size == 0:
        return 0.0
    n = v.size
    return float((2 * np.sum(np.arange(1, n + 1) * v)) / (n * v.sum()) - (n + 1) / n)


def m20(img):
    """Lotz et al. 2004: second moment of the brightest 20% of light, relative to the total."""
    dy, dx = _radial(img)
    r2 = (dx ** 2 + dy ** 2).ravel()
    v = img.ravel()
    order = np.argsort(v)[::-1]
    cum = np.cumsum(v[order])
    top = order[: np.searchsorted(cum, 0.2 * cum[-1]) + 1]
    return float(np.log10((v[top] * r2[top]).sum() / ((v * r2).sum() + 1e-12) + 1e-12))


def extract(img):
    """img: normalised 224x224 cutout (galaxy centred). Returns dict of V2_NAMES."""
    img = np.clip(np.nan_to_num(img.astype(np.float32)), 0, None)
    h = img.shape[0]
    r20, r50, r80, r90 = light_radii(img)
    dy, dx = _radial(img)
    r = np.hypot(dx, dy)

    q, pa = moments_shape(img, (r >= r50) & (r < r90))
    edge_on = float(q < 0.35)
    dep = deproject(img, max(q, 0.35), pa)

    prof = fourier_profile(dep, r90)
    rr, A1, A2, A3, A4, ph = prof.T
    inner = rr <= 0.8 * r90
    i_max = int(np.argmax(np.where(inner, A2, -1)))
    A2_max = float(A2[i_max])
    A2_outer = float(A2[-3:].mean())

    # phase-constant length: rings around the A2 peak whose m=2 phase stays within 10 degrees
    j, k = i_max, i_max
    while j > 0 and _angle_diff(ph[j - 1], ph[i_max]) < np.radians(10):
        j -= 1
    while k < len(ph) - 1 and _angle_diff(ph[k + 1], ph[i_max]) < np.radians(10):
        k += 1
    phase_len = float((rr[k] - rr[j]) / (r90 + 1e-9))
    seg = ph[max(i_max - 2, 0): i_max + 3]
    phase_spread = float(np.mean([_angle_diff(p, ph[i_max]) for p in seg]))

    ep = ellipticity_profile(dep, r90)
    inner_e = ep[ep[:, 0] <= 0.7 * r90]
    i_e = int(np.argmax(inner_e[:, 1])) if len(inner_e) else 0
    e_max = float(inner_e[i_e, 1]) if len(inner_e) else 0.0
    e_outer = float(ep[-2:, 1].mean())
    pa_twist = _angle_diff(inner_e[i_e, 2], ep[-1, 2]) if len(inner_e) else 0.0

    rot = cv2.rotate(img, cv2.ROTATE_180)
    asym = float(np.abs(img - rot).sum() / (2 * img.sum() + 1e-12))

    return {
        "outer_q": q, "edge_on": edge_on, "A2_max": A2_max, "r_A2max": float(rr[i_max] / (r90 + 1e-9)),
        "A2_mean_inner": float(A2[inner].mean()), "A2_outer": A2_outer, "A2_contrast": A2_max - A2_outer,
        "A4_at_bar": float(A4[i_max]), "phase_const_len": phase_len, "phase_spread": phase_spread,
        "e_max_inner": e_max, "e_outer": e_outer, "e_drop": e_max - e_outer, "pa_twist": pa_twist,
        "A1_mean": float(A1[inner].mean()), "A3_mean": float(A3[inner].mean()),
        "concentration": float(5 * np.log10((r80 + 1e-9) / (r20 + 1e-9))), "gini": gini(img), "m20": m20(img),
        "asym180": asym, "r50_frac": r50 / h, "r90_frac": r90 / h,
    }
