"""Semi-synthetic NIR spectral benchmark for drain-recovered plastics.

Reference absorbance templates are built from Gaussian bands placed in the
C-H second-overtone (~1130-1215 nm), C-H combination (~1390-1440 nm) and
first-overtone tail (>1600 nm) regions of each class. Items receive
thickness, band-shift, pigment and baseline variability. Field contamination
(surface water film, soil coating), detector noise and instrument
wavelength drift are applied according to the formation model of Eq. (1).
"""
import numpy as np

WL = np.linspace(950.0, 1650.0, 128)
CLASSES = ["PE", "PP", "PET", "PS", "PVC", "OTHER"]

BANDS = {
    "PE":  [(1212, 14, .55), (1392, 10, .35), (1417, 12, .40), (1542, 25, .10), (1728, 28, 1.0), (1765, 25, .80)],
    "PP":  [(1195, 12, .50), (1215, 10, .30), (1393, 12, .55), (1440, 18, .30), (1700, 25, .90), (1730, 25, .60)],
    "PET": [(1130, 14, .35), (1415, 18, .20), (1550, 30, .12), (1660, 15, .90), (1720, 25, .40)],
    "PS":  [(1143, 10, .60), (1215, 15, .20), (1420, 15, .25), (1500, 30, .10), (1680, 12, 1.0)],
    "PVC": [(1190, 18, .25), (1395, 20, .22), (1428, 15, .30), (1716, 28, .70)],
    "OTHER": [(1200, 60, .25), (1450, 55, .35), (1490, 70, .60), (1590, 60, .25)],
}
WATER = [(970, 30, .15), (1190, 35, .25), (1450, 45, 1.30)]


def gauss(c, w, a, shift=0.0, wl=WL):
    return a * np.exp(-0.5 * ((wl - c - shift) / w) ** 2)


def class_template(name, shift=0.0, amp_jit=None, wl=WL):
    s = np.zeros_like(wl)
    for k, (c, w, a) in enumerate(BANDS[name]):
        f = 1.0 if amp_jit is None else amp_jit[k]
        s += gauss(c, w, a * f, shift, wl)
    return s + 0.05


def water_ref(wl=WL, scale=1.0):
    s = np.zeros_like(wl)
    for c, w, a in WATER:
        s += gauss(c, w, a * scale, 0.0, wl)
    return s


def soil_ref(kind, wl=WL):
    """Five soil end-members (field) differing in slope, clay-OH and iron edge."""
    params = [
        (0.95, 0.40, 0.15, 0.20),
        (0.80, 0.25, 0.25, 0.10),
        (1.10, 0.55, 0.08, 0.30),
        (0.70, 0.15, 0.20, 0.05),
        (1.00, 0.45, 0.30, 0.15),
    ][kind]
    lvl, slope, clay, iron = params
    x = (wl - 950.0) / 700.0
    return lvl - slope * x + gauss(1415, 12, clay, 0, wl) + iron * np.exp(-(wl - 950.0) / 60.0)


DOMAINS = {
    # name: (phi_w, phi_s, noise sigma, wavelength shift, detector tilt, field water extras, line-shape sigma nm)
    "S":  ((0.00, 0.05), (0.00, 0.03), 0.006, (0.0, 0.0), 0.00, False, 8.0),
    "T1": ((0.20, 0.60), (0.00, 0.05), 0.012, (0.0, 0.0), 0.00, True, 8.0),
    "T2": ((0.00, 0.10), (0.15, 0.45), 0.012, (0.0, 0.0), 0.00, False, 8.0),
    "T3": ((0.15, 0.55), (0.10, 0.40), 0.018, (-2.0, 2.0), 0.00, True, 8.0),
    "T4": ((0.15, 0.55), (0.10, 0.40), 0.022, (4.0, 7.0), 0.06, True, 11.0),
}


def line_shape(s, sig):
    """Instrument line shape: Gaussian convolution on the 5.5 nm grid."""
    step = WL[1] - WL[0]
    k = np.arange(-12, 13) * step
    g = np.exp(-0.5 * (k / sig) ** 2); g /= g.sum()
    pad = np.pad(s, 12, mode="edge")
    return np.convolve(pad, g, mode="same")[12:-12]


def make_items(rng, n_per_class, phi_w_rng, phi_s_rng, sigma, shift_rng, tilt, field_water=False,
               ls_sigma=8.0, soil_kinds=(0, 1, 2, 3, 4), dark_frac=0.15, film_frac=0.45):
    X, y, xi = [], [], []
    for ci, name in enumerate(CLASSES):
        for _ in range(n_per_class):
            nb = len(BANDS[name])
            amp = 1.0 + 0.08 * rng.standard_normal(nb)
            sh = 3.0 * rng.standard_normal()
            a = class_template(name, sh, amp)
            t = rng.uniform(0.12, 0.40) if rng.random() < film_frac else rng.uniform(0.5, 1.4)   # films vs rigid
            a = t * a
            if name != "OTHER" and rng.random() < dark_frac:       # dark pigment
                a = rng.uniform(0.2, 0.5) * a + rng.uniform(0.3, 0.8)
            pw = rng.uniform(*phi_w_rng)
            ps = rng.uniform(*phi_s_rng)
            k = rng.choice(soil_kinds)
            wat = water_ref(scale=rng.uniform(0.8, 1.2))
            if field_water:   # turbidity slope and biofilm, absent from the lab interferent library
                wat = wat + rng.uniform(0.0, 0.25) * (1650 - WL) / 700 + gauss(1490, 70, rng.uniform(0, 0.2))
            s = (1 - ps) * ((1 - pw) * a + pw * wat) + ps * soil_ref(k)
            s = s * rng.uniform(0.85, 1.15)                       # multiplicative scatter
            s = s + rng.uniform(-0.05, 0.05) + rng.uniform(-0.03, 0.03) * (WL - 1300) / 350
            # instrument: wavelength drift and detector response tilt
            d = rng.uniform(*shift_rng)
            if d != 0.0:
                s = np.interp(WL, WL + d, s)
            if tilt:
                s = s * (1 + tilt * rng.uniform(0.5, 1.0) * (WL - 1300) / 350)
            s = line_shape(s, ls_sigma)
            s = s + sigma * rng.standard_normal(WL.size)
            X.append(s); y.append(ci); xi.append((pw, ps))
    return np.array(X, np.float32), np.array(y), np.array(xi, np.float32)


def make_domain(rng, dom, n_per_class):
    pw, ps, sig, sh, tilt, fw, ls = DOMAINS[dom]
    return make_items(rng, n_per_class, pw, ps, sig, sh, tilt, fw, ls)


def make_severity(rng, sev, n_per_class):
    pw = (0.6 * sev, 0.6 * sev + 0.1)
    ps = (0.45 * sev, 0.45 * sev + 0.05)
    return make_items(rng, n_per_class, pw, ps, 0.006 + 0.016 * sev, (-2 * sev, 2 * sev), 0.0, sev > 0.3)


# ---------- physics-consistent augmentation (Eq. 1) ----------
# Lab interferent library: water reference + only TWO soil end-members (0 and 1);
# field soils 2-4 are never seen by the augmentation.
LAB_SOILS = [soil_ref(0), soil_ref(1)]
LAB_WATER = water_ref()


def physics_augment(rng, X, max_w=0.6, max_s=0.45):
    n = X.shape[0]
    pw = rng.uniform(0, max_w, n)[:, None]
    ps = rng.uniform(0, max_s, n)[:, None]
    mix = rng.uniform(0, 1, n)[:, None]
    soil = mix * LAB_SOILS[0] + (1 - mix) * LAB_SOILS[1]
    Xa = (1 - ps) * ((1 - pw) * X + pw * LAB_WATER) + ps * soil
    Xa = Xa + rng.uniform(-0.05, 0.05, (n, 1)) + rng.uniform(-0.03, 0.03, (n, 1)) * (WL - 1300) / 350
    Xa = Xa * rng.uniform(0.85, 1.15, (n, 1))
    Xa = Xa + 0.015 * rng.standard_normal(Xa.shape)
    return Xa.astype(np.float32), np.hstack([pw, ps]).astype(np.float32)


def generic_augment(rng, X):
    n = X.shape[0]
    Xa = X * rng.uniform(0.8, 1.2, (n, 1)) + rng.uniform(-0.1, 0.1, (n, 1))
    Xa = Xa + rng.uniform(-0.05, 0.05, (n, 1)) * (WL - 1300) / 350
    Xa = Xa + 0.015 * rng.standard_normal(Xa.shape)
    return Xa.astype(np.float32), None


# ---------- preprocessing ----------
def snv(X):
    return (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-8)


def sg_deriv(X):
    from scipy.signal import savgol_filter
    return savgol_filter(X, 9, 2, deriv=1, axis=1)


def features(X):
    Z = snv(X)
    D = sg_deriv(Z)
    D = D / (D.std(1, keepdims=True) + 1e-8)
    return np.stack([Z, D], 1).astype(np.float32)   # (n, 2, 128)
