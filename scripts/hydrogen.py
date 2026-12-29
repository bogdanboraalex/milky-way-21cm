"""Shared physics and data code for the 21 cm map of the Milky Way.

Units everywhere: degrees, km/s (LSR), kpc, kelvin, solar masses per pc^2.
Map coordinates: Galactic centre at (0, 0), Sun at (0, R0), and x > 0 on the
side of longitudes 0-180 deg. "Azimuth" is the angle at the Galactic centre,
0 towards the Sun and positive towards x > 0 (the direction of rotation).
"""
import csv
import warnings
from pathlib import Path

import numpy as np
from astropy import constants as const
from astropy import units as u
from astropy.coordinates import SkyCoord
from scipy.interpolate import CubicSpline
from scipy.optimize import OptimizeWarning, curve_fit
from scipy.signal import find_peaks
from scipy.special import erfc

ROOT = Path(__file__).resolve().parent.parent
RAW_DIRS = "data/rtl_power_*/S*"
LAB_DISC = ROOT / "data/lab/lab_sky.npz"         # 1 deg grid, |b| <= 22, 1.5 deg beam
LAB_SKY = ROOT / "data/lab/lab_whole_sky.npz"    # whole sky in ~1 deg patches
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

# --- telescope and site (Section 2) ---
LATITUDE = 46.7                  # deg N
MIN_ALTITUDE = 25.0              # deg, lowest altitude we point at
WAVELENGTH = 0.21106             # m
DISH = 1.1                       # m
T_SYS = 120.0                    # K, design value
SURVEY_HOURS = 65.0


def beam_fwhm(dish):
    """Beam width in deg of a dish in m: 1.2 lambda / D."""
    return np.degrees(1.2 * WAVELENGTH / dish)


BEAM = beam_fwhm(DISH)           # 13.2 deg

# --- velocity slices, the same as in the LAB maps of Land & Slosar (2007) ---
DV = 10.0
V = np.arange(-195.0, 196.0, DV)
V_COLUMNS = [f"{v:+.0f}" for v in V]

# --- Galaxy (Section 3.2) ---
R0 = 8.2                         # kpc, Bland-Hawthorn & Gerhard 2016
V0 = 220.0                       # km/s, IAU, flat rotation curve
R_MAX = 20.0                     # kpc, edge of the map

# --- map (Section 3.3) ---
C_HI = 1.8224e18                 # atoms/cm^2 per K km/s, Dickey & Lockman 1990
ATOMS_TO_MSUN = (const.m_p + const.m_e).to_value(u.Msun) * (u.pc.to(u.cm)) ** 2
B_MAX = 20                       # deg, latitudes that are added up
FILL_SIGMA = 2.5                 # deg, Gaussian between the 5 deg positions
L_MIN, L_MAX = 22.0, 224.0       # deg, all of |b| <= 20 rises above 25 deg
ANTICENTRE_GAP = 15.0            # deg around l = 180
V_LOCAL = 25.0                   # km/s, local gas covers everything else
GRID_L = np.arange(15.0, 232.0)  # deg, 1 deg grid of the disc
GRID_B = np.arange(-B_MAX, B_MAX + 1.0)

# --- published curves ---
# Reid et al. 2019, Table 2: azimuth range, kink azimuth, kink radius (kpc),
# pitch angle below and above the kink. ln(R/Rk) = -(az - az_k) tan(pitch)
ARMS = {
    "Norma": (5, 54, 18, 4.46, -1.0, 19.5),
    "Sct-Cen": (0, 104, 23, 4.91, 14.1, 12.1),
    "Sgr-Car": (2, 97, 24, 6.04, 17.1, 1.0),
    "Local": (-8, 34, 9, 8.26, 11.4, 11.4),
    "Perseus": (-23, 115, 40, 8.87, 10.3, 8.7),
    "Outer": (-16, 71, 18, 12.24, 3.0, 9.4),
}


def published_curve(r):
    """McClure-Griffiths & Dickey 2016, valid from 3 to 8 kpc."""
    return V0 * (0.171 * r / R0 + 0.889)


def arm(name):
    """x, y in kpc along an arm of Reid et al. (2019)."""
    lo, hi, kink, r_kink, below, above = ARMS[name]
    az = np.linspace(lo, hi, 400)
    pitch = np.where(az <= kink, below, above)
    r = r_kink * np.exp(-np.radians(az - kink) * np.tan(np.radians(pitch)))
    return r * np.sin(np.radians(az)), r * np.cos(np.radians(az))


# ---------------------------------------------------------------- the sky

def unit_vectors(l, b):
    l, b = np.radians(np.asarray(l, float)), np.radians(np.asarray(b, float))
    return np.stack([np.cos(b) * np.cos(l), np.cos(b) * np.sin(l), np.sin(b)], -1)


def top_altitude(l, b):
    """Highest altitude in deg that a Galactic position reaches at our site."""
    dec = SkyCoord(np.asarray(l, float), np.asarray(b, float), unit="deg",
                   frame="galactic").icrs.dec.deg
    return 90.0 - np.abs(LATITUDE - dec)


def gaussian_mean(l, b, l_data, b_data, spectra, fwhm, weight=None):
    """Gaussian-weighted mean spectrum around each (l, b), on the sphere."""
    data = unit_vectors(l_data, b_data)
    points = unit_vectors(np.ravel(l), np.ravel(b))
    weight = np.ones(len(data)) if weight is None else np.asarray(weight, float)
    out = np.empty((len(points), spectra.shape[1]))
    for s in range(0, len(points), 1000):
        separation = np.degrees(np.arccos(np.clip(points[s:s + 1000] @ data.T, -1, 1)))
        w = np.exp(-4 * np.log(2) * (separation / fwhm) ** 2) * weight
        out[s:s + 1000] = w @ spectra / w.sum(1, keepdims=True)
    return out


# ---------------------------------------------------------------- data

def load_lab_disc():
    """LAB on the grid of the map: (41 latitudes, 217 longitudes, 40 slices) in K."""
    z = np.load(LAB_DISC)
    assert np.array_equal(z["v"], V) and np.array_equal(z["l"], GRID_L)
    return z["cube"][np.abs(z["b"]) <= B_MAX].astype(float)


def load_lab_sky():
    """Whole LAB sky: l, b, spectra in K, and the solid angle of each patch."""
    z = np.load(LAB_SKY)
    assert np.array_equal(z["v"], V)
    return (z["l"].astype(float), z["b"].astype(float),
            z["centikelvin"] / 100.0, z["pixels"].astype(float))


def lab_through_beam(l, b, fwhm):
    lab_l, lab_b, spectra, area = load_lab_sky()
    return gaussian_mean(l, b, lab_l, lab_b, spectra, fwhm, area)


def load_spectra():
    """Our calibrated spectra: l, b, spectra in K, and True for the disc grid."""
    path = RESULTS / "spectra.csv"
    if not path.exists():
        raise SystemExit("results/spectra.csv is missing: run reduce_rtl_power.py first")
    with open(path) as f:
        rows = list(csv.DictReader(f))
    return (np.array([float(r["l"]) for r in rows]),
            np.array([float(r["b"]) for r in rows]),
            np.array([[float(r[c]) for c in V_COLUMNS] for r in rows]),
            np.array([r["survey"] == "disc" for r in rows]))


def fill_disc(l, b, spectra, sigma):
    """Fill in the spectra between the positions on the 1 deg grid of the disc."""
    grid_l, grid_b = np.meshgrid(GRID_L, GRID_B)
    out = np.empty(grid_l.shape + (len(V),))
    for i in range(len(GRID_B)):
        w = np.exp(-((grid_l[i, :, None] - l) ** 2 + (grid_b[i, :, None] - b) ** 2)
                   / (2 * sigma ** 2))
        out[i] = w @ spectra / w.sum(1, keepdims=True)
    return out


def own_cube():
    l, b, spectra, disc = load_spectra()
    return fill_disc(l[disc], b[disc], spectra[disc], FILL_SIGMA)


# ---------------------------------------------------------------- velocity to distance

def orbit_velocity(l, d):
    """Velocity (km/s) of gas on a circular orbit, and its radius R (kpc)."""
    l = np.radians(l)
    r = np.sqrt(R0 ** 2 + d ** 2 - 2 * R0 * d * np.cos(l))
    return V0 * np.sin(l) * (R0 / r - 1), r


def place(l, v):
    """Equation 2: R and d (kpc) of gas outside the Sun's orbit."""
    s = V0 * np.sin(np.radians(l))
    r = R0 * s / (v + s)
    d = R0 * np.cos(np.radians(l)) + np.sqrt(r ** 2 - (R0 * np.sin(np.radians(l))) ** 2)
    return r, d


def to_xy(l, d):
    return d * np.sin(np.radians(l)), R0 - d * np.cos(np.radians(l))


# ---------------------------------------------------------------- the map

def density_and_height(cube, x, y, grid_l=GRID_L, l_range=(L_MIN, L_MAX)):
    """Equation 3 at the places x, y (kpc).

    Returns the surface density (solar masses per pc^2) and the mean height of
    the gas (kpc). Both are NaN where the map stays empty (Section 3.3).
    """
    x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
    d = np.hypot(x, y - R0)
    l = np.degrees(np.arctan2(x, R0 - y)) % 360
    centre = np.hypot(x, y) < 1e-6                                   # no orbit there
    velocity, r = orbit_velocity(l, np.where(centre, np.nan, d))
    ok = ((r > R0) & (r <= R_MAX) & (l >= l_range[0]) & (l <= l_range[1])
          & (np.abs(l - 180) >= ANTICENTRE_GAP) & (np.abs(velocity) >= V_LOCAL))

    l, d, r, velocity = l[ok], d[ok], r[ok], velocity[ok]
    sin_l, cos_l = np.sin(np.radians(l)), np.cos(np.radians(l))
    gradient = np.abs(V0 * sin_l * R0 * (d - R0 * cos_l) / r ** 3)   # |dU/dd|

    i = np.clip((l - grid_l[0]).astype(int), 0, len(grid_l) - 2)     # 1 deg grid
    fi = l - grid_l[i]
    total, moment = np.zeros(len(l)), np.zeros(len(l))
    rows = np.arange(len(l))
    for j, b in enumerate(GRID_B):
        spectrum = cube[j, i] * (1 - fi)[:, None] + cube[j, i + 1] * fi[:, None]
        k = (velocity * np.cos(np.radians(b)) - V[0]) / DV
        k0 = k.astype(int)
        assert k0.min() >= 0 and k0.max() < len(V) - 1
        t = spectrum[rows, k0] * (1 - (k - k0)) + spectrum[rows, k0 + 1] * (k - k0)
        t = t * np.radians(1.0) * (0.5 if abs(b) == B_MAX else 1.0)  # trapezoid in b
        total += t
        moment += t * d * np.tan(np.radians(b))

    density, height = np.full(x.shape, np.nan), np.full(x.shape, np.nan)
    density[ok] = C_HI * d * gradient * total * ATOMS_TO_MSUN
    height[ok] = moment / total
    return density, height


RING_R = np.arange(8.25, R_MAX, 0.05)       # kpc
RING_AZ = np.arange(-180.0, 180.0, 0.5)     # deg


def polar_map(cube, **kwargs):
    """Density and height on rings: arrays (radius, azimuth)."""
    r, az = np.meshgrid(RING_R, np.radians(RING_AZ), indexing="ij")
    return density_and_height(cube, r * np.sin(az), r * np.cos(az), **kwargs)


def nanmean(a, axis=None):
    """Mean of the mapped places; NaN where nothing is mapped."""
    n = np.isfinite(a).sum(axis)
    return np.where(n > 0, np.nansum(a, axis) / np.maximum(n, 1), np.nan)


def ring_mean(density_polar):
    """Mean density of each ring RING_R."""
    return nanmean(density_polar, 1)


# The squares of Figure 8 sit on multiples of 0.25 kpc, so its rings do too.
RING_CENTRES = np.arange(8.5, R_MAX, 0.25)  # kpc
RING_HALF_WIDTH = 0.25                      # kpc


def densest_radius(density_polar, az_min, az_max):
    """Radius of the densest ring in one sector."""
    sector = density_polar[:, (RING_AZ >= az_min) & (RING_AZ < az_max)]
    means = [nanmean(sector[np.abs(RING_R - r) <= RING_HALF_WIDTH + 1e-9])
             for r in RING_CENTRES]
    return RING_CENTRES[np.nanargmax(means)]


# ---------------------------------------------------------------- peaks and rotation curve

MAP_LONGITUDES = [l for l in range(25, 221, 5) if abs(l - 180) >= ANTICENTRE_GAP]
PEAK_MIN_K = 2.0


def peaks(spectrum):
    """Velocity and brightness of all peaks above 2 K, from a cubic spline.

    Where the top of a line is flat, noise can make one peak more or less.
    """
    v = np.arange(V[0], V[-1] + 0.1, 0.5)
    t = CubicSpline(V, spectrum)(v)
    found, _ = find_peaks(t, height=PEAK_MIN_K)
    return v[found], t[found]


def outer_peaks(l, spectrum):
    """Peaks outside the Sun's orbit and more than 25 km/s away from zero."""
    v, t = peaks(spectrum)
    keep = (np.abs(v) > V_LOCAL) & (v * np.sin(np.radians(l)) < 0)
    return v[keep], t[keep]


TANGENT_LONGITUDES = np.arange(15, 61, 5)
# The paper gives the method (error function, three windows, 3 km/s) but not the
# windows. These come closest to Figure 6.
EDGE_K = 2.0                     # K, the edge is the last slice above this
WINDOWS = (30.0, 40.0, 50.0)     # km/s below the edge that go into the fit
BEYOND = 25.0                    # km/s above the edge that go into the fit
MAX_SCATTER = 3.0                # km/s


def terminal_velocity(spectrum):
    """Fastest gas from an error function: (velocity, error), or None if unclear."""
    edge = V[np.flatnonzero(spectrum > EDGE_K).max()]
    fits = []
    for window in WINDOWS:
        use = (V >= edge - window) & (V <= edge + BEYOND)
        try:
            with warnings.catch_warnings():
                # Two LAB edges are narrower than one slice, so their width has no
                # error. We only use the velocity, and the 1 km/s below covers it.
                warnings.simplefilter("ignore", OptimizeWarning)
                best, _ = curve_fit(lambda v, a, vt, w: a / 2 * erfc((v - vt) / w),
                                    V[use], spectrum[use],
                                    p0=[spectrum[use].max(), edge + DV / 2, 15.0])
        except RuntimeError:     # no convergence: the edge is too soft
            return None
        fits.append(best[1])
    scatter = np.std(fits)
    if scatter >= MAX_SCATTER or np.mean(fits) <= 0:
        return None
    return np.mean(fits), np.hypot(scatter, 1.0)


def rotation_curve(spectra_by_longitude):
    """Equation 1: rows of (l, R, V, error)."""
    out = []
    for l, spectrum in spectra_by_longitude.items():
        fit = terminal_velocity(spectrum)
        if fit is not None:
            s = np.sin(np.radians(l))
            out.append((l, R0 * s, fit[0] + V0 * s, fit[1]))
    return np.array(out)


def plane_spectra(longitudes):
    """Spectra at b = 0 for our telescope and for LAB, as two dicts by longitude."""
    l, b, spectra, disc = load_spectra()
    lab = load_lab_disc()
    own, survey = {}, {}
    for x in longitudes:
        hit = np.flatnonzero(disc & (l == x) & (b == 0))
        assert len(hit) == 1, f"no position at l = {x}, b = 0"
        own[int(x)] = spectra[hit[0]]
        survey[int(x)] = lab[B_MAX, int(x - GRID_L[0])]
    return own, survey
