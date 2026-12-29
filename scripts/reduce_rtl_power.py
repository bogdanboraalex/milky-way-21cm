"""Step 1: from the raw rtl_power files to calibrated spectra (Section 3.1).

    data/rtl_power_*/S*/*_on.csv and *_ref.csv  ->  results/spectra.csv

For each position:
  1. average the 10 s sweeps in dB, without sweeps that carry interference
  2. divide by the reference position, which removes the receiver's shape
  3. turn frequency into LSR velocity and average in slices of 10 km/s
  4. subtract the level of the channels without hydrogen
  5. multiply by one factor for the whole sky, fitted to LAB in our beam
  6. add back the hydrogen of the reference position, from LAB in our beam
"""
import csv
import os
import re
from datetime import datetime
from multiprocessing import Pool
from zoneinfo import ZoneInfo

import numpy as np
from astropy import units as u
from astropy.constants import c
from astropy.coordinates import EarthLocation, SkyCoord
from astropy.time import Time
from astropy.utils import iers
from scipy.ndimage import median_filter

import hydrogen as h

# The Earth-rotation table shipped with astropy is good to far below 0.01 km/s here.
iers.conf.auto_download = False
iers.conf.auto_max_age = None

LINE = 1420.405751768e6                       # Hz
CLOCK = ZoneInfo("Europe/Bucharest")          # rtl_power writes local time
# Only the latitude is in the paper. 1 deg of longitude changes the LSR
# correction by less than 0.01 km/s.
SITE = EarthLocation(lat=h.LATITUDE * u.deg, lon=23.6 * u.deg, height=400 * u.m)
CLIP = 5.0                                    # sigma, interference
SPIKE_WIDTH = 13                              # channels, median filter for spikes
EMPTY = np.abs(h.V) > 150                     # slices without hydrogen


def robust_sigma(residual):
    return 1.4826 * np.median(np.abs(residual))


def read_scan(path):
    """One rtl_power file: position, middle of the scan (UTC), frequency, power."""
    with open(path) as f:
        head = f.readline()
        rows = [line.split(",") for line in f if line.strip()]
    l, b = map(float, re.search(r"l=([\d.]+) b=([+-]?[\d.]+)", head).groups())
    low, high = float(rows[0][2]), float(rows[0][3])
    # rtl_power repeats the last channel at the end of each line, so drop it
    power = np.array([row[6:-1] for row in rows], dtype=float)
    frequency = low + np.arange(power.shape[1]) * (high - low) / power.shape[1]

    residual = power - np.median(power, 0)
    good = np.abs(residual) < CLIP * robust_sigma(residual)
    assert good.any(0).all(), f"a channel of {path} has no good sweep"
    level = np.where(good, power, 0).sum(0) / good.sum(0)

    times = [datetime.strptime(row[0].strip() + row[1].strip(), "%Y-%m-%d%H:%M:%S")
             .replace(tzinfo=CLOCK).timestamp() for row in (rows[0], rows[-1])]
    return l, b, (times[0] + times[1]) / 2 + 5, frequency, 10 ** (level / 10)


def read_pair(on_path):
    ref_path = on_path.with_name(on_path.name.replace("_on.csv", "_ref.csv"))
    return on_path.name.replace("_on.csv", ""), read_scan(on_path), read_scan(ref_path)


def lsr_correction(l, b, unix_time):
    """km/s to add to the measured velocity to get the (kinematic) LSR."""
    sky = SkyCoord(l, b, unit="deg", frame="galactic")
    barycentric = sky.icrs.radial_velocity_correction(
        "barycentric", obstime=Time(unix_time, format="unix"), location=SITE)
    apex = SkyCoord(270, 30, unit="deg", frame="fk4", equinox="B1900").galactic
    solar_motion = 20.0 * h.unit_vectors(l, b) @ h.unit_vectors(apex.l.deg, apex.b.deg)
    return barycentric.to_value(u.km / u.s) + solar_motion


def slice_ratio(on, ref, velocity):
    """Mean of on/ref - 1 in each 10 km/s slice, without narrow spikes."""
    ratio = on / ref - 1
    residual = ratio - median_filter(ratio, SPIKE_WIDTH)
    k = np.floor((velocity - h.V[0]) / h.DV + 0.5).astype(int)
    use = (np.abs(residual) < CLIP * robust_sigma(residual)) & (k >= 0) & (k < len(h.V))
    count = np.bincount(k[use], minlength=len(h.V))
    assert (count > 0).all()
    return np.bincount(k[use], ratio[use], len(h.V)) / count


def main():
    paths = sorted(h.ROOT.glob(h.RAW_DIRS + "/*_on.csv"))
    assert paths, "no rtl_power files found"
    with Pool(min(6, os.cpu_count())) as pool:
        names, on, ref = zip(*pool.map(read_pair, paths, chunksize=10))

    l, b, t_on = (np.array([s[i] for s in on]) for i in range(3))
    ref_l, ref_b, t_ref = (np.array([s[i] for s in ref]) for i in range(3))
    shift_on = lsr_correction(l, b, t_on)
    shift_ref = lsr_correction(ref_l, ref_b, t_ref)

    lab_on = h.lab_through_beam(l, b, h.BEAM)
    lab_ref = h.lab_through_beam(ref_l, ref_b, h.BEAM)

    signal, reference = np.empty(lab_on.shape), np.empty(lab_on.shape)
    for i in range(len(names)):
        velocity = c.to_value(u.km / u.s) * (1 - on[i][3] / LINE) + shift_on[i]
        signal[i] = slice_ratio(on[i][4], ref[i][4], velocity)
        # Both spectra share the frequency axis, but each direction has its own
        # LSR correction. Move the reference to the velocities of the position.
        reference[i] = np.interp(h.V - shift_on[i] + shift_ref[i], h.V, lab_ref[i])

    def without_level(x):
        return x - x[:, EMPTY].mean(1, keepdims=True)

    def fit_factor(rows):
        return (signal[rows] * target[rows]).sum() / (signal[rows] ** 2).sum()

    signal = without_level(signal)
    target = without_level(lab_on - reference)
    factor = fit_factor(np.full(len(l), True))
    # LAB has a small level of its own, so take it away once more at the end
    spectra = without_level(factor * signal + reference)

    # The disc is the 5 deg grid; everything else belongs to the whole sky.
    disc = (np.abs(b) <= h.B_MAX) & (l % 5 == 0) & (b % 5 == 0) & (l >= 15) & (l <= 230)
    h.RESULTS.mkdir(exist_ok=True)
    with open(h.RESULTS / "spectra.csv", "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["survey", "l", "b", *h.V_COLUMNS, "rtl_power_file"])
        for i in np.lexsort((b, l, ~disc)):
            out.writerow(["disc" if disc[i] else "sky", f"{l[i]:g}", f"{b[i]:g}",
                          *(f"{t:.3f}" for t in spectra[i]), names[i]])
    print(f"{len(names)} positions, {disc.sum()} of them in the disc")
    print(f"brightness factor {factor:.1f} K "
          f"(disc alone {fit_factor(disc):.1f} K, the others {fit_factor(~disc):.1f} K)")
    bright = lab_on.max(1) > 5
    ratio = (spectra * lab_on).sum(1)[bright] / (lab_on ** 2).sum(1)[bright]
    print(f"{bright.sum()} positions where LAB is brighter than 5 K, "
          f"brightness against LAB scatters by {100 * np.std(ratio):.0f}%")


if __name__ == "__main__":
    main()
