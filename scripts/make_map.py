"""Step 2: from the spectra to the map (Sections 3.2, 3.3 and 5).

    results/spectra.csv  ->  results/maps.npz, and the numbers of Table 2
"""
import numpy as np

import hydrogen as h

STEP = 0.05                                   # kpc, pixel of the map


def main():
    axis = np.arange(-h.R_MAX, h.R_MAX + STEP / 2, STEP)
    x, y = np.meshgrid(axis, axis)
    out = {"axis_kpc": axis}
    numbers = {}
    for name, cube in (("own", h.own_cube()), ("lab", h.load_lab_disc())):
        density, height = h.density_and_height(cube, x, y)
        out[f"{name}_density"], out[f"{name}_height"] = density, height

        rings, heights = h.polar_map(cube)
        sector = (h.RING_AZ >= 60) & (h.RING_AZ <= 90)
        numbers[name] = {
            **{f"density at {r} kpc": h.nanmean(rings[np.abs(h.RING_R - r) < 0.25])
               for r in (10, 14, 19)},
            **{f"densest ring, {a}-{a + 15} deg": h.densest_radius(rings, a, a + 15)
               for a in range(0, 105, 15)},
            **{f"height at {r} kpc": h.nanmean(heights[np.abs(h.RING_R - r) < 0.25][:, sector])
               for r in (13, 15, 17, 19)},
        }
    np.savez_compressed(h.RESULTS / "maps.npz", **out)

    own, lab = h.plane_spectra(h.MAP_LONGITUDES)
    for name, spectra in (("own", own), ("lab", lab)):
        numbers[name]["peaks outside the Sun's orbit"] = sum(
            len(h.outer_peaks(l, s)[0]) for l, s in spectra.items())
    offsets = []
    for l in own:
        lab_v = h.outer_peaks(l, lab[l])[0]
        offsets += [np.abs(lab_v - v).min() for v in h.outer_peaks(l, own[l])[0] if len(lab_v)]
    print(f"{'':32s}{'own':>8s}{'LAB':>8s}")
    for key in numbers["own"]:
        print(f"{key:32s}{numbers['own'][key]:8.2f}{numbers['lab'][key]:8.2f}")
    print(f"typical distance to the nearest LAB peak: {np.median(offsets):.1f} km/s")


if __name__ == "__main__":
    main()
