"""Figure 12: the same map with other dishes.

Only the map of the 1.1 m dish is observed: it is our own map of Figure 7. The
dishes of 0.6, 1.8 and 3 m are SIMULATED. They look at the LAB sky through
their own beam, with the noise of a receiver with our design system temperature of
120 K in the same 65 hours. A real dish also has the 8% brightness scatter of
Section 3.1, so it would do slightly worse.
"""
import numpy as np

import hydrogen as h
import mapplot as mp

DISHES = (0.6, 1.1, 1.8, 3.0)                 # m
SPACING = 5.0                                 # deg, between the positions of our 1.1 m dish
HERTZ_PER_KMS = 1e3 / h.WAVELENGTH            # Doppler shift of 1 km/s
SEED = 21


def positions(dish):
    """Positions in the strip of our survey: the wider the beam, the fewer."""
    step = SPACING * h.DISH / dish
    rows = int(h.B_MAX / step + 1e-9)
    l, b = np.meshgrid(np.arange(15.0, 230.01, step), step * np.arange(-rows, rows + 1))
    high = h.top_altitude(l, b) >= h.MIN_ALTITUDE
    return l[high], b[high], step


def simulated_cube(dish, rng):
    """What a dish would measure in the disc, and its number of positions."""
    l, b, step = positions(dish)
    spectra = h.lab_through_beam(l, b, h.beam_fwhm(dish))
    # Half of the time goes to the reference, and both halves add noise (radiometer equation)
    seconds = h.SURVEY_HOURS * 3600 / len(l) / 2
    noise = h.T_SYS * np.sqrt(2 / (h.DV * HERTZ_PER_KMS * seconds))
    print(f"{dish:.1f} m: {len(l):5d} positions, noise {noise:.3f} K")
    spectra = spectra + rng.normal(0, noise, spectra.shape)
    return h.fill_disc(l, b, spectra, step / 2)


def pattern(cube):
    """Density divided by the mean of its ring, as in Figure 9a."""
    rings, _ = h.polar_map(cube)
    return rings / h.ring_mean(rings)[:, None]


def correlation(a, b):
    both = np.isfinite(a) & np.isfinite(b)
    return np.corrcoef(a[both], b[both])[0, 1]


def main():
    maps = mp.load_maps()
    axis = maps["axis_kpc"]
    x, y = np.meshgrid(axis, axis)
    rng = np.random.default_rng(SEED)
    lab = pattern(h.load_lab_disc())
    sector = (h.RING_AZ >= 60) & (h.RING_AZ <= 90)

    panels, agreement = [], []
    for dish in DISHES:
        if dish == h.DISH:
            cube, density = h.own_cube(), maps["own_density"]
        else:
            cube = simulated_cube(dish, rng)
            density, _ = h.density_and_height(cube, x, y)
        own = pattern(cube)
        agreement.append(correlation(own, lab))
        # The gap of Section 6, on the inner side of the band
        gap = np.nanmin(h.nanmean(own[:, sector], 1)[h.RING_R < 12]) - 1
        print(f"{dish:.1f} m: correlation with LAB {agreement[-1]:.3f}, "
              f"gap between 60 and 90 deg {100 * gap:+.0f}%")
        panels.append((f"{dish:g} m dish, beam {h.beam_fwhm(dish):.1f}°", density))
    panels.append(("LAB survey", maps["lab_density"]))

    fig = mp.plt.figure(figsize=(6.5, 6.9))
    for i, (title, density) in enumerate(panels):
        row, column = divmod(i, 3)
        ax = fig.add_axes([0.0041 + column / 3, 0.5698 - 0.4408 * row, 0.3251, 0.3870])
        image = mp.face_on(ax, density, axis)
        mp.sun_and_centre(ax, labels=False, size=4.3)
        ax.set_xlim(-8, 20.3)
        ax.set_ylim(-15.5, 20.3)
        mp.panel_title(ax, "abcde"[i], title, x=0.012, y=1.043, gap=0.104)
    bar = mp.density_bar(fig, image, [0.0297, 0.0981, 0.6005, 0.0145])
    bar.ax.xaxis.label.set_size(8.5)
    bar.ax.xaxis.labelpad = 2

    ax = fig.add_axes([0.7651, 0.2150, 0.2154, 0.2652])
    ax.plot(DISHES, agreement, "o-", color=mp.OWN, ms=5.5, lw=1.4, clip_on=False)
    for dish, value in zip(DISHES, agreement):
        ax.annotate(f"{value:.2f}", (dish, value), (5, -7), textcoords="offset points",
                    ha="left", va="center", size=8, color="#333333")
    ax.set_xlim(0.3, 3.6)
    ax.set_ylim(0.65, 1.0)
    ax.set_xticks([1, 2, 3])
    ax.set_yticks([0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("dish (m)", size=8, labelpad=1)
    ax.set_ylabel("correlation with LAB", size=8, labelpad=2)
    fig.text(0.6748, 0.5335, "f", weight="bold", size=10.5, va="bottom")
    fig.text(0.7087, 0.5335, "How much like LAB", size=9.5, va="bottom")
    mp.save(fig, "dish_sizes.png")


if __name__ == "__main__":
    main()
