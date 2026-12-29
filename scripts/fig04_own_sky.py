"""Figure 4: the sky that our telescope can reach.

(a) hydrogen atoms along the line of sight, (b) their mean velocity.
"""
import numpy as np
from matplotlib.colors import LogNorm

import hydrogen as h
import mapplot as mp
from fig02_where_we_point import draw_sky, sky_cells

# Two settings that the paper does not state, chosen to match the figure.
FILL_FWHM = 8.0          # deg, Gaussian that fills in between the positions
FAINTEST = 0.3           # K, 5 times the noise of a slice (Section 2.2). Fainter slices
                         # are left out of the mean velocity: far from zero velocity
                         # even a small offset would pull on the mean.

# deg, l and b of the Intermediate-Velocity Arch. The box is our own rough choice, so
# its mean velocity does not have to equal the -23 km/s of the paper.
ARCH = (115, 200, 40, 70)


def column_density(spectra):
    """Atoms per cm^2."""
    return h.C_HI * spectra.sum(-1) * h.DV


def mean_velocity(spectra):
    """km/s, weighted with the brightness."""
    weight = np.where(spectra > FAINTEST, spectra, 0.0)
    return weight @ h.V / weight.sum(-1)


def main():
    l, b, spectra, _ = h.load_spectra()
    cell_l, cell_b = sky_cells()
    seen = h.top_altitude(cell_l, cell_b) >= h.MIN_ALTITUDE
    filled = h.gaussian_mean(cell_l[seen], cell_b[seen], l, b, spectra, FILL_FWHM)
    atoms, velocity = np.full(seen.shape, np.nan), np.full(seen.shape, np.nan)
    atoms[seen], velocity[seen] = column_density(filled), mean_velocity(filled)

    fig = mp.plt.figure(figsize=(6.5, 2.5))
    panels = (
        ("a", "How much hydrogen", atoms, "atoms per cm²",
         {"cmap": "magma", "norm": LogNorm(1e20, 8e21)}),
        ("b", "How it moves", velocity, "mean velocity (km/s), blue comes towards us",
         {"cmap": "RdBu_r", "vmin": -45, "vmax": 45}),
    )
    for i, (letter, title, values, label, colours) in enumerate(panels):
        left = 0.5 * i
        ax = fig.add_axes([left, 0.2533, 0.5, 0.672])
        ax.set_xlim(-2.0335, 2.0335)
        ax.set_ylim(-1.0510, 1.0510)
        image = draw_sky(ax, values, **colours)
        for x, text in ((-1.544, "240°"), (1.476, "0°")):
            ax.text(x, 0.132, text, color="#b9c0cc", ha="center", va="center")
        fig.text(left + 0.0035, 0.951, letter, weight="bold", size=10.5)
        fig.text(left + 0.038, 0.951, title, size=9.5)

        cax = fig.add_axes([left + 0.0795, 0.2, 0.3410, 0.0365])
        bar = fig.colorbar(image, cax=cax, orientation="horizontal", extend="both")
        bar.set_label(label, size=8.5, labelpad=0 if letter == "a" else 2)
        bar.ax.minorticks_off()
    bar.set_ticks([-40, -20, 0, 20, 40])

    in_plane = mean_velocity(h.gaussian_mean([30, 110, 230], [0, 0, 0], l, b, spectra,
                                             FILL_FWHM))
    print("mean velocity in the plane at l = 30, 110, 230: "
          + ", ".join(f"{v:+.0f}" for v in in_plane) + " km/s")
    l0, l1, b0, b1 = ARCH
    arch = (cell_l >= l0) & (cell_l <= l1) & (cell_b >= b0) & (cell_b <= b1)
    area = np.cos(np.radians(cell_b))
    print(f"mean velocity in the Arch (l {l0}-{l1}, b {b0}-{b1}): "
          f"{np.average(velocity[arch], weights=area[arch]):+.0f} km/s, "
          f"lowest {velocity[arch].min():+.0f} km/s")
    print(f"share of the sky above {h.MIN_ALTITUDE:.0f} deg: "
          f"{100 * area[seen].sum() / area.sum():.0f}%")
    mp.save(fig, "own_sky.png")


if __name__ == "__main__":
    main()
