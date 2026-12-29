"""Figure 5: the band of the Milky Way at eight velocities."""
import numpy as np
from matplotlib.colors import PowerNorm

import hydrogen as h
import mapplot as mp

STRIPS = (-100, -70, -50, -20, 0, 30, 60, 90)   # km/s, middle of each pair of slices
# The paper does not state these two. They match its colour bar and
# all of its numbers but one (59 instead of 61 K near zero velocity).
GAMMA = 0.7                                     # makes the faint gas easier to see
UPPER_END = 99.5                                # percentile at the top of the colours


def signed(v):
    return f"{v:+.0f}".replace("-", "−") if v else "0"


def main():
    grid_l, grid_b = np.meshgrid(h.GRID_L, h.GRID_B)
    hidden = h.top_altitude(grid_l, grid_b) < h.MIN_ALTITUDE
    cube = h.own_cube()

    fig = mp.plt.figure(figsize=(6.5, 3.95))
    norm = PowerNorm(GAMMA, 0, 1)
    cmap = mp.plt.get_cmap("magma").with_extremes(bad=mp.DARK)
    for i, middle in enumerate(STRIPS):
        column, row = divmod(i, 4)
        ax = fig.add_axes([0.06 + 0.48 * column, 0.7992 - 0.2051 * row, 0.4551, 0.1409])
        pair = np.abs(h.V - middle) < h.DV      # the two slices next to the middle
        assert pair.sum() == 2
        strip = np.where(hidden, np.nan, cube[:, :, pair].mean(2))
        top = np.nanpercentile(strip, UPPER_END)
        # cells are 1 deg wide and centred on the grid
        image = ax.imshow(strip / top, origin="lower", aspect="auto", cmap=cmap, norm=norm,
                          extent=(h.GRID_L[0] - 0.5, h.GRID_L[-1] + 0.5,
                                  h.GRID_B[0] - 0.5, h.GRID_B[-1] + 0.5),
                          interpolation="nearest")
        ax.set_xlim(230, 15)                    # longitude grows to the left
        ax.set_xticks([180, 120, 60], ["180°", "120°", "60°"] if row == 3 else [""] * 3)
        ax.set_yticks([20, 0, -20], ["+20°", "0°", "−20°"] if column == 0 else [""] * 3)
        ax.spines[:].set_visible(True)
        name = f"{signed(middle - h.DV)} to {signed(middle + h.DV)} km/s"
        ax.text(0, 1.07, name, transform=ax.transAxes)
        ax.text(1, 1.07, f"1 = {top:.0f} K", transform=ax.transAxes, ha="right",
                color=mp.GREY)
        if row == 3:
            ax.set_xlabel("Galactic longitude", size=8.5, labelpad=0.5)
        print(f"{name:20s} upper end {top:5.1f} K")

    bar = fig.colorbar(image, cax=fig.add_axes([0.06, 0.0616, 0.3, 0.0207]),
                       orientation="horizontal", ticks=[0, 0.25, 0.5, 1])
    bar.ax.set_xticklabels(["0", "¼", "½", "1"])
    fig.text(0.375, 0.0660, "share of the number above each strip")
    mp.save(fig, "own_band.png")


if __name__ == "__main__":
    main()
