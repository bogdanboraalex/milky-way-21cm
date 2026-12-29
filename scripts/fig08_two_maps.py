"""Figure 8: the same map with our telescope and with the LAB survey."""
import matplotlib.patheffects as pe
import numpy as np
from matplotlib.lines import Line2D

import hydrogen as h
import mapplot as mp

SECTOR = 15                                   # deg, width of a sector
SECTORS = range(0, 105, SECTOR)               # marked in the figure
COMPARED = range(-30, 105, SECTOR)            # nine sectors; the paper does not name them


def main():
    maps = mp.load_maps()
    rings = {"own": h.polar_map(h.own_cube())[0], "lab": h.polar_map(h.load_lab_disc())[0]}

    fig = mp.plt.figure(figsize=(6.5, 4.75))
    panels = (("own", "a", "Own telescope, 1.1 m dish", 0.011),
              ("lab", "b", "LAB survey, 25 m and 30 m dishes", 0.511))
    for name, letter, title, left in panels:
        ax = fig.add_axes([left, 0.1554, 0.4785, 0.7887])
        image = mp.face_on(ax, maps[f"{name}_density"], maps["axis_kpc"])
        mp.distance_rings(ax, labels=((10, 231.5), (15, 231.5)))
        mp.sun_and_centre(ax, size=5)
        mp.maser_arms(ax)
        for start in SECTORS:
            r = h.densest_radius(rings[name], start, start + SECTOR)
            azimuth = np.radians(start + SECTOR / 2)
            ax.plot(r * np.sin(azimuth), r * np.cos(azimuth), "s", color=mp.PEAK,
                    mec="black", mew=0.9, ms=5.4, zorder=7)
        # The empty left edge of the disc is cut off
        ax.set_xlim(-12.5, 20.3)
        ax.set_ylim(-19.25, 20.25)
        mp.panel_title(ax, letter, title, x=-0.006, y=1.027, gap=0.071)

    bar = mp.density_bar(fig, image, [0.31, 0.1183, 0.6005, 0.0218])
    bar.ax.xaxis.label.set_size(9.5)
    bar.ax.xaxis.labelpad = 2
    fig.legend(handles=[
        Line2D([], [], marker="s", ls="", color=mp.PEAK, mec="black", mew=0.9, ms=5.4,
               label="brightest band"),
        Line2D([], [], color="white", lw=1.6, label="arms from masers\n(Reid et al. 2019)",
               path_effects=[pe.withStroke(linewidth=3.2, foreground="#1c1c28")]),
    ], loc="lower left", bbox_to_anchor=(0.0065, 0.034), frameon=False, fontsize=8,
        handlelength=1.5, handletextpad=0.75, borderpad=0, borderaxespad=0,
        labelspacing=0.45)
    mp.save(fig, "two_maps.png")

    print("densest ring (kpc)      own     LAB")
    close = 0
    for start in COMPARED:
        own, lab = (h.densest_radius(rings[k], start, start + SECTOR) for k in rings)
        close += abs(own - lab) <= 0.25 + 1e-9        # rings are 0.05 kpc apart
        print(f"{start:4d} to {start + SECTOR:4d} deg   {own:7.2f} {lab:7.2f}")
    print(f"within 0.25 kpc in {close} of {len(COMPARED)} sectors")
    ratio = h.ring_mean(rings["own"]) / h.ring_mean(rings["lab"])
    between = (h.RING_R >= 10) & (h.RING_R <= 19)
    print(f"amount of hydrogen, own / LAB, 10 to 19 kpc: "
          f"{ratio[between].min():.2f} to {ratio[between].max():.2f}")


if __name__ == "__main__":
    main()
