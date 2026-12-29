"""Figure 7: the Milky Way with our telescope, seen from above."""
import numpy as np
from matplotlib.lines import Line2D

import hydrogen as h
import mapplot as mp


def main():
    maps = mp.load_maps()
    fig = mp.plt.figure(figsize=(6.5, 7.45))
    ax = fig.add_axes([0.0, 0.125, 1.0, 0.873])
    image = mp.face_on(ax, maps["own_density"], maps["axis_kpc"])
    mp.distance_rings(ax, labels=((10, 218), (15, 218)))
    mp.sun_and_centre(ax, size=8, text=9.2)
    mp.maser_arms(ax, inner=True)

    own, _ = h.plane_spectra(h.MAP_LONGITUDES)
    for l, spectrum in own.items():
        v, _ = h.outer_peaks(l, spectrum)
        r, d = h.place(l, v)
        x, y = h.to_xy(l, d)
        ax.plot(x[r < h.R_MAX], y[r < h.R_MAX], "o", color=mp.PEAK, mec="black", mew=0.8,
                ms=4.6, zorder=6)

    # Galactic longitudes around the edge, as seen from the Sun
    for l in (30, 60, 90, 120, 150, 180, 210):
        a = np.radians(l)
        d = h.R0 * np.cos(a) + np.sqrt(h.R_MAX ** 2 - (h.R0 * np.sin(a)) ** 2)
        x, y = h.to_xy(l, d)
        dx, dy = np.sin(a), -np.cos(a)
        ax.plot([x, x + 0.55 * dx], [y, y + 0.55 * dy], color=mp.GREY, lw=0.9)
        ax.text(x + 1.35 * dx, y + 1.35 * dy, f"{l}°", color=mp.GREY, ha="center",
                va="center", size=8)

    note = {"color": "#aab1bd", "ha": "center", "va": "center", "size": 8, "zorder": 4,
            "linespacing": 1.35,
            "bbox": {"fc": mp.DARK, "ec": "none", "pad": 1.5}}
    ax.text(-13.6, 3.3, "never high enough\nin the sky at 46.7° N", **note)
    ax.text(0.2, -4.55, "not mapped: inside the Sun's\norbit the same velocity comes\n"
            "from two different places", **note)
    legend = ax.legend(handles=[
        Line2D([], [], marker="o", ls="", color=mp.PEAK, mec="black", ms=5,
               label="peaks in our spectra"),
        Line2D([], [], color="white", lw=1.8, label="arms from masers (Reid et al. 2019)"),
        Line2D([], [], color=mp.ORBIT, lw=1, ls=(0, (5, 3)), label="inner arms, same source"),
    ], loc="center", bbox_to_anchor=(-1.2, -14.3), bbox_transform=ax.transData,
        facecolor=mp.DARK, edgecolor="none", framealpha=1, labelcolor="white", fontsize=7.8)
    legend.set_zorder(4)

    ax.set_xlim(-22, 22.35)
    ax.set_ylim(-20.2, 22.4)
    mp.density_bar(fig, image, [0.17, 0.092, 0.66, 0.018])
    mp.save(fig, "milky_way_map.png")


if __name__ == "__main__":
    main()
