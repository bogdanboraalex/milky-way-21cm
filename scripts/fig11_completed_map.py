"""Figure 11: how a completed map would look.

Right of the dashed line is our map. The longitudes that never rise high enough
in Romania come from the LAB survey, seen through a beam as wide as ours.
"""
import numpy as np

import hydrogen as h
import mapplot as mp

SOUTH_L = np.arange(h.L_MAX, 339.0)           # deg, 224 to 338: the mirror image of 22
SOUTH_RANGE = (h.L_MAX, 338.0)


def southern_cube():
    """The southern LAB sky through our beam: (latitude, longitude, velocity) in K."""
    l, b = np.meshgrid(SOUTH_L, h.GRID_B)
    return h.lab_through_beam(l, b, h.BEAM).reshape(l.shape + (len(h.V),))


def main():
    maps = mp.load_maps()
    axis = maps["axis_kpc"]
    x, y = np.meshgrid(axis, axis)
    south = southern_cube()
    southern, _ = h.density_and_height(south, x, y, grid_l=SOUTH_L, l_range=SOUTH_RANGE)
    density = np.where(np.isfinite(maps["own_density"]), maps["own_density"], southern)

    fig = mp.plt.figure(figsize=(4.6, 5.0))
    ax = fig.add_axes([0.0, 0.1592, 1.0, 0.829])
    image = mp.face_on(ax, density, axis)
    mp.sun_and_centre(ax, labels=False, size=5)
    bold = {"color": "white", "weight": "bold", "ha": "center", "va": "center", "size": 8}
    ax.text(0, 6.65, "Sun", **bold)
    ax.text(0, -1.55, "Galactic centre", **bold)

    # The seam: from just outside the Sun to the edge of the disc at l = 224 deg
    a = np.radians(h.L_MAX)
    edge = h.R0 * np.cos(a) + np.sqrt(h.R_MAX ** 2 - (h.R0 * np.sin(a)) ** 2)
    ax.plot(*h.to_xy(h.L_MAX, np.array([edge, 1.6])), color="white", lw=1.2, ls=(0, (4, 2.4)),
            zorder=5)
    note = {"color": "#333333", "size": 8, "va": "center"}
    ax.text(-20.2, 18.85, "our map ends\nat this line", linespacing=1.5, **note)
    ax.plot([-12.8, -9.95], [18.3, 17.3], color="#333333", lw=0.8)
    ax.text(-20.2, -18.55, "added from the\nsouthern sky", **note)
    ax.text(20.2, -18.75, "our map", ha="right", **note)
    ax.set_xlim(-22.5, 22.5)
    ax.set_ylim(-20.2, 20.3)
    bar = mp.density_bar(fig, image, [0.1594, 0.1253, 0.6805, 0.0197], ticks=(0, 3, 6, 9))
    bar.ax.xaxis.label.set_size(8.5)
    bar.ax.xaxis.labelpad = 2
    mp.save(fig, "completed_map.png")

    # Both sides of the seam, evenly spaced along the line of sight
    d = np.arange(0, edge, 0.05)
    seam = h.to_xy(h.L_MAX, d)
    ours, _ = h.density_and_height(h.own_cube(), *seam)
    theirs, _ = h.density_and_height(south, *seam, grid_l=SOUTH_L, l_range=SOUTH_RANGE)
    print(f"mean density along the seam at l = {h.L_MAX:.0f} deg: ours {h.nanmean(ours):.2f}, "
          f"LAB {h.nanmean(theirs):.2f} solar masses per pc2")


if __name__ == "__main__":
    main()
