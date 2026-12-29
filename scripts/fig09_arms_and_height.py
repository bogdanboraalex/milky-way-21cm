"""Figure 9: the arms and the bend of the disc."""
import numpy as np
from matplotlib.lines import Line2D

import hydrogen as h
import mapplot as mp

ORBIT = "#66707f"                             # darker than on the dark maps
CONTOURS = {1: 0.8, 2: 1.6}                   # height in kpc: line width


def colour_bar(fig, image, left, ticks, label):
    cax = fig.add_axes([left, 0.1118, 0.4005, 0.0202])
    bar = fig.colorbar(image, cax=cax, orientation="horizontal", extend="both",
                       ticks=ticks, format="{x:g}")
    bar.set_label(label, size=8.5, labelpad=2)


def main():
    maps = mp.load_maps()
    axis, density, height = maps["axis_kpc"], maps["own_density"], maps["own_height"]

    # Divide by the mean at the same distance from the centre: only the pattern is left
    rings, _ = h.polar_map(h.own_cube())
    mean = h.ring_mean(rings)
    x, y = np.meshgrid(axis, axis)
    pattern = density / np.interp(np.hypot(x, y), h.RING_R, mean)

    fig = mp.plt.figure(figsize=(6.5, 4.62))
    axes = [fig.add_axes([left, 0.1447, 0.4702, 0.8]) for left in (0.0144, 0.5144)]
    arms = mp.face_on(axes[0], pattern, axis, cmap="PuOr_r", vmin=0.4, vmax=1.6,
                      empty=mp.LIGHT)
    bend = mp.face_on(axes[1], height, axis, cmap="BrBG_r", vmin=-3, vmax=3,
                      empty=mp.LIGHT)
    axes[1].contour(axis, axis, height, levels=list(CONTOURS), colors="black",
                    linewidths=list(CONTOURS.values()), zorder=3)
    mp.maser_arms(axes[0], dark=False)
    for ax, letter, title in zip(axes, "ab", ("The arms", "The bend")):
        mp.distance_rings(ax, labels=((10, 231.5), (15, 231.5)), empty=mp.LIGHT)
        mp.sun_and_centre(ax, dark=False, orbit=ORBIT, size=5)
        ax.set_xlim(-12.5, 20.3)
        ax.set_ylim(-19.25, 20.4)
        mp.panel_title(ax, letter, title, x=-0.013, y=1.024, gap=0.072)
    axes[1].legend(handles=[Line2D([], [], color="black", lw=lw, label=f"{level} kpc above")
                            for level, lw in CONTOURS.items()],
                   loc="lower left", bbox_to_anchor=(0.03, 0.055), frameon=False,
                   fontsize=8, handlelength=1.4, handletextpad=0.8, borderpad=0,
                   borderaxespad=0, labelspacing=0.3)
    colour_bar(fig, arms, 0.0497, [0.5, 0.75, 1, 1.25, 1.5],
               "density divided by the mean of its ring")
    colour_bar(fig, bend, 0.5497, range(-3, 4), "mean height above the plane (kpc)")
    mp.save(fig, "arms_and_height.png")

    sector = (h.RING_AZ >= 60) & (h.RING_AZ <= 90)
    profile = h.nanmean(rings[:, sector], 1) / mean
    # Beyond 16 kpc small extra velocities already move the gas far out (Section 5.3)
    band = np.nanargmax(np.where(h.RING_R < 16, profile, np.nan))
    gap = np.nanargmin(np.where(h.RING_R < h.RING_R[band], profile, np.nan))
    # These are the extreme rings. The paper gives +31% and -23% but not the width it
    # averaged over, and a wider average gives smaller numbers.
    print("60 to 90 deg from the Sun:")
    for name, i in (("band", band), ("gap", gap)):
        print(f"  {name} at {h.RING_R[i]:.2f} kpc: {100 * (profile[i] - 1):+.0f}% "
              "against the mean of the ring")


if __name__ == "__main__":
    main()
