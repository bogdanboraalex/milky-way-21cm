"""Figure 10: why the map stays empty inside the Sun's orbit."""
import numpy as np
from scipy.optimize import brentq

import hydrogen as h
import mapplot as mp

# Longitude (deg) and orbit radius (kpc) of the two examples. The paper only gives the
# rounded velocity of 70 km/s. These radii are read from the circles in the figure, and
# they give 70.4 and -60.3 km/s.
L_IN, R_IN = 30.0, 5.0           # line of sight through an inner orbit
L_OUT, R_OUT = 120.0, 12.0       # line of sight that stays outside
D_MAX = 16.0                     # kpc, end of panel b
GREY_DISC = "#e6e6e3"


def crossing(l, radius, nearest, farthest):
    """Distance (kpc) between two limits where the line of sight meets an orbit."""
    return brentq(lambda d: h.orbit_velocity(l, d)[1] - radius, nearest, farthest)


def from_above(ax, points):
    """Panel a: orbits, lines of sight and the motion of the gas."""
    ax.add_patch(mp.plt.Circle((0, 0), h.R0, fc=GREY_DISC, ec=mp.GREY, lw=1.0, zorder=0))
    ax.plot(0, 0, "+", color="black", ms=9, mew=1.6)

    for l, length, color in ((L_IN, 15.65, mp.OWN), (L_OUT, 7.65, mp.LAB)):
        x, y = h.to_xy(l, np.array([0, length]))
        ax.plot(x, y, color=color, lw=1.6, zorder=3)
        ax.text(x[1] + 0.4, y[1] - 0.3 if l == L_IN else y[1] + 0.75, f"l = {l:.0f}°",
                color=color, size=8.5, va="center")

    dashed = {"lw": 1.1, "ls": (0, (3.7, 1.6)), "zorder": 2}
    mp.circle(ax, R_IN, color=mp.OWN, **dashed)
    a = np.radians(np.linspace(-35.5, 77.5, 300))    # only a part, to save space
    ax.plot(R_OUT * np.sin(a), R_OUT * np.cos(a), color=mp.LAB, **dashed)

    for l, d, color in points.values():
        x, y = h.to_xy(l, d)
        r = np.hypot(x, y)
        # circular orbits run clockwise here, with the same speed everywhere
        tip = (x + 2.65 * y / r, y - 2.65 * x / r)
        ax.annotate("", tip, (x, y), zorder=4, arrowprops={
            "arrowstyle": "-|>,head_width=0.22,head_length=0.42", "color": "black",
            "lw": 1.1, "shrinkA": 3, "shrinkB": 0, "mutation_scale": 10})
        ax.plot(x, y, "o", color=color, mec="white", mew=0.9, ms=7, zorder=5)

    ax.plot(0, h.R0, "o", color=mp.SUN, mec="black", mew=0.9, ms=7.5, zorder=6)
    ax.text(-0.85, h.R0 + 0.6, "Sun", weight="bold", ha="right", va="center", size=8.5)
    ax.text(-0.38, -1.55, "Galactic\ncentre", ha="right", va="center", linespacing=1.1)
    ax.text(-5.42, 3.3, "Sun's\norbit", color=mp.GREY, ha="center", va="center",
            linespacing=1.15)
    for name, dx, dy, ha in (("near", -0.68, -0.3, "right"), ("far", 0.72, 0.6, "left")):
        x, y = h.to_xy(*points[name][:2])
        ax.text(x + dx, y + dy, name, color=mp.OWN, weight="bold", ha=ha, va="center",
                size=8.5)
    # one kpc is the same length in x and y with these limits
    ax.set_xlim(-9.22, 13.14)
    ax.set_ylim(-9.01, 14.05)
    ax.axis("off")


def along_the_lines(ax, points):
    """Panel b: velocity of the gas against distance."""
    d = np.linspace(0, D_MAX, 400)
    ax.axhline(0, color=mp.GREY, lw=0.7, zorder=1)
    ax.plot(d, h.orbit_velocity(L_IN, d)[0], color=mp.OWN, lw=1.9, zorder=3)
    ax.plot(d, h.orbit_velocity(L_OUT, d)[0], color=mp.LAB, lw=1.9, zorder=3)
    dotted = {"lw": 1.0, "ls": (0, (2, 1.5)), "zorder": 2}
    for l, distance, color in points.values():
        v, _ = h.orbit_velocity(l, distance)
        if l == L_OUT or distance == points["far"][1]:   # near and far share one line
            ax.plot([0, distance], [v, v], color=color, **dotted)
        ax.plot(distance, v, "o", color=color, mec="white", mew=0.9, ms=7, zorder=4)

    near, far, only = (points[name][1] for name in ("near", "far", "only"))
    v_in, v_out = h.orbit_velocity(L_IN, near)[0], h.orbit_velocity(L_OUT, only)[0]
    ax.text(near - 0.55, v_in + 18.7, f"near\n{near:.1f} kpc", color=mp.OWN, ha="right",
            va="center", linespacing=1.12)
    ax.text(far + 0.65, v_in + 16, f"far\n{far:.1f} kpc", color=mp.OWN, va="center",
            linespacing=1.0)
    ax.text(only + 0.5, v_out + 11.5, f"only {only:.1f} kpc", color=mp.LAB, va="center")
    ax.text(13.1, 27, f"l = {L_IN:.0f}°", color=mp.OWN, size=8.5, va="center")
    ax.text(12.1, -79, f"l = {L_OUT:.0f}°", color=mp.LAB, size=8.5, va="center")
    ax.set_xlim(0, D_MAX)
    ax.set_ylim(-150, 150)
    ax.set_xticks(range(0, 17, 4))
    ax.set_yticks(range(-100, 101, 50))
    ax.set_xlabel("distance from the Sun (kpc)", size=9.5)
    ax.set_ylabel("velocity away from us (km/s)", size=9.5, labelpad=0.5)
    ax.tick_params(length=3)


def main():
    # the line of sight comes closest to the centre here, and it meets the inner orbit
    # once before and once after this point
    closest = h.R0 * np.cos(np.radians(L_IN))
    points = {
        "near": (L_IN, crossing(L_IN, R_IN, 0, closest), mp.OWN),
        "far": (L_IN, crossing(L_IN, R_IN, closest, D_MAX), mp.OWN),
        "only": (L_OUT, crossing(L_OUT, R_OUT, 0, D_MAX), mp.LAB),
    }
    for name, (l, d, _) in points.items():
        v, r = h.orbit_velocity(l, d)
        print(f"{name}: l = {l:.0f} deg, v = {v:+.1f} km/s, d = {d:.2f} kpc, R = {r:.2f} kpc")

    fig = mp.plt.figure(figsize=(6.5, 3.5))
    left = fig.add_axes([0.0, 0.0, 0.4923, 0.9429])
    right = fig.add_axes([0.5749, 0.1448, 0.4051, 0.7762])
    from_above(left, points)
    along_the_lines(right, points)
    for x, letter, title in ((0.004, "a", "The Galaxy from above"),
                             (0.500, "b", "Velocity along the two lines of sight")):
        fig.text(x, 0.964, letter, weight="bold", size=10.5)
        fig.text(x + 0.034, 0.964, title, size=9.5)
    mp.save(fig, "why_the_middle_is_empty.png")


if __name__ == "__main__":
    main()
