"""Shared look of the figures: fonts, colours and the parts of the face-on maps."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np

import hydrogen as h

DARK = "#3b404c"          # places that could not be mapped
LIGHT = "#e2e6e9"         # the same on the light maps of Figure 9
ORBIT = "#b9c0cc"
SUN = "#ffd43b"
PEAK = "#7fdfff"
OWN = "#1f6fb4"           # our telescope
LAB = "#333333"           # LAB survey
GREY = "#6b6b6b"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "Helvetica", "DejaVu Sans"],
    "font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9.5,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.8, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False,
})


def save(fig, name):
    h.FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(h.FIGURES / name, facecolor="white")
    plt.close(fig)
    print("saved", (h.FIGURES / name).relative_to(h.ROOT))


def panel_title(ax, letter, text, x=0.0, y=1.02, gap=0.07):
    ax.text(x, y, letter, transform=ax.transAxes, weight="bold", size=10.5, va="bottom")
    ax.text(x + gap, y, text, transform=ax.transAxes, size=9.5, va="bottom")


def load_maps():
    path = h.RESULTS / "maps.npz"
    if not path.exists():
        raise SystemExit("results/maps.npz is missing: run make_map.py first")
    return np.load(path)


def circle(ax, r, **kwargs):
    a = np.linspace(0, 2 * np.pi, 721)
    return ax.plot(r * np.cos(a), r * np.sin(a), **kwargs)


def face_on(ax, values, axis, cmap="magma", vmin=0, vmax=9, empty=DARK, norm=None):
    """Draw one map of the disc on a grey circle of 20 kpc."""
    ax.add_patch(plt.Circle((0, 0), h.R_MAX, color=empty, lw=0, zorder=0))
    half = (axis[1] - axis[0]) / 2
    extent = (axis[0] - half, axis[-1] + half) * 2
    limits = {"norm": norm} if norm is not None else {"vmin": vmin, "vmax": vmax}
    image = ax.imshow(values, origin="lower", extent=extent, cmap=cmap,
                      interpolation="nearest", zorder=1, **limits)
    ax.set_aspect("equal")
    ax.axis("off")
    return image


def sun_and_centre(ax, dark=True, labels=True, size=6, orbit=ORBIT, text=8):
    ink = "white" if dark else "black"
    circle(ax, h.R0, color=orbit, lw=0.9, zorder=3)
    ax.plot(0, 0, "+", color=ink, ms=size + 2, mew=1.5, zorder=6)
    ax.plot(0, h.R0, "o", color=SUN, mec="black", mew=0.9, ms=size, zorder=7)
    if labels:
        ink = "white" if dark else "#333333"
        halo = [pe.withStroke(linewidth=2.5, foreground=DARK if dark else LIGHT)]
        ax.text(-0.85, h.R0, "Sun", color=ink, weight="bold", ha="right", va="center",
                size=text, zorder=8, path_effects=halo)
        ax.text(0, -1.0, "Galactic centre", color=ink, weight="bold", ha="center",
                va="top", size=text, zorder=8)


def distance_rings(ax, radii=(5, 10, 15), labels=((10, 222), (15, 218)), empty=DARK,
                   color="#8d95a3"):
    """Dotted rings; labels are (radius, angle in deg from the x axis)."""
    for r in radii:
        circle(ax, r, color=color, lw=0.6, ls=(0, (1.5, 2.5)), zorder=2)
    for r, angle in labels:
        ax.text(r * np.cos(np.radians(angle)), r * np.sin(np.radians(angle)), f"{r} kpc",
                color="#aab1bd" if empty == DARK else GREY, ha="center", va="center",
                size=8, zorder=4, bbox={"fc": empty, "ec": "none", "pad": 1.5})


def maser_arms(ax, dark=True, labels=True, inner=False):
    """Perseus and Outer arm of Reid et al. (2019), and the inner arms if asked."""
    line, edge = ("white", "#1c1c28") if dark else ("black", "white")
    for name in ("Perseus", "Outer"):
        x, y = h.arm(name)
        ax.plot(x, y, color=line, lw=1.6, zorder=5, solid_capstyle="butt",
                path_effects=[pe.withStroke(linewidth=3.2, foreground=edge)])
        if labels:
            ax.text(x[0] - 0.25, y[0], f"{name} arm", ha="right", va="center", size=8,
                    color="white" if dark else "#333333", zorder=8,
                    path_effects=[pe.withStroke(linewidth=2, foreground=DARK if dark else LIGHT)])
    if inner:
        for name in ("Norma", "Sct-Cen", "Sgr-Car", "Local"):
            ax.plot(*h.arm(name), color=ORBIT, lw=1, ls=(0, (5, 3)), zorder=3)


def density_bar(fig, image, rect, ticks=range(10)):
    cax = fig.add_axes(rect)
    bar = fig.colorbar(image, cax=cax, orientation="horizontal", extend="max",
                       ticks=list(ticks))
    bar.set_label("hydrogen surface density (solar masses per square parsec)", size=9)
    return bar
