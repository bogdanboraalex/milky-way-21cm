"""Figure 2: where the telescope points, on a map of the whole sky.

The oval (a Mollweide projection) is also used by Figure 4.
"""
import matplotlib.patheffects as pe
import numpy as np
from astropy.coordinates import SkyCoord
from matplotlib.colors import ListedColormap

import hydrogen as h
import mapplot as mp

CENTRE_L = 120.0                          # deg, longitude in the middle of the oval
CELL = 0.5                                # deg, cells of the coloured maps
DISC = "#0b3558"
SKY = "#c2410c"

# Catalogue positions (ICRS, J2000) in deg: right ascension, declination,
# and whether the name stands above (1) or below (-1) the star.
STARS = {
    "Arcturus": (213.915, 19.182, -1),
    "Polaris": (37.955, 89.264, 1),
    "Vega": (279.235, 38.784, 1),
    "Deneb": (310.358, 45.280, 1),
    "Capella": (79.172, 45.998, 1),
    "Cassiopeia": (14.177, 60.717, 1),    # its middle star, gamma Cas
    "Sirius": (101.287, -16.716, -1),
    "Betelgeuse": (88.793, 7.407, -1),
    "Altair": (297.696, 8.868, -1),
}


def oval(east, b):
    """Mollweide projection, x from -2 to 2 and y from -1 to 1.

    east is the longitude in deg counted from CENTRE_L, from -180 to 180.
    Longitude grows to the left.
    """
    # b follows directly from the auxiliary angle t, so we read t off a table
    t = np.linspace(-np.pi / 2, np.pi / 2, 100001)
    table = np.degrees(np.arcsin(np.clip((2 * t + np.sin(2 * t)) / np.pi, -1, 1)))
    t = np.interp(b, table, t)
    return -np.asarray(east) / 90.0 * np.cos(t), np.sin(t)


def from_centre(l):
    return (np.asarray(l, float) - CENTRE_L + 180.0) % 360.0 - 180.0


def sky_cells():
    """Galactic l and b (deg) of the centres of all cells of the map."""
    east = np.arange(-180.0 + CELL / 2, 180.0, CELL)
    b = np.arange(-90.0 + CELL / 2, 90.0, CELL)
    return np.meshgrid((east + CENTRE_L) % 360.0, b)


def draw_sky(ax, values, **colours):
    """Colour the cells of sky_cells(). NaN becomes dark. Adds grid and outline."""
    x, y = oval(*np.meshgrid(np.arange(-180.0, 180.0 + CELL / 2, CELL),
                             np.arange(-90.0, 90.0 + CELL / 2, CELL)))
    edge = oval(np.repeat([-180.0, 180.0], 361),
                np.r_[np.linspace(-90, 90, 361), np.linspace(90, -90, 361)])
    ax.fill(*edge, color=mp.DARK, lw=0, zorder=0)
    image = ax.pcolormesh(x, y, np.ma.masked_invalid(values), zorder=1, **colours)

    grid = {"color": "white", "alpha": 0.29, "lw": 0.5, "zorder": 2}
    for b in (-60, -30, 0, 30, 60):
        ax.plot(*oval(np.array([-180.0, 180.0]), np.full(2, b)), **grid)
    for east in (-120, -60, 0, 60, 120):
        b = np.linspace(-75, 75, 301)
        ax.plot(*oval(np.full(b.shape, east), b), **grid)
    ax.plot(*edge, color="black", lw=0.7, zorder=5)
    ax.set_aspect("equal")
    ax.axis("off")
    return image


def beam_circle(l, b, diameter):
    """l and b (deg) of a circle on the sphere around (l, b)."""
    centre = h.unit_vectors(l, b)
    east = np.array([-np.sin(np.radians(l)), np.cos(np.radians(l)), 0.0])
    north = np.cross(centre, east)
    radius = np.radians(diameter / 2)
    a = np.linspace(0, 2 * np.pi, 361)[:, None]
    p = np.cos(radius) * centre + np.sin(radius) * (np.cos(a) * east + np.sin(a) * north)
    return np.degrees(np.arctan2(p[:, 1], p[:, 0])), np.degrees(np.arcsin(p[:, 2]))


def main():
    fig = mp.plt.figure(figsize=(6.5, 3.95))
    ax = fig.add_axes([0.0, 0.1308, 1.0, 0.8692])
    ax.set_xlim(-2.0207, 2.0207)
    ax.set_ylim(-1.0674, 1.0674)

    altitude = h.top_altitude(*sky_cells())
    altitude[altitude < h.MIN_ALTITUDE] = np.nan
    # the middle part of "Blues": the palest and darkest ends would hide the dots
    blues = ListedColormap(mp.plt.get_cmap("Blues")(np.linspace(0.265, 0.65, 256)))
    image = draw_sky(ax, altitude, cmap=blues, vmin=h.MIN_ALTITUDE, vmax=90)

    l, b, _, disc = h.load_spectra()
    outline = ax.patches[0]
    for chosen, colour in ((disc, DISC), (~disc, SKY)):
        ax.plot(*oval(from_centre(l[chosen]), b[chosen]), "o", color=colour, ms=2.35,
                mew=0, zorder=3, clip_path=outline)

    halo = [pe.withStroke(linewidth=2.6, foreground=(1, 1, 1, 0.85))]
    for name, (ra, dec, side) in STARS.items():
        star = SkyCoord(ra, dec, unit="deg", frame="icrs").galactic
        x, y = oval(from_centre(star.l.deg), star.b.deg)
        ax.plot(x, y, "*", color=mp.SUN, mec="black", mew=0.8, ms=9, zorder=7)
        ax.annotate(name, (x, y), xytext=(0, 5.7 * side), textcoords="offset points",
                    ha="center", va="bottom" if side > 0 else "top", zorder=6,
                    path_effects=halo)

    ax.plot(*oval(from_centre(0.0), 0.0), "+", color="white", ms=8, mew=1.8, zorder=6)
    circle_l, circle_b = beam_circle(45.0, -42.0, h.BEAM)
    ax.plot(*oval(from_centre(circle_l), circle_b), color="black", lw=1.5, zorder=6)
    ax.text(0.601, -0.688, "one beam", ha="center", va="center", zorder=6,
            path_effects=halo)

    light = {"color": "#b9c0cc", "ha": "center", "va": "center",
             "linespacing": 1.35}
    for x, y, text in ((1.505, 0.441, "+30°"), (1.505, -0.367, "−30°"),
                       (1.063, -0.725, "−60°"), (1.476, 0.093, "0°"),
                       (-1.544, 0.093, "240°"), (1.538, -0.151, "Galactic\ncentre"),
                       (-1.596, -0.434, "never higher\nthan 25° at\n46.7° N")):
        ax.text(x, y, text, **light)
    ax.text(1.049, 0.800, "+60°", color="#333333", ha="center", va="center", zorder=6)

    for y, colour, text in (
            (0.0707, DISC, f"{disc.sum()} positions for the map of the disc"),
            (0.0360, SKY, f"{(~disc).sum()} more for the whole sky")):
        fig.add_artist(mp.plt.Line2D([0.0325], [y], marker="o", ms=4.1, mew=0, color=colour))
        fig.text(0.053, y, text, va="center_baseline")

    bar = fig.colorbar(image, cax=fig.add_axes([0.5603, 0.0975, 0.4, 0.0249]),
                       orientation="horizontal", ticks=[25, 45, 65, 90])
    bar.ax.set_xticklabels(["25°", "45°", "65°", "90°"])
    bar.set_label(f"highest altitude at {h.LATITUDE}° N", size=8.5, labelpad=1.5)

    print(f"{disc.sum()} + {(~disc).sum()} positions, beam {h.BEAM:.1f} deg")
    mp.save(fig, "where_we_point.png")


if __name__ == "__main__":
    main()
