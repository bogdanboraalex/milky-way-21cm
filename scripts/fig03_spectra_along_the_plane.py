"""Figure 3: hydrogen along the Galactic plane, all spectra and three examples."""
from matplotlib.colors import PowerNorm

import hydrogen as h
import mapplot as mp

EXAMPLES = (30, 120, 210)        # deg, longitudes of panels b to d
T_TOP = 70.0                     # K, upper end of the colours


def all_spectra(fig):
    """Panel a: brightness by longitude and velocity at b = 0."""
    ax = fig.add_axes([0.0851, 0.4747, 0.8, 0.4753])
    plane = h.own_cube()[h.B_MAX]                    # row b = 0: (longitude, velocity)
    # square-root colours, so that the faint Outer arm is visible next to the local gas
    image = ax.pcolormesh(h.GRID_L, h.V, plane.T, cmap="magma", shading="gouraud",
                          norm=PowerNorm(0.5, vmin=0, vmax=T_TOP))
    ax.set_xlim(229, 16)
    ax.set_ylim(-140, 150)
    ax.set_xticks(range(210, 29, -30), [f"{l}°" for l in range(210, 29, -30)])
    ax.set_yticks(range(-100, 101, 50))
    ax.set_xlabel("Galactic longitude along the plane", size=8.5, labelpad=1)
    ax.set_ylabel("velocity (km/s)", size=8.5, labelpad=1)
    ax.tick_params(length=3)
    mp.panel_title(ax, "a", "All spectra along the Milky Way", y=1.04, gap=0.0425)

    # text, its centre, and the start and end of the line to the gas (deg, km/s)
    for text, centre, start, end in (
            ("Perseus arm", (162, -88), (153, -76), (134, -50)),
            ("Outer arm", (112, -126), (106, -113.5), (98, -98)),
            ("fastest gas gives\nthe rotation curve", (77, 112), (57, 107), (32, 100))):
        ax.text(*centre, text, color="white", ha="center", va="center", linespacing=1.2)
        ax.plot(*zip(start, end), color="white", lw=0.9)

    bar = fig.colorbar(image, cax=fig.add_axes([0.905, 0.4747, 0.016, 0.4753]),
                       extend="max", ticks=[0, 5, 10, 20, 40, 60])
    bar.set_label("brightness temperature (K)", size=8.5, labelpad=2)
    bar.ax.tick_params(length=3)
    bar.ax.minorticks_off()


def one_spectrum(ax, own, lab):
    """Panels b to d: every slice is drawn as a step 10 km/s wide."""
    edges = [v - h.DV / 2 for v in h.V] + [h.V[-1] + h.DV / 2]
    ax.stairs(lab, edges, fill=True, color="#d3d3d1")
    ax.stairs(lab, edges, color=mp.LAB, lw=0.9)
    ax.stairs(own, edges, color=mp.OWN, lw=1.9)
    ax.set_xlim(-140, 140)
    ax.set_ylim(0, 122)
    ax.set_xticks([-100, 0, 100])
    ax.set_yticks([0, 40, 80, 120])
    ax.set_xlabel("velocity (km/s)", size=8.5, labelpad=2)
    ax.tick_params(length=3)


def main():
    fig = mp.plt.figure(figsize=(6.5, 5.0))
    all_spectra(fig)

    own, lab = h.plane_spectra(EXAMPLES)
    axes = [fig.add_axes([x, 0.1047, 0.285, 0.2253]) for x in (0.0851, 0.3949, 0.7051)]
    for ax, letter, l in zip(axes, "bcd", EXAMPLES):
        one_spectrum(ax, own[l], lab[l])
        mp.panel_title(ax, letter, f"Longitude {l}°", y=1.085, gap=0.119)
        if letter != "b":
            ax.set_yticklabels([])
    axes[0].set_ylabel("brightness (K)", size=8.5)

    for text, middle, line in (("Perseus\narm", (-78, 100.5), ((-62, 82), (-58, 77.5))),
                               ("Outer\narm", (-110, 52.5), ((-101, 34), (-96.5, 24)))):
        axes[1].text(*middle, text, ha="center", va="center", size=8, linespacing=1.0)
        axes[1].plot(*zip(*line), color="black", lw=0.8)
    axes[2].text(-132, 105, "LAB survey", color=mp.LAB, weight="bold", va="center")
    axes[2].text(-132, 87, "own telescope", color=mp.OWN, weight="bold", va="center")
    mp.save(fig, "spectra_along_the_plane.png")

    for l in EXAMPLES:
        for name, spectrum in (("own", own[l]), ("LAB", lab[l])):
            v, t = h.peaks(spectrum)
            print(f"l = {l:3d}, {name}: peaks at",
                  ", ".join(f"{a:+.0f} km/s ({b:.0f} K)" for a, b in zip(v, t)))


if __name__ == "__main__":
    main()
