"""Figure 6: rotation curve from the fastest gas, our telescope and LAB."""
import numpy as np

import hydrogen as h
import mapplot as mp


def main():
    own_spectra, lab_spectra = h.plane_spectra(h.TANGENT_LONGITUDES)
    own, lab = h.rotation_curve(own_spectra), h.rotation_curve(lab_spectra)

    fig = mp.plt.figure(figsize=(6.5, 2.9))
    ax = fig.add_axes([0.0949, 0.2149, 0.8856, 0.7598])
    r = np.linspace(3, 7.4, 50)                      # kpc, the curve is valid from 3 kpc
    ax.plot(r, h.published_curve(r), color=mp.GREY, lw=1.7, zorder=1)
    _, radius, speed, error = lab.T
    ax.errorbar(radius, speed, error, fmt="s", color=mp.LAB, mfc="white", mew=1.3, ms=5.5,
                elinewidth=0.9, capsize=2.4, capthick=0.9, zorder=2)
    # white rims keep our points apart from the squares behind them
    _, radius, speed, error = own.T
    ax.errorbar(radius, speed, error, fmt="o", color=mp.OWN, mec="white", mew=0.8, ms=7,
                elinewidth=0.9, capsize=2.4, capthick=0.6, zorder=3)

    # the labels sit next to the innermost point of each telescope
    ax.text(lab[0, 1] - 0.07, lab[0, 2] + 4.5, "LAB survey", color=mp.LAB, weight="bold",
            size=8.5)
    ax.text(own[0, 1] + 0.15, own[0, 2], "own telescope", color=mp.OWN, weight="bold",
            size=8.5, va="center_baseline")
    ax.text(6.5, 213.8, "published curve", color=mp.GREY, size=8.5, ha="center",
            va="center")
    ax.plot([6.53, 6.61], [216.7, h.published_curve(6.61) - 1.2], color=mp.GREY, lw=0.7)

    ax.set_xlim(1.85, 7.45)
    ax.set_ylim(183, 247)
    ax.set_xticks(range(2, 8))
    ax.set_yticks(range(190, 241, 10))
    ax.set_xlabel("distance from the Galactic centre (kpc)", size=9.5, labelpad=2)
    ax.set_ylabel("rotation speed (km/s)", size=9.5)
    ax.tick_params(length=3)
    mp.save(fig, "rotation_curve.png")

    for name, curve in (("own telescope", own), ("LAB survey", lab)):
        print(name)
        for l, radius, speed, error in curve:
            print(f"  l = {l:2.0f} deg  R = {radius:.2f} kpc  V = {speed:.1f} +- {error:.1f} km/s")


if __name__ == "__main__":
    main()
