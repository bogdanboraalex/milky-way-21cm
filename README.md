# Can a €200 radio telescope map the Milky Way?

Data and code for our paper about a radio telescope for the 21 cm line of hydrogen, made from a 1.1 m satellite dish and a metal can. From Romania we recorded 894 positions in 60 sessions between 6 July and 19 December 2026, and the scripts here turn these recordings into a map of the outer Milky Way.

![The Milky Way with our telescope, seen from above](figures/milky_way_map.png)

## Run it

You need Python 3.12.

```bash
pip install -r scripts/requirements.txt
python3 scripts/run_all.py
```

This takes about half a minute on a laptop. It only reads `data/` and writes the spectra, the maps and Figures 2 to 12 to `results/`.

## What is here

| Folder | What it contains |
|---|---|
| `data/rtl_power_2026-*` | The raw recordings, 1,788 files, sorted by month and session |
| `data/tables` | Our calibrated spectra as they were used for the paper: 388 positions in the disc and 506 for the rest of the sky |
| `data/lab` | The LAB survey in slices of 10 km/s, for the brightness scale and the comparison |
| `scripts` | The analysis, see below |
| `figures` | The figures as they are in the paper |

A raw file is called, for example, `S52_10_l160.00_b+00_on.csv`: session 52, position 10, Galactic longitude 160° and latitude 0°. The file with `_on` is the position itself and the one with `_ref` is its reference position, which is given in the first line of the file. Each row is one sweep of 10 s in the format of `rtl_power`: date, local time, lowest and highest frequency (Hz), step (Hz), number of samples, and then the power in dB.

## The scripts

1. `reduce_rtl_power.py` divides every position by its reference, turns frequency into velocity and sets the brightness scale with LAB.
2. `make_map.py` turns the velocities into distances, makes the maps and prints most of the numbers in Table 2.
3. `fig02_...py` to `fig12_...py` draw one figure each. Figure 1 is a photo montage, so it has no script.

`hydrogen.py` holds the equations and all the constants, and `mapplot.py` the look of the figures.

## Differences from the paper

These aren't the original scripts. Claude Opus 5.6 (Anthropic) wrote them again from the method in the paper, and where the paper doesn't state a setting, it was chosen to match our tables and figures. The map stays nearly the same, but some results are slightly different:

- The brightness factor is 173 K instead of about 175 K.
- The rotation curve (Figure 6) has five of our seven points. The ones at 15° and 40° depend on how much of the line goes into the fit.
- Two of the dots in Figure 7 are at other places, and the lines of equal height in Figure 9b differ at the lower right.
- Between 60° and 90° from the Sun the band has 39% more gas than the average and the gap 26% less. The paper gives 31% and 23%.
- One label in Figure 5 is 59 K instead of 61 K, and three correlations in Figure 12 differ by 0.01.

In Figure 12 only the map of the 1.1 m dish is observed. The dishes of 0.6, 1.8 and 3 m are simulated from the LAB survey.

## Licence and credits

The code is under the [MIT licence](LICENSE). Our recordings, tables and figures are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), so you can use them if you name the source.

The files in `data/lab` are not ours. They come from the Leiden/Argentine/Bonn survey, in the maps that Land & Slosar made from it, which we took from NASA's [LAMBDA archive](https://lambda.gsfc.nasa.gov/). If you use them, please cite:

- Kalberla, P. M. W., Burton, W. B., Hartmann, D., et al. 2005, A&A, 440, 775, [doi:10.1051/0004-6361:20041864](https://doi.org/10.1051/0004-6361:20041864)
- Land, K., & Slosar, A. 2007, PhRvD, 76, 087301, [doi:10.1103/PhysRevD.76.087301](https://doi.org/10.1103/PhysRevD.76.087301)
