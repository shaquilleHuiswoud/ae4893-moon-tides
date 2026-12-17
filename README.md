# Tides and thermal evolution of the Moon (AE4893 Assignment 2B)

Code for the report "Monthly and yearly tides of the Moon: what they tell us about the deep mantle and its thermal history" by Bagad Rana Tuvakkat and Shaquille Huiswoud.

## Install

We used Python 3.13 and DelfTIDE 0.0b2 (commit 4a76d3f).

    pip install -r requirements.txt

## Run

Run the scripts from this folder, in this order. Each script prints its numbers and saves its figure in `figures/`. The `results_*.txt` files are the printed output of our runs.

| Script | Part | Figure | Time |
| --- | --- | --- | --- |
| `part1a_homogeneous.py` | 1a, one-layer Moon and verification | `fig1_homogeneous.png` | < 1 min |
| `part1b_sensitivity.py` | 1b i and ii, layered model and sensitivity | `fig2_sensitivity.png` | < 1 min |
| `part1b_grid.py` | 1b iii, grid search | `fig3_grid.png` | about 2 min the first time |
| `part2a_uniform.py` | 2a, uniform conductive Moon and verification | `fig4_uniform_thermal.png` | about 3 min |
| `part2b_layered.py` | 2b, layered evolution and tidal response | `fig5_layered_evolution.png`, `fig6_tidal_through_time.png` | about 2 min |
| `check_sublayers.py` | 2b, check of the number of tidal sub-layers (Appendix A) | none | < 1 min |

`part1b_grid.py` saves the grid in `results_part1b_grid.npz` and reuses it the next time. Delete that file to compute the grid again.

`moon.py` holds the observations and the layered tidal model of Part 1. `thermal.py` holds the material properties, heat sources and orbit history of Part 2.
