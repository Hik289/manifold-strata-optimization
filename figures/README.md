# Figure scripts

Each script redraws figures of the paper as PDF files. The scripts need only NumPy and Matplotlib and run on a CPU in a few seconds. Run them from the repository root:

```bash
python figures/plot_memory_drift.py         # Figure 2
python figures/plot_learning_curves.py      # Figures 3 and 4
python figures/plot_normalization_bias.py   # Figure 5
```

The PDFs are written into this folder. To preview a change without replacing them, pass another output folder, for example `python figures/plot_learning_curves.py /tmp/preview`.

| Script | Figure in the paper | Output | Input |
| :-- | :-- | :-- | :-- |
| [`plot_memory_drift.py`](plot_memory_drift.py) | Figure 2: covariance error versus memory | `fig_memory_drift.pdf` | closed form |
| [`plot_learning_curves.py`](plot_learning_curves.py) | Figure 3: ETTh2 forecasting<br>Figure 4: MovieLens learning curves | `fig_etth2.pdf`<br>`fig_movielens.pdf` | [`curve_data/`](curve_data) |
| [`plot_normalization_bias.py`](plot_normalization_bias.py) | Figure 5: stationary point of the normalized update | `fig_normalization_bias.pdf` | closed form |

[`strata_style.py`](strata_style.py) holds the style that the three scripts share: serif text in STIX, a Times design like the text of the paper, font sizes given at printed size, light grids, and one color, line style, and marker per method. Each script also checks that no text leaves the canvas or overlaps other text, and prints `layout clean` when none does.

[`curve_data/`](curve_data) holds, for each of the five methods, the per-epoch training, validation, and test metrics of the configuration that validation selects on ETTh2, MovieLens-100K, and MovieLens-1M, together with its stored optimizer state in bytes. The values were extracted from the run logs of [`experiments/revision/train_new_families.py`](../experiments/revision/train_new_families.py).

Figure 1 illustrates the algorithm; its rendering is [`docs/assets/strata_overview.png`](../docs/assets/strata_overview.png).
