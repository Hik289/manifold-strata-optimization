# Figure scripts

Each script regenerates figures of the paper as PDF files in this folder. They need only NumPy and Matplotlib and run on a CPU in a few seconds. Run them from the repository root:

```bash
python figures/plot_memory_drift.py         # Figure 2
python figures/plot_learning_curves.py      # Figures 3 and 4
python figures/plot_normalization_bias.py   # Figure 5
```

| Script | Figure in the paper | Input |
| :-- | :-- | :-- |
| [`plot_memory_drift.py`](plot_memory_drift.py) | Figure 2: covariance error versus memory | closed form |
| [`plot_learning_curves.py`](plot_learning_curves.py) | Figure 3: ETTh2 forecasting; Figure 4: MovieLens learning curves | [`curve_data/`](curve_data) |
| [`plot_normalization_bias.py`](plot_normalization_bias.py) | Figure 5: stationary point of the normalized update | closed form |

[`curve_data/`](curve_data) holds, for each of the five methods, the per-epoch training, validation, and test metrics of the configuration that validation selects on ETTh2, MovieLens-100K, and MovieLens-1M, together with its stored optimizer state in bytes. The values were extracted from the run logs of [`experiments/revision/train_new_families.py`](../experiments/revision/train_new_families.py).

Figure 1 is an illustration of the algorithm; its rendering is [`docs/assets/strata_overview.png`](../docs/assets/strata_overview.png).
