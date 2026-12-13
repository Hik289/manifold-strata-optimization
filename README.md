<div align="center">

<h1>STRATA: Nested Multi-Timescale Subspaces<br>for Memory-Efficient Adaptive Optimization</h1>

<i>Official PyTorch implementation</i>

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F)](LICENSE)

[Method](#method) &nbsp;·&nbsp; [Theory](#theory) &nbsp;·&nbsp; [Results](#results) &nbsp;·&nbsp; [Getting Started](#getting-started) &nbsp;·&nbsp; [Reproduction](#reproducing-the-paper) &nbsp;·&nbsp; [Citation](#citation) &nbsp;·&nbsp; [简体中文](docs/README.zh-CN.md)

</div>

<p align="center">
  <a href="docs/assets/strata_overview.png">
    <img src="docs/assets/strata_overview.png" width="100%" alt="One STRATA iteration. Top row: a nested flag splits the gradient into three blocks and a residual; each block runs Adam on its projection, and the lifted blocks and the normalized residual form the weight update. Bottom row: multi-timescale covariance sketches, a Riemannian ascent step on the flag energy with a QR retraction every tau steps, and a Procrustes alignment that rotates the first moments and resets the second moments.">
  </a>
</p>
<p align="center"><sub><b>Figure 1.</b> One STRATA iteration for a matrix parameter W ∈ ℝ<sup>m×d</sup> with K = 3 blocks. <i>Top:</i> the update at every step, in which each block runs Adam on its projection Z<sub>k</sub> = G<sub>t</sub>U<sub>t</sub><sup>[k]</sup> of the gradient and the residual G<sub>⊥</sub> takes a normalized step. <i>Bottom:</i> the sketches, updated at every step, and the flag refresh every τ steps, which moves the flag by one Riemannian ascent step and rotates the first moments with it.</sub></p>

**TL;DR.** Low-rank optimizers compress Adam's state into one gradient subspace estimated at one timescale, but no single memory can serve directions that drift at different rates. STRATA stores the state on a *flag*, a chain of nested subspaces whose core keeps the longest gradient memory and whose outer layers keep progressively shorter ones, so one rank budget holds a stable core and responsive outer layers.

## Abstract

Adaptive optimizers store two moments for every parameter, so their state alone is twice the size of the model. Low-rank methods compress this state into one gradient subspace estimated at one timescale. This forces a compromise when the gradient geometry drifts: a long memory suppresses noise but lags behind the drift, while a short memory follows the drift but amplifies noise. We show that no single memory can serve directions that drift at different rates, and we propose STRATA, which stores the optimizer state on a flag, a chain of nested subspaces whose inner core follows the longest gradient memory and whose outer layers follow progressively shorter ones. STRATA refreshes the flag by Riemannian ascent on a multi-timescale energy and carries the Adam moments across refreshes by Procrustes transport. We prove that if the covariances commute, optimal flags assign directions to timescales exactly, that flag tracking has sharp noise and drift gains, and that convergence, stability, and PAC-Bayes guarantees hold for the full, evolving optimizer state. We find that on all five drifting real-data tasks, STRATA beats both a same-rank single subspace and a non-nested multi-timescale variant, and on ETTh2 forecasting it reaches the lowest error of all methods with about a third of AdamW's optimizer state.

## News

- **[2026-12-13]** Synced with the current revision of the paper. Figures 2–5 are redrawn in the style of the paper, and [`figures/`](figures) reproduces them exactly.
- **[2026-12-11]** Updated to the revised paper: abstract, theorem numbering, and the relative-error, ablation, and equal-state results. [`figures/`](figures) now regenerates Figures 2–5.
- **[2026-11-05]** Initial release of the optimizer, the baselines, the training scripts, and the numerical checks.

## Method

### One memory cannot serve every drift rate

Projection methods estimate the gradient covariance $`C_t`$ online, at a single timescale for the whole subspace. The standard estimate is an exponential moving average with memory $`\rho=1-h`$, which averages about $`1/h`$ recent gradients. Its error is dominated by a noise term that grows with $`h`$ and a drift term that shrinks with it (Corollary 4.7):

```math
f_\nu(h)=\underbrace{\sqrt{v\iota\,h}}_{\text{noise}}+\underbrace{\frac{\nu}{h}}_{\text{drift}},
\qquad
h_\nu=\arg\min_{h\gt 0}f_\nu(h)=\Big(\frac{4\nu^{2}}{v\iota}\Big)^{1/3},
```

where $`v\iota`$ measures the gradient noise and $`\nu`$ is the drift of $`C_t`$ per step. The best memory therefore depends on the drift rate, and drift-to-noise ratios that span three orders of magnitude call for memories from $`\rho=0.9`$ to $`\rho=0.999`$ (Figure 2). For two drift rates a factor $`r`$ apart, the best single memory is $`\mathsf m(r)\sim\frac23\,2^{-1/3}r^{2/9}`$ times worse than optimal for one of them, and $`\mathsf m(10^3)\gt 2.5`$ (Proposition 4.8).

<p align="center">
  <img src="docs/assets/memory_drift.png" width="58%" alt="Covariance error relative to its minimum versus the averaging rate h on a log scale, for slow, medium, and fast drift; the three curves have their minima at rho = 0.999, 0.98, and 0.9.">
</p>
<p align="center"><sub><b>Figure 2.</b> Covariance error versus memory. Leading error √(vιh) + ν/h of the moving average, relative to its minimum, for slow, medium, and fast drift. The three optima are the memories ρ = 0.999, 0.98, and 0.9 that STRATA uses.</sub></p>

### A nested multi-timescale state

For a weight matrix with gradient $`G_t\in\mathbb R^{m\times d}`$, $`d\le m`$, STRATA fixes ranks $`r_1\lt\cdots\lt r_K=R`$ and memories $`\rho_1\gt\cdots\gt\rho_K`$, and splits an orthonormal basis $`U=[U^{[1]},\dots,U^{[K]}]\in\mathbb R^{d\times R}`$ into blocks. The prefix projectors $`P_k=\sum_{j\le k}U^{[j]}U^{[j]\top}`$ span nested subspaces $`\mathrm{range}\,P_1\subset\cdots\subset\mathrm{range}\,P_K`$. This chain is invariant under rotations within each block, so the state lives on a flag manifold, and $`K=1`$ recovers the Grassmannian of single-subspace methods. With covariance estimates $`C_k`$ at memory $`\rho_k`$ and weights $`\omega_k\gt 0`$, STRATA tracks maximizers of the multi-timescale flag energy

```math
\Phi(U;C)=\sum_{k=1}^{K}\omega_k\,\mathrm{tr}\big(P_kC_k\big)
=\sum_{j=1}^{K}\mathrm{tr}\big(U^{[j]\top}A_jU^{[j]}\big),
\qquad
A_j=\sum_{k=j}^{K}\omega_kC_k .
```

A direction placed in block $`j`$ is scored by $`A_j`$, which collects every memory no longer than $`\rho_j`$. The core therefore favors directions with energy at every timescale, while the outermost block sees only the shortest memory: persistent directions settle in the core, and transient ones occupy the outer blocks as long as they carry energy.

### One iteration

| Step | What STRATA does | When |
| :-- | :-- | :-: |
| **Sketch** | Updates one Nyström sketch per memory, $`Y_k\leftarrow\rho_kY_k+(1-\rho_k)\,G_t^\top(G_t\Omega_k),`$ so no $`d\times d`$ covariance is ever stored. | every&nbsp;step |
| **Update** | Runs Adam on each block projection $`Z_k=G_tU^{[k]}`$ and takes a normalized step on the residual $`G_\perp=G_t(I-UU^\top)`$, which keeps no state. | every&nbsp;step |
| **Refresh** | Takes one Riemannian ascent step on $`\Phi`$ with the sketched covariances and retracts by QR. | every&nbsp;<i>τ</i>&nbsp;steps |
| **Transport** | Aligns each new block with the old one by orthogonal Procrustes, rotates its first moment with it, and restarts its second moment with a separate bias-correction counter. | every&nbsp;<i>τ</i>&nbsp;steps |

The weight update combines the lifted blocks with the residual step and decoupled weight decay:

```math
D_t=\sum_{k=1}^{K}a_k\,\frac{\widehat M_k}{\sqrt{\widehat V_k}+\epsilon}\,U^{[k]\top}
+a_\perp\,\frac{G_\perp}{\lVert G_\perp\rVert_F/\sqrt{md}+\epsilon},
\qquad
W_{t+1}=(1-\eta_t\lambda)\,W_t-\eta_t D_t .
```

For $`W\in\mathbb R^{m\times d}`$ with $`d\le m`$, STRATA stores $`2mR+dR+2d\sum_k s_k`$ numbers for the moments, the flag, and the sketches with their probes, where $`s_k=\min(d,r_k+p),`$ against $`2md`$ for AdamW. With ranks $`(16,32,64)`$ and $`p=8`$, the ratio is $`0.10`$ for a $`4096\times1024`$ matrix but $`1.81`$ for a $`128\times128`$ matrix, so all results report the state measured from checkpoints.

## Theory

The analysis characterizes the flags that the refresh seeks, bounds how well noisy averages estimate and track them, proves convergence with the evolving state, and bounds the generalization error of the full state. Results numbered 4.x are stated in Section 4 of the paper, the others in Appendix B, which proves all of them.

<p align="center"><sub><b>Table 1.</b> Main theoretical results.</sub></p>

| Result | Statement | Paper |
| :-- | :-- | :-: |
| **Optimal flags are integral assignments** | For commuting covariances, maximizing $`\Phi`$ over flags is a linear assignment of eigendirections to blocks, and its linear relaxation has the same value. | Thm&nbsp;4.2 |
| **Nesting is lossless under a common order** | If the covariances share an eigenvalue order, one flag is optimal for every prefix at once. | Cor&nbsp;B.2.6 |
| **One memory cannot serve two drift rates** | For drift rates a factor $`r`$ apart, the best single memory loses a factor $`\mathsf m(r)`$ on one of them, and $`\mathsf m`$ grows without bound. | Prop&nbsp;4.8 |
| **Flag tracking contracts with sharp gains** | Each refresh contracts the tracking error by a factor $`q\lt 1`$, and drift and noise enter with the sharp gains $`1/(1-q)`$ and $`\xi^2/(1-q^2)`$. | Thm&nbsp;4.11 |
| **Coordinatewise Adam depends on the basis** | Adam's update changes under rotations within a block, so second moments cannot be transported exactly, and STRATA restarts them. | Prop&nbsp;B.4.15 |
| **Stationarity with an evolving state** | Nonconvex stationarity and a PL rate hold for an evolving preconditioner, with the momentum lag, transport, and normalization errors made explicit. | Thm&nbsp;4.15,<br>Cor&nbsp;4.16 |
| **Convergence of the implemented update** | With the current-gradient normalizer that STRATA uses, $`\frac1T\sum_t\mathbb E\lVert\nabla F(w_t)\rVert^2=O(T^{-1/2})`$ up to a normalization defect. | Thm&nbsp;4.18 |
| **Full-state stability of order $`1/n`$** | Replace-one stability couples the parameters, the flag, the sketches, and both moments, and the generalization gap is $`O(1/n)`$ whenever the coupled recursion contracts. | Thm&nbsp;4.19 |
| **Flag-aligned PAC-Bayes bound** | Each block contributes the logarithm of its own average curvature to the complexity, instead of one worst-case curvature for all directions. | Thm&nbsp;4.22 |
| **Refining the flag lowers the complexity** | Splitting a block into sub-blocks of unequal average curvature strictly lowers the PAC-Bayes complexity. | Prop&nbsp;B.12.7 |

## Results

We compare STRATA with AdamW, GaLore with periodic SVD, and two controls of the same rank. **Single-Grassmann** is STRATA with $`K=1`$, a single subspace with the same sketches, refresh, transport, and residual step, and **Independent-Grassmann** tracks one subspace per memory without nesting, so the two controls isolate the multi-timescale state and nesting, respectively. All methods train for 1000 epochs with the same model, learning-rate schedule, gradient clipping, and precision, and get the same search budget: six candidates on the drifting tasks and two learning rates elsewhere. We select on the validation metric averaged over the last 100 epochs and report the test metric over the same window. STRATA uses ranks $`(R/4,R/2,R)`$, with $`R=32`$ on the drifting tasks and $`R=64`$ elsewhere, and memories $`\rho=(0.999,0.98,0.9)`$ on every task.

<p align="center"><sub><b>Table 2.</b> Drifting real data and continual learning. Test metric over the last 100 epochs (↓/↑: lower/higher is better); best in <b>bold</b>, second <ins>underlined</ins>. State: STRATA's optimizer state relative to AdamW.</sub></p>

<table align="center">
  <thead>
    <tr>
      <th align="left">Task</th>
      <th align="center">Metric</th>
      <th align="center">STRATA</th>
      <th align="center">Single&#8209;G</th>
      <th align="center">Indep.</th>
      <th align="center">AdamW</th>
      <th align="center">GaLore</th>
      <th align="center">State</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="8"><i>Drifting real data</i></td></tr>
    <tr><td>ETTh2</td><td align="center">MSE&nbsp;↓</td><td align="center"><b>1.744</b></td><td align="center">2.380</td><td align="center">2.189</td><td align="center">2.169</td><td align="center"><ins>1.792</ins></td><td align="center">0.37×</td></tr>
    <tr><td>MovieLens-100K</td><td align="center">RMSE&nbsp;↓</td><td align="center">0.969</td><td align="center">1.005</td><td align="center">1.018</td><td align="center"><b>0.933</b></td><td align="center"><ins>0.958</ins></td><td align="center">0.33×</td></tr>
    <tr><td>MovieLens-1M</td><td align="center">RMSE&nbsp;↓</td><td align="center">1.051</td><td align="center">1.094</td><td align="center">1.081</td><td align="center"><ins>0.981</ins></td><td align="center"><b>0.917</b></td><td align="center">0.27×</td></tr>
    <tr><td>Gas drift, fine&#8209;tuning</td><td align="center">Acc.&nbsp;(%)&nbsp;↑</td><td align="center"><ins>85.45</ins></td><td align="center">85.38</td><td align="center">80.66</td><td align="center">82.34</td><td align="center"><b>90.66</b></td><td align="center">0.55×</td></tr>
    <tr><td>Gas drift, replay</td><td align="center">Acc.&nbsp;(%)&nbsp;↑</td><td align="center"><ins>96.51</ins></td><td align="center">96.41</td><td align="center">96.34</td><td align="center"><b>96.54</b></td><td align="center">96.23</td><td align="center">0.55×</td></tr>
    <tr><td colspan="8"><i>Continual learning</i></td></tr>
    <tr><td>Rotated MNIST, fine&#8209;tuning</td><td align="center">Acc.&nbsp;(%)&nbsp;↑</td><td align="center">57.66</td><td align="center">57.11</td><td align="center">57.28</td><td align="center"><b>62.19</b></td><td align="center"><ins>59.69</ins></td><td align="center">0.58×</td></tr>
    <tr><td>Rotated MNIST, replay</td><td align="center">Acc.&nbsp;(%)&nbsp;↑</td><td align="center">88.58</td><td align="center">87.17</td><td align="center">87.14</td><td align="center"><b>90.72</b></td><td align="center"><ins>88.88</ins></td><td align="center">0.58×</td></tr>
  </tbody>
</table>

**Nesting beats both geometric baselines.** On all seven drifting and continual tasks, STRATA has a lower test error than both the same-rank single subspace and the non-nested Independent variant (Tables 2 and 3). With one memory for every direction, a single subspace either lags behind fast directions or is noisy on slow ones. Independent has all three memories but beats the single subspace on only three tasks, because each of its subspaces re-estimates the leading directions, while the outer blocks of a flag are orthogonal to the core and add new directions. The gain therefore comes from nesting.

<p align="center"><sub><b>Table 3.</b> Relative test error. Change in test error (%) from the same-rank Single-Grassmann (error rate for classification); negative values favor the method, and the better of the two is in <b>bold</b>.</sub></p>

<div align="center">

| Task | STRATA | Independent |
| :-- | :-: | :-: |
| ETTh2 | **−26.7** | −8.0 |
| MovieLens-100K | **−3.6** | +1.2 |
| MovieLens-1M | **−4.0** | −1.2 |
| Gas drift, fine-tuning | **−0.5** | +32.2 |
| Gas drift, replay | **−2.7** | +1.8 |
| Rotated MNIST, fine-tuning | **−1.3** | −0.4 |
| Rotated MNIST, replay | **−11.0** | +0.2 |
| *Tasks with lower error* | ***7/7*** | *3/7* |

</div>

**Lowest forecasting error with a third of the state.** On ETTh2, STRATA has the lowest test error of all five optimizers, 20% below AdamW, with 37% of AdamW's state (Figure 3c). AdamW fits the training period best, but all test errors rise after an early minimum, and that of STRATA rises the least (Figure 3a,b), consistent with a core that averages the gradient geometry over about a thousand steps.

<p align="center">
  <img src="docs/assets/etth2_curves.png" width="100%" alt="Three panels on ETTh2: training MSE and test MSE over 1000 epochs for STRATA, Single-Grassmann, Independent, GaLore, and AdamW, and the reported test MSE against optimizer state relative to AdamW, where STRATA has the lowest error at 0.37 of AdamW's state.">
</p>
<p align="center"><sub><b>Figure 3.</b> ETTh2 forecasting. (a) Training and (b) test MSE (thick: 25-epoch moving average); (c) reported test MSE versus optimizer state relative to AdamW.</sub></p>

**Larger gains when drift rates differ.** On MovieLens, nesting lowers the error of the single subspace by about 4% with at most a third of AdamW's state, and the held-out error of STRATA rises least among the geometric methods. On gas-sensor drift, STRATA ranks second in both settings with about half of AdamW's state. On Rotated MNIST, replay raises its gain over the single subspace from 0.55 to 1.41 points. Replay mixes rotations whose directions drift at different rates, which one memory cannot serve but a flag can.

**Every component matters.** Each of the ten ablations in Table 4 lowers test accuracy on PubMed with GraphSAGE, where STRATA beats the single subspace and AdamW. Freezing the flag, dropping moment transport, and reversing the memories cost the most (3.7–4.0 points). As the analysis predicts, the flag must move, the moments must follow it, and the core must keep the longest memory.

<p align="center"><sub><b>Table 4.</b> Ablations on PubMed/GraphSAGE. Change in test accuracy (points) from the full STRATA (71.62%).</sub></p>

<div align="center">

| Component | Variant | Change |
| :-- | :-- | :-: |
| Flag refresh | Frozen after warm-up | −3.98 |
| | SVD of pooled covariance | −2.07 |
| | Fixed random flag | −1.46 |
| Moments | No transport | −3.80 |
| | Heterogeneous decays | −0.79 |
| | Least-squares transport | −0.72 |
| Memories | Reversed ($`\rho`$ increasing) | −3.70 |
| | Equal ($`\rho_k=0.98`$) | −1.43 |
| Update weights | No residual step ($`a_\perp=0`$) | −2.26 |
| | Equal block weights | −0.44 |

</div>

**Extra state does not explain the gain.** STRATA keeps three sketches and thus more state than the single subspace of the same rank. Under the same six-candidate search over learning rate and flag step, a single subspace of rank 82, whose stored state matches that of STRATA (2.31 vs. 2.32 MiB), reaches 72.92% on PubMed/GraphSAGE, below the 73.38% of STRATA (Table 12 of the paper).

<details>
<summary><b>Static benchmarks</b> (Tables 14 and 15 of the paper)</summary>

<br>

Nesting also helps without data drift. STRATA improves on the same-rank single subspace in every static setting, by up to 3.7 points on PubMed/GraphSAGE, and on AdamW in the three citation-graph settings. Even without data drift, the gradient covariance moves with the parameters, so directions settle at different times, and the flag keeps the settled ones in its core. The stored state of STRATA is 38–78% of that of AdamW, while its peak memory stays within 4% of AdamW's, because weights, gradients, and activations dominate the peak memory of these small models.

<p align="center"><sub><b>Static benchmarks.</b> Test accuracy (%) at rank 64 of the configuration that validation selects from two learning rates; best in <b>bold</b>. State and peak memory: those of STRATA relative to AdamW.</sub></p>

<table align="center">
  <thead>
    <tr>
      <th align="left">Setting</th>
      <th align="center">STRATA</th>
      <th align="center">Single&#8209;G</th>
      <th align="center">Indep.</th>
      <th align="center">AdamW</th>
      <th align="center">GaLore</th>
      <th align="center">State</th>
      <th align="center">Peak&nbsp;memory</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="8"><i>Citation graphs</i></td></tr>
    <tr><td>CiteSeer, GraphSAGE</td><td align="center">55.75</td><td align="center">53.98</td><td align="center">55.84</td><td align="center">55.30</td><td align="center"><b>65.12</b></td><td align="center">0.38×</td><td align="center">0.96×</td></tr>
    <tr><td>PubMed, GCN</td><td align="center">71.74</td><td align="center">71.21</td><td align="center">68.78</td><td align="center">70.45</td><td align="center"><b>75.92</b></td><td align="center">0.78×</td><td align="center">1.00×</td></tr>
    <tr><td>PubMed, GraphSAGE</td><td align="center">71.62</td><td align="center">67.90</td><td align="center">74.15</td><td align="center">69.06</td><td align="center"><b>75.80</b></td><td align="center">0.58×</td><td align="center">1.00×</td></tr>
    <tr><td colspan="8"><i>Tabular data</i></td></tr>
    <tr><td>Adult, MLP</td><td align="center">81.51</td><td align="center">81.28</td><td align="center">81.51</td><td align="center"><b>81.91</b></td><td align="center">81.84</td><td align="center">0.54×</td><td align="center">0.99×</td></tr>
    <tr><td>Wine (red), MLP</td><td align="center"><b>71.50</b></td><td align="center">69.70</td><td align="center">70.18</td><td align="center">71.49</td><td align="center">71.05</td><td align="center">0.47×</td><td align="center">1.02×</td></tr>
  </tbody>
</table>

</details>

## Getting Started

### Installation

STRATA requires Python 3.9 or later and PyTorch 2.1 or later. Install a PyTorch build for your CPU or CUDA version first, then run:

```bash
git clone https://github.com/Hik289/manifold-strata-optimization.git
cd manifold-strata-optimization
pip install -e .                    # the optimizer: torch, numpy, scipy
pip install -e ".[experiments]"     # optional: dependencies of the training scripts
```

Both checks below run on a CPU in a few seconds and need no data:

```bash
python examples/quickstart.py --steps 40    # trains a small regression model
python experiments/test_numerical.py        # 13 numerical checks in double precision
```

### Quick start

`STRATAAdamW` replaces `torch.optim.AdamW` in any training loop. The arguments below are the settings used in the paper.

```python
import torch
from strata_pkg import STRATAAdamW

model = torch.nn.Sequential(
    torch.nn.Linear(784, 512), torch.nn.ReLU(), torch.nn.Linear(512, 10)
)
optimizer = STRATAAdamW(
    model.parameters(),
    lr=1e-3,
    ranks=(16, 32, 64),        # nested subspaces r1 < r2 < r3 = R
    rhos=(0.999, 0.98, 0.9),   # covariance memories, longest first
    a_ks=(1.0, 0.7, 0.4),      # block weights
    a_perp=0.2,                # weight of the stateless residual step
    tau=50,                    # refresh period of the flag
    xi=1e-3,                   # flag step size
)

for inputs, targets in loader:
    optimizer.zero_grad(set_to_none=True)
    loss = torch.nn.functional.cross_entropy(model(inputs), targets)
    loss.backward()
    optimizer.step()
```

A weight matrix uses the nested state when its smaller side exceeds the largest rank $`R`$, and 4D convolution kernels are reshaped to matrices first. Vectors, biases, normalization parameters, and smaller matrices use AdamW. `state_dict()` and `load_state_dict()` work as for any PyTorch optimizer, and the baselines `SingleGrassmannAdamW`, `IndependentGrassmannAdamW`, and `GaLoreAdamW` share the same interface ([API reference](docs/API.md)).

### Hyperparameters

| Argument | Meaning | Setting in the paper |
| :-- | :-- | :-- |
| `ranks` | Cumulative ranks $`r_1\lt\cdots\lt r_K=R`$ of the nested subspaces | `(R/4, R/2, R)` |
| `rhos` | Covariance memories $`\rho_k`$, longest first | `(0.999, 0.98, 0.9)` |
| `a_ks` | Block weights $`a_k`$ | `(1, 0.7, 0.4)` |
| `a_perp` | Weight $`a_\perp`$ of the residual step | `0.2` |
| `omegas` | Energy weights $`\omega_k`$ | `(1, 1, 1)` |
| `beta1s`,&nbsp;`beta2s` | Adam decay rates of each block | `0.9` and `0.999` |
| `tau` | Refresh period $`\tau`$ of the flag | `50` |
| `xi` | Flag step size $`\xi`$ | `1e-3` |
| `p`,&nbsp;`gamma` | Sketch oversampling and Nyström regularizer | `8` and `1e-6` |
| `eps` | Floor $`\epsilon`$ of the adaptive denominator | `1e-6` |
| `weight_decay` | Decoupled weight decay $`\lambda`$ | `0` |

The largest rank is $`R=32`$ on the drifting tasks and $`R=64`$ elsewhere, and on the drifting tasks validation also selects `xi` from `1e-3`, `0.1`, and `10`. Pass these values explicitly, since some constructor defaults differ, for example `rhos=(0.999, 0.99, 0.9)`, `a_perp=1.0`, and `tau=25`. The [algorithm guide](docs/algorithm.md) gives the exact order of operations.

## Reproducing the Paper

Each experimental result above comes from one trainer in [`experiments/revision/`](experiments/revision), and the scripts in [`figures/`](figures) regenerate Figures 2–5 of the paper.

| Result in the paper | Script | Device |
| :-- | :-- | :-: |
| Tables 2–3, Figures 3–4: ETTh2, MovieLens-100K and -1M, gas-sensor drift | [`train_new_families.py`](experiments/revision/train_new_families.py) | CPU |
| Tables 2–3: Rotated MNIST with fine-tuning or replay | [`train_stream.py`](experiments/revision/train_stream.py) | CUDA |
| Table 4, Tables 10–15: ablations, flag-step and equal-state controls, citation graphs | [`train_graph_extra.py`](experiments/revision/train_graph_extra.py) | CUDA |
| Tables 14–15: Adult and red Wine Quality | [`train_tabular.py`](experiments/revision/train_tabular.py) | CUDA |
| Figures 2–5 | [`figures/`](figures) | CPU |

For example, the configurations that validation selects for STRATA on ETTh2 and on Rotated MNIST with replay, and one of the ten ablations:

```bash
cd experiments
python revision/prepare_new_families.py --data ../data
python revision/train_new_families.py --task ETTh2 --method strata \
    --lr 3e-4 --flag-xi 10 --rank 32 \
    --data ../data --out runs_revision/etth2_strata
python revision/train_stream.py --task rotated_mnist_cl --base replay \
    --method strata --lr 1e-3 --rank 64 \
    --data ../data --out runs_revision/rotated_replay_strata
python revision/train_graph_extra.py --dataset PubMed --model sage \
    --method strata --ablation no_transport --lr 1e-3 --rank 64 \
    --data ../data --out runs_revision/pubmed_sage_no_transport
```

The methods are `strata`, `single`, `independent`, `adamw`, and `galore`. The ablations are `same_rho`, `reverse_rho`, `equal_a`, `no_residual`, `random_flag`, `no_transport`, `frozen_after_warmup`, `heterogeneous_memory`, `periodic_svd`, and `least_squares_transport`. A comparison runs every candidate of every method and selects on validation only. [`configs/experiments.json`](configs/experiments.json) lists the candidates, and [`configs/README.md`](configs/README.md) shows how to run them as a queue. [`results/`](results) holds the validation and test metrics of the completed runs, the [experiment guide](docs/EXPERIMENTS.md) covers data preparation for every task, and the [reproducibility guide](docs/REPRODUCIBILITY.md) describes the selection protocol and the reference environment.

## Repository Structure

```text
manifold-strata-optimization/
├── experiments/
│   ├── strata_pkg/          STRATA-AdamW, flag geometry, and the low-rank baselines
│   ├── revision/            trainers, data preparation, and analysis for the paper
│   ├── test_numerical.py    numerical checks of the optimizer
│   └── train_*.py           earlier image, graph, and scientific-ML trainers
├── figures/                 scripts, shared style, and curve data for Figures 2–5
├── examples/quickstart.py   data-free example on CPU
├── configs/                 candidate settings of every comparison and the queue
├── results/                 metrics of the completed runs
├── docs/                    API, algorithm, experiment, and reproduction guides
├── analysis/                independent numerical checks of the theory
└── tools/                   release checks and queue setup
```

## Citation

If you find STRATA useful, please cite:

```bibtex
@software{strata2026,
  title  = {{STRATA}: Nested Multi-Timescale Subspaces for
            Memory-Efficient Adaptive Optimization},
  author = {{STRATA contributors}},
  year   = {2026},
  url    = {https://github.com/Hik289/manifold-strata-optimization}
}
```

## License

STRATA is released under the [MIT License](LICENSE). The Muon baseline in `experiments/revision/vendor/` is an unchanged copy of [KellerJordan/Muon](https://github.com/KellerJordan/Muon) under its own MIT license ([third-party notices](THIRD_PARTY_NOTICES.md)). Datasets are not included and remain subject to the terms of their providers.
