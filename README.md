<div align="center">

# STRATA

### Nested Multi-Timescale Subspaces for Memory-Efficient Adaptive Optimization

<p>
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2ea44f.svg"></a>
  <a href="pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-3776AB.svg?logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.1+" src="https://img.shields.io/badge/pytorch-2.1%2B-EE4C2C.svg?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/Hik289/manifold-strata-optimization/actions/workflows/tests.yml"><img alt="Numerical checks" src="https://github.com/Hik289/manifold-strata-optimization/actions/workflows/tests.yml/badge.svg"></a>
</p>

<p>
  <a href="#-overview"><b>Overview</b></a> &nbsp;·&nbsp;
  <a href="#-method"><b>Method</b></a> &nbsp;·&nbsp;
  <a href="#-theory-at-a-glance"><b>Theory</b></a> &nbsp;·&nbsp;
  <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#-getting-started"><b>Getting Started</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-the-paper"><b>Reproduction</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

<sub><b>English</b> · <a href="docs/README.zh-CN.md">简体中文</a></sub>

</div>

<br>

<p align="center">
  <a href="docs/assets/strata_overview.png">
    <img src="docs/assets/strata_overview.png" width="100%" alt="One STRATA iteration. Top row: the gradient is split by a nested flag into three blocks and a residual; each block runs Adam on its projection, the lifted blocks and the normalized residual form the update, and the weights take one step. Bottom row: multi-timescale covariance sketches, a Riemannian ascent step on the flag energy with QR retraction every tau steps, and Procrustes alignment that rotates the first moments and resets the second moments.">
  </a>
</p>
<p align="center"><sub><b>Figure 1.</b> One STRATA iteration for a weight matrix with K = 3 nested blocks. <i>Top:</i> at every step, each block runs Adam on its projection of the gradient and the residual takes a normalized step. <i>Bottom:</i> the sketches are updated at every step; every τ steps the flag takes one Riemannian ascent step and the first moments rotate with it.</sub></p>

## 📖 Overview

Adaptive optimizers such as AdamW store two moments for every parameter, so their state alone is twice the size of the model. Low-rank methods compress this state into **one** gradient subspace estimated at **one** timescale. When the gradient geometry drifts, this forces a compromise: a long memory suppresses noise but lags behind the drift, whereas a short memory follows the drift but amplifies noise. No single memory can serve directions that drift at different rates.

**STRATA** stores the optimizer state on a *flag*, a chain of nested subspaces $`\mathcal U_1\subset\mathcal U_2\subset\cdots\subset\mathcal U_K`$ whose inner core follows the longest gradient memory and whose outer layers follow progressively shorter ones. One rank budget thus holds a stable core and responsive outer layers. STRATA refreshes the flag by Riemannian ascent on a multi-timescale energy and carries the Adam moments across refreshes by Procrustes transport; the weights stay full-rank and unconstrained.

- **Drop-in optimizer.** `STRATAAdamW` follows the `torch.optim` interface. Weight matrices and convolution kernels keep a nested low-rank state, and all other tensors use AdamW.
- **Theory for every stage of STRATA.** Optimal flags assign directions to timescales, flag tracking has sharp noise and drift gains, and convergence, stability, and PAC-Bayes guarantees hold for the full, evolving optimizer state.
- **Gains under drift.** With equal search budgets, STRATA beats a same-rank single subspace and a non-nested multi-timescale variant on all seven drifting and continual tasks, and attains the lowest ETTh2 error of all five optimizers with 37% of AdamW's optimizer state.
- **Tested implementation.** Thirteen numerical checks, from orthonormality and nesting to gauge invariance and the reduction to a single subspace, run on every push.

## 🔥 News

- **[2026-12-06]** README wording updated to the latest revision of the paper.
- **[2026-12-05]** README, figures, and tables updated to the current version of the paper, *STRATA: Nested Multi-Timescale Subspaces for Memory-Efficient Adaptive Optimization*.
- **[2026-11-05]** First release of the optimizer, the baselines, the training scripts, and the numerical checks.

## 💡 Why Multiple Timescales?

Projection methods estimate the gradient covariance with an exponential moving average of memory $`\rho=1-h`$, which averages about $`1/h`$ recent gradients. Its error is dominated by a noise term that grows with $`h`$ and a drift term that shrinks with it:

```math
f_\nu(h)=\underbrace{\sqrt{v\iota\,h}}_{\text{noise}}+\underbrace{\frac{\nu}{h}}_{\text{drift}},
\qquad
h_\nu=\operatorname*{arg\,min}_{h\gt 0}f_\nu(h)=\Big(\frac{4\nu^{2}}{v\iota}\Big)^{1/3},
```

where $`v\iota`$ measures the gradient noise and $`\nu`$ is the drift of the covariance per step. The optimal rate grows with the drift, so each drift rate calls for its own memory, and a memory tuned to one rate is several times worse than optimal for another (Figure 2). For drift rates $`10^3`$ apart, every single memory is at least $`2.5\times`$ worse than optimal for one of them. STRATA therefore gives each timescale its own memory and nests the resulting subspaces.

<p align="center">
  <img src="docs/assets/memory_drift.png" width="62%" alt="Covariance error relative to its minimum versus the averaging rate h on a log scale, for slow, medium, and fast drift; the three curves have their minima at rho = 0.999, 0.98, and 0.9.">
</p>
<p align="center"><sub><b>Figure 2.</b> Leading covariance error √(vιh) + ν/h versus the averaging rate h = 1 − ρ, relative to its minimum, for slow, medium, and fast drift. The three optima are the memories ρ = 0.999, 0.98, and 0.9 that STRATA uses.</sub></p>

## 🧩 Method

For a weight matrix whose gradient is $`G_t\in\mathbb R^{m\times d}`$ with $`d\le m`$, STRATA fixes ranks $`r_1\lt\cdots\lt r_K=R`$ and memories $`\rho_1\gt\cdots\gt\rho_K`$, and splits an orthonormal basis $`U=[U^{[1]},\dots,U^{[K]}]\in\mathbb R^{d\times R}`$ into blocks. The prefix projectors $`P_k=\sum_{j\le k}U^{[j]}U^{[j]\top}`$ span the nested subspaces $`\operatorname{range}P_1\subset\cdots\subset\operatorname{range}P_K`$. This chain does not change under rotations within a block, so the state lives on a flag manifold; $`K=1`$ recovers the Grassmannian of single-subspace methods.

**Multi-timescale flag energy.** With covariance estimates $`C_k`$ at memories $`\rho_k`$, a direction placed in block $`j`$ is rewarded by every memory no longer than $`\rho_j`$:

```math
\Phi(U;C)=\sum_{k=1}^{K}\omega_k\operatorname{tr}\big(P_kC_k\big)
=\sum_{j=1}^{K}\operatorname{tr}\big(U^{[j]\top}A_jU^{[j]}\big),
\qquad
A_j=\sum_{k=j}^{K}\omega_kC_k .
```

Persistent directions therefore settle in the core, while transient ones occupy the outer blocks for as long as they carry energy.

**One iteration.** STRATA interleaves four operations (Figure 1):

| Operation | What STRATA does | When |
| :-- | :-- | :-: |
| **Sketch** | Updates one Nyström sketch per memory, $`Y_k\leftarrow\rho_kY_k+(1-\rho_k)\,G_t^\top G_t\Omega_k`$, so no $`d\times d`$ covariance is ever stored. | every step |
| **Update** | Runs Adam on each block projection $`Z_k=G_tU^{[k]}`$ and takes a stateless, normalized step on the residual $`G_\perp=G_t(I-UU^\top)`$. | every step |
| **Refresh** | Takes one Riemannian ascent step on $`\Phi`$ with the sketched covariances and retracts by QR. | every $`\tau`$ steps |
| **Transport** | Aligns each new block with the old one by orthogonal Procrustes, rotates its first moment with it, and restarts its second moment with a separate bias-correction counter. | every $`\tau`$ steps |

The weight update combines the lifted blocks with the residual step and decoupled weight decay:

```math
D_t=\sum_{k=1}^{K}a_k\,\frac{\widehat M_k}{\sqrt{\widehat V_k}+\epsilon}\,U^{[k]\top}
+a_\perp\,\frac{G_\perp}{\lVert G_\perp\rVert_F/\sqrt{md}+\epsilon},
\qquad
W_{t+1}=(1-\eta_t\lambda)\,W_t-\eta_t D_t .
```

**Memory.** For a $`d\times m`$ matrix with $`d\le m`$, STRATA stores $`2mR+dR+2d\sum_k s_k`$ numbers for the moments, the flag, and the sketches with their probes, where $`s_k=\min(d,r_k+p)`$, compared with $`2md`$ for AdamW. With ranks $`(16,32,64)`$ and $`p=8`$, the ratio is $`0.10`$ for a $`4096\times1024`$ matrix but $`1.81`$ for a $`128\times128`$ matrix, so all results report the state measured from checkpoints.

## 📐 Theory at a Glance

The analysis goes from gradient covariances to the flag, from the flag to the adaptive state, and from the state to optimization and generalization. Numbers refer to the paper, whose Appendix B contains every statement and proof.

| Result | What it says | Paper |
| :-- | :-- | :-: |
| **Integral assignment** | For commuting covariances, optimal flags are exact assignments of eigendirections to timescales; under a common eigenvalue order, nesting loses nothing. | Thm 4.2 |
| **Covariance error** | The error of every memory splits into a martingale fluctuation that shrinks with the memory and a lag that grows with it. | Thm 4.6 |
| **Memory–drift tradeoff** | The leading error $`\sqrt{v\iota h}+\nu/h`$ is minimized at $`h_\nu=(4\nu^2/v\iota)^{1/3}`$, which grows with the drift. | Cor 4.7 |
| **One memory is not enough** | For drift rates a factor $`r`$ apart, the best single memory is $`\mathsf m(r)`$ times worse than optimal for one of them, where $`\mathsf m`$ grows like $`r^{2/9}`$ and $`\mathsf m(10^3)\gt 2.5`$. | Prop 4.8 |
| **Flag tracking** | Each refresh contracts the tracking error by $`q\lt 1`$, and drift and noise enter with the sharp gains $`1/(1-q)`$ and $`\xi^2/(1-q^2)`$. | Thm 4.11 |
| **Convergence** | Nonconvex stationarity and PL rates hold for the evolving adaptive state, including the current-gradient normalizer that STRATA implements. | Thms 4.15, 4.17 |
| **Full-state stability** | Replace-one stability couples the parameters, the flag, the sketches, and both moments, and the generalization gap is $`O(1/n)`$ whenever the coupled recursion contracts. | Thm 4.18 |
| **Flag-aligned PAC-Bayes** | Each block contributes the logarithm of its own average curvature to the complexity, so splitting a block with unequal curvatures strictly lowers it. | Thm 4.21 |

## 📊 Results

We compare STRATA with AdamW, GaLore, **Single-Grassmann** (STRATA with $`K=1`$ at the same maximum rank, which isolates the nested multi-timescale state), and **Independent-Grassmann** (the same three memories without nesting at the same total rank, which isolates nesting). Every run trains for 1000 epochs, and all methods get the same number of candidate settings. We select the configuration by its validation metric averaged over the last 100 epochs and report its test metric over the same window. STRATA uses ranks $`(R/4,R/2,R)`$ with $`R=32`$ on the drifting tasks and $`R=64`$ elsewhere, and memories $`\rho=(0.999,0.98,0.9)`$ on every task.

### Nesting under drift

<p align="center"><sub><b>Table 1.</b> Test metric averaged over the last 100 epochs (Acc: accuracy in %; ↓/↑: lower/higher is better); best per row in <b>bold</b>, second best <ins>underlined</ins>. Single-G and Indep.: the Single-Grassmann and Independent baselines. State: optimizer state of STRATA relative to AdamW.</sub></p>

<table align="center">
  <thead>
    <tr>
      <th align="left">Task</th>
      <th align="center">STRATA</th>
      <th align="center">Single&#8209;G</th>
      <th align="center">Indep.</th>
      <th align="center">AdamW</th>
      <th align="center">GaLore</th>
      <th align="center">State</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="7"><i>Drifting real data</i></td></tr>
    <tr><td>ETTh2<br><sub>MSE ↓</sub></td><td align="center"><b>1.744</b></td><td align="center">2.380</td><td align="center">2.189</td><td align="center">2.169</td><td align="center"><ins>1.792</ins></td><td align="center">0.37×</td></tr>
    <tr><td>MovieLens-100K<br><sub>RMSE ↓</sub></td><td align="center">0.969</td><td align="center">1.005</td><td align="center">1.018</td><td align="center"><b>0.933</b></td><td align="center"><ins>0.958</ins></td><td align="center">0.33×</td></tr>
    <tr><td>MovieLens-1M<br><sub>RMSE ↓</sub></td><td align="center">1.051</td><td align="center">1.094</td><td align="center">1.081</td><td align="center"><ins>0.981</ins></td><td align="center"><b>0.917</b></td><td align="center">0.27×</td></tr>
    <tr><td>Gas drift<br><sub>fine-tuning · Acc ↑</sub></td><td align="center"><ins>85.45</ins></td><td align="center">85.38</td><td align="center">80.66</td><td align="center">82.34</td><td align="center"><b>90.66</b></td><td align="center">0.55×</td></tr>
    <tr><td>Gas drift<br><sub>replay · Acc ↑</sub></td><td align="center"><ins>96.51</ins></td><td align="center">96.41</td><td align="center">96.34</td><td align="center"><b>96.54</b></td><td align="center">96.23</td><td align="center">0.55×</td></tr>
    <tr><td colspan="7"><i>Continual learning</i></td></tr>
    <tr><td>Rotated MNIST<br><sub>fine-tuning · Acc ↑</sub></td><td align="center">57.66</td><td align="center">57.11</td><td align="center">57.28</td><td align="center"><b>62.19</b></td><td align="center"><ins>59.69</ins></td><td align="center">0.58×</td></tr>
    <tr><td>Rotated MNIST<br><sub>replay · Acc ↑</sub></td><td align="center">88.58</td><td align="center">87.17</td><td align="center">87.14</td><td align="center"><b>90.72</b></td><td align="center"><ins>88.88</ins></td><td align="center">0.58×</td></tr>
  </tbody>
</table>

On every drifting and continual task, STRATA reaches a lower test error than both the same-rank single subspace and the non-nested Independent variant (Table 1, Figure 3). A single subspace serves every direction with one memory, which either lags behind fast directions or is noisy on slow ones. Independent has all three memories but improves on the single subspace on only three of the seven tasks. Each of its subspaces re-estimates the leading directions, so the short-memory subspaces repeat the core with more noise, whereas the outer blocks of a flag are orthogonal to the core and add new directions. The gain therefore comes from nesting rather than from the extra memories.

<p align="center">
  <img src="docs/assets/nesting.png" width="62%" alt="Dot plot of the test error of STRATA and Independent divided by that of Single-Grassmann on seven tasks; STRATA lies below one on all seven, Independent on three.">
</p>
<p align="center"><sub><b>Figure 3.</b> Test error of STRATA and Independent divided by that of the same-rank Single-Grassmann (error rate for classification); values below one favor the method.</sub></p>

On ETTh2, STRATA attains the lowest test error of all five optimizers, 20% below full-state AdamW and also below GaLore, while storing 37% of AdamW's optimizer state (Figure 4c). AdamW fits the training period best, but every test error rises after an early minimum, and STRATA's rises least (Figure 4a, b). This is consistent with a core that averages the gradient geometry over about a thousand steps. On both MovieLens data sets, nesting lowers the error of the single subspace by about 4% with at most a third of AdamW's state. On gas-sensor drift, STRATA is second only to GaLore under fine-tuning and matches AdamW under replay with about half of its state. On Rotated MNIST, replay raises STRATA's gain over the single subspace from 0.55 to 1.41 points. Mixing old and new rotations in every minibatch makes their directions drift at different rates, and one memory cannot serve both.

<p align="center">
  <img src="docs/assets/etth2_curves.png" width="100%" alt="Three panels on ETTh2: training MSE and test MSE over 1000 epochs for STRATA, Single-Grassmann, Independent, GaLore, and AdamW, and the reported test MSE against optimizer state relative to AdamW, where STRATA has the lowest error at 0.37 of AdamW's state.">
</p>
<p align="center"><sub><b>Figure 4.</b> ETTh2 forecasting. (a) Training and (b) test MSE of the configuration selected by each method (thick lines: 25-epoch moving average; shaded: reported window), and (c) reported test MSE versus optimizer state relative to AdamW.</sub></p>

### Beyond drift

Nesting also helps on static benchmarks. STRATA improves on the same-rank single subspace in all five settings, by up to 3.7 points on PubMed with GraphSAGE, and on full-state AdamW for the three citation-graph settings, while storing 38–78% of AdamW's optimizer state. On the red Wine Quality MLP, it is the most accurate of all five methods. Even without data drift, the gradient covariance moves with the parameters, so directions settle at different times, and the flag keeps the settled ones in its long-memory core.

<p align="center"><sub><b>Table 2.</b> Test accuracy (%) on static benchmarks at rank 64. State: optimizer state of STRATA relative to AdamW. The paper lists all five methods.</sub></p>

<div align="center">

| Setting | STRATA | Single-G | AdamW | State |
| :-- | :-: | :-: | :-: | :-: |
| CiteSeer, GraphSAGE | 55.75 | 53.98 | 55.30 | 0.38× |
| PubMed, GCN | 71.74 | 71.21 | 70.45 | 0.78× |
| PubMed, GraphSAGE | 71.62 | 67.90 | 69.06 | 0.58× |
| Adult, MLP | 81.51 | 81.28 | 81.91 | 0.54× |
| Wine (red), MLP | 71.50 | 69.70 | 71.49 | 0.47× |

</div>

### What makes nesting work

Figure 5 removes or alters one component of STRATA at a time on PubMed with GraphSAGE, where STRATA improves on both the single subspace and AdamW. Each of the ten interventions lowers test accuracy. The three most harmful ones touch three different components: freezing the flag, dropping moment transport, and reversing the memories each cost 3.7–4.0 points. Hence the flag must move, the moments must follow it, and the core must keep the longest memory, as the analysis predicts.

<p align="center">
  <img src="docs/assets/ablation.png" width="62%" alt="Horizontal bar chart of the change in test accuracy for ten ablations of STRATA on PubMed with GraphSAGE, colored by the component they change (flag refresh, moment transport, memories, update weights); all changes are negative, from -0.44 points for equal block weights to -3.98 points for a flag frozen after warm-up.">
</p>
<p align="center"><sub><b>Figure 5.</b> Change in test accuracy on PubMed with GraphSAGE when one component of STRATA is removed or altered; colors mark the component.</sub></p>

STRATA stores three sketches and thus more state than the same-rank single subspace. Raising the single-subspace rank from 64 to 82 to match the stored state does not close the gap: with the same search over learning rate and flag step, STRATA remains more accurate, so its advantage is not an artifact of extra memory.

## 🚀 Getting Started

### Installation

STRATA requires Python ≥ 3.9 and PyTorch ≥ 2.1. Install a PyTorch build for your CPU or CUDA version first, then run:

```bash
git clone https://github.com/Hik289/manifold-strata-optimization.git
cd manifold-strata-optimization
pip install -e .                    # the optimizer: torch, numpy, scipy
pip install -e ".[experiments]"     # optional: dependencies of the training scripts
```

Both checks below run on a CPU in seconds and need no data:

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

A weight matrix uses the nested state when its smaller side exceeds the largest rank $`R`$; 4D convolution kernels are reshaped to matrices first. Vectors, biases, normalization parameters, and smaller matrices use AdamW. `state_dict()` and `load_state_dict()` work as for any PyTorch optimizer. The baselines `SingleGrassmannAdamW`, `IndependentGrassmannAdamW`, and `GaLoreAdamW` share the same interface ([API reference](docs/API.md)).

### Hyperparameters

| Argument | Meaning | Setting in the paper |
| :-- | :-- | :-- |
| `ranks` | Cumulative ranks $`r_1\lt\cdots\lt r_K=R`$ of the nested subspaces | `(R/4, R/2, R)`; `R = 32` under drift, else `64` |
| `rhos` | Covariance memories $`\rho_k`$, longest first | `(0.999, 0.98, 0.9)` |
| `a_ks`, `a_perp` | Block weights $`a_k`$ and residual weight $`a_\perp`$ | `(1, 0.7, 0.4)` and `0.2` |
| `omegas` | Energy weights $`\omega_k`$ | `(1, 1, 1)` |
| `beta1s`, `beta2s` | Adam decay rates of each block | `0.9` and `0.999` |
| `tau` | Refresh period $`\tau`$ of the flag | `50` |
| `xi` | Flag step size $`\xi`$ | `1e-3`; searched over `{1e-3, 0.1, 10}` under drift |
| `p`, `gamma` | Sketch oversampling and Nyström regularizer | `8` and `1e-6` |
| `eps` | Floor $`\epsilon`$ of the adaptive denominator | `1e-6` |
| `weight_decay` | Decoupled weight decay $`\lambda`$ | `0` |

Pass these values explicitly, since some constructor defaults differ, for example `rhos=(0.999, 0.99, 0.9)` and `tau=25`. The [algorithm guide](docs/algorithm.md) gives the exact order of operations.

## 🧪 Reproducing the Paper

Every table and figure above comes from one trainer in [`experiments/revision/`](experiments/revision), except Figure 2, which plots the analytic bound:

| Result | Trainer | Device |
| :-- | :-- | :-: |
| Table 1, Figures 3–4: ETTh2, MovieLens-100K and -1M, gas-sensor drift | [`train_new_families.py`](experiments/revision/train_new_families.py) | CPU |
| Table 1, Figure 3: Rotated MNIST with fine-tuning or replay | [`train_stream.py`](experiments/revision/train_stream.py) | CUDA |
| Table 2, Figure 5: CiteSeer and PubMed with GCN or GraphSAGE, ablations | [`train_graph_extra.py`](experiments/revision/train_graph_extra.py) | CUDA |
| Table 2: Adult and red Wine Quality | [`train_tabular.py`](experiments/revision/train_tabular.py) | CUDA |

For example, the ETTh2 run with the configuration that validation selects for STRATA, and one of the ten ablations:

```bash
cd experiments
python revision/prepare_new_families.py --data ../data
python revision/train_new_families.py --task ETTh2 --method strata \
    --lr 3e-4 --flag-xi 10 --rank 32 \
    --data ../data --out runs_revision/etth2_strata
python revision/train_graph_extra.py --dataset PubMed --model sage \
    --method strata --ablation no_transport --lr 1e-3 --rank 64 \
    --data ../data --out runs_revision/pubmed_sage_no_transport
```

The methods are `strata`, `single`, `independent`, `adamw`, and `galore`. The ablations are `same_rho`, `reverse_rho`, `equal_a`, `no_residual`, `random_flag`, `no_transport`, `frozen_after_warmup`, `heterogeneous_memory`, `periodic_svd`, and `least_squares_transport`. A comparison runs every candidate setting of every method and selects on validation only; [`configs/experiments.json`](configs/experiments.json) lists the candidates, and [`configs/README.md`](configs/README.md) runs them as a queue. The [experiment guide](docs/EXPERIMENTS.md) covers data preparation for every task, and the [reproducibility guide](docs/REPRODUCIBILITY.md) describes the selection protocol and the reference environment.

## 📁 Repository Structure

```text
manifold-strata-optimization/
├── experiments/
│   ├── strata_pkg/          STRATA-AdamW, flag geometry, and the low-rank baselines
│   ├── revision/            trainers, data preparation, and analysis for the paper
│   ├── test_numerical.py    numerical checks of the optimizer
│   └── train_*.py           earlier image, graph, and scientific-ML trainers
├── examples/quickstart.py   data-free example on CPU
├── configs/                 candidate settings of every comparison and the queue
├── docs/                    API, algorithm, experiment, and reproduction guides
├── analysis/                independent checks of results and theory
├── data/scripts/            data checks and gradient measurements
├── figures/                 figure-generation scripts
├── results/                 saved results of completed runs
└── tools/                   release checks and queue setup
```

## 📝 Citation

If you find STRATA useful, please cite:

```bibtex
@software{strata2026,
  title  = {{STRATA}: Nested Multi-Timescale Subspaces for Memory-Efficient Adaptive Optimization},
  author = {{STRATA Contributors}},
  year   = {2026},
  url    = {https://github.com/Hik289/manifold-strata-optimization}
}
```

## 📜 License

STRATA is released under the [MIT License](LICENSE). The Muon baseline in `experiments/revision/vendor/` is an unchanged copy of [KellerJordan/Muon](https://github.com/KellerJordan/Muon) under its own MIT license ([third-party notices](THIRD_PARTY_NOTICES.md)). Datasets are not included and remain subject to their providers' terms.
