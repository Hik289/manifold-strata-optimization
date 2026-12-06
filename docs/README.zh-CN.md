<div align="center">

# STRATA

### Nested Multi-Timescale Subspaces for Memory-Efficient Adaptive Optimization

<p>
  <a href="../LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-2ea44f.svg"></a>
  <a href="../pyproject.toml"><img alt="Python 3.9+" src="https://img.shields.io/badge/python-3.9%2B-3776AB.svg?logo=python&logoColor=white"></a>
  <a href="https://pytorch.org/"><img alt="PyTorch 2.1+" src="https://img.shields.io/badge/pytorch-2.1%2B-EE4C2C.svg?logo=pytorch&logoColor=white"></a>
  <a href="https://github.com/Hik289/manifold-strata-optimization/actions/workflows/tests.yml"><img alt="Numerical checks" src="https://github.com/Hik289/manifold-strata-optimization/actions/workflows/tests.yml/badge.svg"></a>
</p>

<p>
  <a href="#概览"><b>概览</b></a> ·
  <a href="#方法"><b>方法</b></a> ·
  <a href="#理论要点"><b>理论</b></a> ·
  <a href="#实验结果"><b>实验结果</b></a> ·
  <a href="#快速开始"><b>快速开始</b></a> ·
  <a href="#复现论文结果"><b>复现</b></a> ·
  <a href="#引用"><b>引用</b></a>
</p>

<sub><a href="../README.md">English</a> · <b>简体中文</b></sub>

</div>

<br>

<p align="center">
  <a href="assets/strata_overview.png">
    <img src="assets/strata_overview.png" width="100%" alt="STRATA 的一次迭代：上排是每一步的更新，嵌套的旗把梯度分成三个块和一个残差，每块对自己的投影运行 Adam，各块与归一化的残差合成更新方向；下排是多时间尺度协方差 sketch、每 tau 步一次的黎曼上升与 QR 收回，以及旋转一阶矩、重置二阶矩的 Procrustes 对齐。">
  </a>
</p>
<p align="center"><sub><b>图 1.</b> 含 K = 3 个嵌套块时，STRATA 对一个权重矩阵的一次迭代。<i>上：</i>每一步中，各块对梯度在本块上的投影运行 Adam，残差做一步归一化更新。<i>下：</i>sketch 每步更新；每隔 τ 步，旗做一步黎曼上升，一阶矩随之旋转。</sub></p>

## 概览

AdamW 等自适应优化器为每个参数保存两个动量，仅优化器状态就是模型大小的两倍。低秩方法把这部分状态压缩进**一个**梯度子空间，而这个子空间只在**一个**时间尺度上估计。梯度几何发生漂移时，这就带来两难：记忆长，噪声被压住，却跟不上漂移；记忆短，能跟上漂移，却会放大噪声。没有哪一个记忆长度能同时照顾以不同速度漂移的方向。

**STRATA** 把优化器状态放在一个**旗**（flag）上，即一串嵌套的子空间 $`\mathcal U_1\subset\mathcal U_2\subset\cdots\subset\mathcal U_K`$：最内层的核心跟随最长的梯度记忆，越往外的层跟随越短的记忆。同一份秩预算里因此既有稳定的核心，也有灵敏的外围。STRATA 在多时间尺度能量上做黎曼上升来刷新旗，并用 Procrustes 对齐把 Adam 动量带过每次刷新；模型权重本身保持满秩、不受约束。

- **即插即用。** `STRATAAdamW` 沿用 `torch.optim` 的接口。权重矩阵和卷积核使用嵌套的低秩状态，其余张量使用 AdamW。
- **覆盖完整流程的理论。** 最优旗把方向精确分配到各个时间尺度，旗跟踪的噪声增益和漂移增益是紧的，收敛、稳定性和 PAC-Bayes 保证都针对完整且不断演化的优化器状态成立。
- **漂移下的提升。** 在相同的搜索预算下，STRATA 在全部七个漂移与持续学习任务上都优于同秩的单子空间和不嵌套的多时间尺度变体；在 ETTh2 上，它只用 AdamW 37% 的优化器状态，就取得五个优化器中最低的误差。
- **经过测试的实现。** 13 项数值检查在每次推送时自动运行，覆盖正交性、嵌套性、规范不变性以及退化为单子空间的情形。

## 🔥 动态

- **[2026-12-05]** README 和插图更新为论文当前版本 *STRATA: Nested Multi-Timescale Subspaces for Memory-Efficient Adaptive Optimization*。
- **[2026-11-05]** 首次发布优化器、对比方法、训练脚本和数值检查。

## 为什么需要多个时间尺度

投影类方法用记忆为 $`\rho=1-h`$ 的指数滑动平均估计梯度协方差，相当于平均最近约 $`1/h`$ 个梯度。它的误差主要来自两项：噪声项随 $`h`$ 增大，漂移项随 $`h`$ 减小：

```math
f_\nu(h)=\underbrace{\sqrt{v\iota\,h}}_{\text{noise}}+\underbrace{\frac{\nu}{h}}_{\text{drift}},
\qquad
h_\nu=\operatorname*{arg\,min}_{h\gt 0}f_\nu(h)=\Big(\frac{4\nu^{2}}{v\iota}\Big)^{1/3},
```

其中 $`v\iota`$ 衡量梯度噪声，$`\nu`$ 是协方差每一步的漂移量。最优速率随漂移增大，所以每种漂移速率都需要各自的记忆长度；为一种速率调好的记忆，换到另一种速率上会比最优差好几倍（图 2）。两种漂移速率相差 $`10^3`$ 倍时，任何单一记忆都至少在其中一种速率上比最优差 $`2.5`$ 倍以上。因此 STRATA 为每个时间尺度各设一个记忆，再把得到的子空间嵌套起来。

<p align="center">
  <img src="assets/memory_drift.png" width="62%" alt="慢、中、快三种漂移下，协方差误差与其最小值之比随平均速率 h 的变化（对数坐标），三条曲线的最小值分别位于 rho = 0.999、0.98 和 0.9。">
</p>
<p align="center"><sub><b>图 2.</b> 协方差主误差 √(vιh) + ν/h 与其最小值之比随平均速率 h = 1 − ρ 的变化，分别对应慢、中、快三种漂移。三个最优点正是 STRATA 使用的记忆 ρ = 0.999、0.98 和 0.9。</sub></p>

## 方法

设权重矩阵的梯度为 $`G_t\in\mathbb R^{m\times d}`$（$`d\le m`$）。STRATA 取秩 $`r_1\lt\cdots\lt r_K=R`$ 和记忆 $`\rho_1\gt\cdots\gt\rho_K`$，并把正交基 $`U=[U^{[1]},\dots,U^{[K]}]\in\mathbb R^{d\times R}`$ 分成若干块。前缀投影 $`P_k=\sum_{j\le k}U^{[j]}U^{[j]\top}`$ 张成嵌套子空间 $`\operatorname{range}P_1\subset\cdots\subset\operatorname{range}P_K`$。这条子空间链在块内旋转下保持不变，所以状态位于旗流形上；$`K=1`$ 时退化为单子空间方法所用的 Grassmann 流形。

**多时间尺度旗能量。** 设 $`C_k`$ 是记忆 $`\rho_k`$ 下的协方差估计。放在第 $`j`$ 块的方向，会得到所有不长于 $`\rho_j`$ 的记忆给出的奖励：

```math
\Phi(U;C)=\sum_{k=1}^{K}\omega_k\operatorname{tr}\big(P_kC_k\big)
=\sum_{j=1}^{K}\operatorname{tr}\big(U^{[j]\top}A_jU^{[j]}\big),
\qquad
A_j=\sum_{k=j}^{K}\omega_kC_k .
```

于是持续存在的方向沉入核心，短暂出现的方向只在仍有能量时占据外层。

**一次迭代。** STRATA 交替执行四种操作（图 1）：

| 操作 | 内容 | 频率 |
| :-- | :-- | :-: |
| **协方差草图** | 每个记忆维护一个 Nyström sketch，$`Y_k\leftarrow\rho_kY_k+(1-\rho_k)\,G_t^\top G_t\Omega_k`$，因此从不存储 $`d\times d`$ 的协方差。 | 每步 |
| **块更新** | 对每块的投影 $`Z_k=G_tU^{[k]}`$ 运行 Adam，并对残差 $`G_\perp=G_t(I-UU^\top)`$ 做一步不存状态的归一化更新。 | 每步 |
| **旗刷新** | 用 sketch 重建的协方差在 $`\Phi`$ 上做一步黎曼上升，再用 QR 收回流形。 | 每 $`\tau`$ 步 |
| **动量搬运** | 用正交 Procrustes 把新块与旧块对齐，一阶矩随块旋转，二阶矩重新开始，并使用单独的偏差修正计数器。 | 每 $`\tau`$ 步 |

权重更新把各块提升回原空间的方向、残差步和解耦的权重衰减合在一起：

```math
D_t=\sum_{k=1}^{K}a_k\,\frac{\widehat M_k}{\sqrt{\widehat V_k}+\epsilon}\,U^{[k]\top}
+a_\perp\,\frac{G_\perp}{\lVert G_\perp\rVert_F/\sqrt{md}+\epsilon},
\qquad
W_{t+1}=(1-\eta_t\lambda)\,W_t-\eta_t D_t .
```

**内存。** 对 $`d\times m`$ 矩阵（$`d\le m`$），STRATA 为动量、旗以及 sketch 和探针共存储 $`2mR+dR+2d\sum_k s_k`$ 个数，其中 $`s_k=\min(d,r_k+p)`$；AdamW 存储 $`2md`$ 个。秩取 $`(16,32,64)`$、$`p=8`$ 时，$`4096\times1024`$ 矩阵上的比值是 $`0.10`$，$`128\times128`$ 矩阵上却是 $`1.81`$，所以所有结果都报告从检查点实测的状态大小。

## 理论要点

分析沿着“梯度协方差 → 旗 → 自适应状态 → 优化与泛化”这条链展开。编号对应论文，完整的陈述和证明见论文附录 B。

| 结果 | 内容 | 论文 |
| :-- | :-- | :-: |
| **整数分配** | 协方差可交换时，最优旗恰好把特征方向分配到各个时间尺度；特征值顺序一致时，嵌套不带来任何损失。 | 定理 4.1 |
| **协方差误差** | 每个记忆的误差分为两部分：随记忆变长而减小的鞅波动，以及随记忆变长而增大的滞后。 | 定理 4.4 |
| **记忆–漂移权衡** | 主误差 $`\sqrt{v\iota h}+\nu/h`$ 在 $`h_\nu=(4\nu^2/v\iota)^{1/3}`$ 处取到最小，最优速率随漂移增大。 | 推论 4.5 |
| **单一记忆不够** | 两种漂移速率相差 $`r`$ 倍时，最好的单一记忆至少在其中一种速率上比最优差 $`\mathsf m(r)`$ 倍；$`\mathsf m`$ 按 $`r^{2/9}`$ 增长，且 $`\mathsf m(10^3)\gt 2.5`$。 | 命题 4.6 |
| **旗跟踪** | 每次刷新把跟踪误差压缩到原来的 $`q\lt 1`$ 倍，漂移和噪声分别以紧的增益 $`1/(1-q)`$ 和 $`\xi^2/(1-q^2)`$ 进入。 | 定理 4.9 |
| **收敛性** | 对不断演化的自适应状态，非凸驻点收敛率和 PL 收敛率都成立，也包括 STRATA 实际使用的、依赖当前梯度的归一化。 | 定理 4.13–4.14 |
| **全状态稳定性** | 替换单个样本的稳定性分析同时追踪参数、旗、sketch 和两个动量；只要耦合递推是压缩的，泛化差距就是 $`O(1/n)`$。 | 定理 4.15 |
| **旗对齐的 PAC-Bayes** | 复杂度按每块自身平均曲率的对数计入，因此把曲率不同的块拆开会严格降低复杂度。 | 定理 4.17 |

## 实验结果

我们把 STRATA 与 AdamW、GaLore、**Single-Grassmann**（即 $`K=1`$、最大秩相同的 STRATA，用于单独考察嵌套的多时间尺度状态）和 **Independent-Grassmann**（三个记忆相同但不嵌套、总秩相同，用于单独考察嵌套）进行比较。每次训练 1000 个 epoch，各方法的候选设置数相同；按最后 100 个 epoch 的验证指标均值选出配置，并报告该配置在同一窗口内的测试指标。STRATA 的秩取 $`(R/4,R/2,R)`$，漂移任务上 $`R=32`$，其余任务上 $`R=64`$；所有任务的记忆都是 $`\rho=(0.999,0.98,0.9)`$。

### 漂移下的嵌套

<p align="center"><sub><b>表 1.</b> 最后 100 个 epoch 的测试指标均值（Acc 为准确率，单位 %）；每行最好的结果<b>加粗</b>，第二好的<ins>加下划线</ins>。Δ 列是 STRATA 相对 Single-Grassmann（SG）和 Independent（Ind）的提升，误差按相对比例计，准确率按百分点计。State 为 STRATA 的优化器状态与 AdamW 之比。</sub></p>

<table align="center">
  <thead>
    <tr>
      <th align="left">任务</th>
      <th align="center">STRATA</th>
      <th align="center">Single&#8209;G</th>
      <th align="center">Indep.</th>
      <th align="center">AdamW</th>
      <th align="center">GaLore</th>
      <th align="center">Δ<sub>SG</sub></th>
      <th align="center">Δ<sub>Ind</sub></th>
      <th align="center">State</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="9"><i>漂移的真实数据</i></td></tr>
    <tr><td>ETTh2<br><sub>MSE ↓</sub></td><td align="center"><b>1.744</b></td><td align="center">2.380</td><td align="center">2.189</td><td align="center">2.169</td><td align="center"><ins>1.792</ins></td><td align="center">+26.7%</td><td align="center">+20.3%</td><td align="center">0.37×</td></tr>
    <tr><td>MovieLens-100K<br><sub>RMSE ↓</sub></td><td align="center">0.969</td><td align="center">1.005</td><td align="center">1.018</td><td align="center"><b>0.933</b></td><td align="center"><ins>0.958</ins></td><td align="center">+3.6%</td><td align="center">+4.7%</td><td align="center">0.33×</td></tr>
    <tr><td>MovieLens-1M<br><sub>RMSE ↓</sub></td><td align="center">1.051</td><td align="center">1.094</td><td align="center">1.081</td><td align="center"><ins>0.981</ins></td><td align="center"><b>0.917</b></td><td align="center">+4.0%</td><td align="center">+2.9%</td><td align="center">0.27×</td></tr>
    <tr><td>Gas drift<br><sub>微调 · Acc ↑</sub></td><td align="center"><ins>85.45</ins></td><td align="center">85.38</td><td align="center">80.66</td><td align="center">82.34</td><td align="center"><b>90.66</b></td><td align="center">+0.08</td><td align="center">+4.79</td><td align="center">0.55×</td></tr>
    <tr><td>Gas drift<br><sub>回放 · Acc ↑</sub></td><td align="center"><ins>96.51</ins></td><td align="center">96.41</td><td align="center">96.34</td><td align="center"><b>96.54</b></td><td align="center">96.23</td><td align="center">+0.10</td><td align="center">+0.16</td><td align="center">0.55×</td></tr>
    <tr><td colspan="9"><i>持续学习</i></td></tr>
    <tr><td>Rotated MNIST<br><sub>微调 · Acc ↑</sub></td><td align="center">57.66</td><td align="center">57.11</td><td align="center">57.28</td><td align="center"><b>62.19</b></td><td align="center"><ins>59.69</ins></td><td align="center">+0.55</td><td align="center">+0.38</td><td align="center">0.58×</td></tr>
    <tr><td>Rotated MNIST<br><sub>回放 · Acc ↑</sub></td><td align="center">88.58</td><td align="center">87.17</td><td align="center">87.14</td><td align="center"><b>90.72</b></td><td align="center"><ins>88.88</ins></td><td align="center">+1.41</td><td align="center">+1.44</td><td align="center">0.58×</td></tr>
  </tbody>
</table>

在每个漂移任务和持续学习任务上，STRATA 的测试误差都低于同秩的单子空间和不嵌套的 Independent 变体（表 1、图 3）。Independent 拥有同样的三个记忆却没有嵌套，只在七个任务中的三个上优于单子空间，可见提升来自嵌套本身，而不是多出来的记忆。

<p align="center">
  <img src="assets/nesting.png" width="62%" alt="七个任务上 STRATA 和 Independent 的测试误差与 Single-Grassmann 之比；STRATA 在七个任务上都低于 1，Independent 只在三个任务上低于 1。">
</p>
<p align="center"><sub><b>图 3.</b> STRATA 和 Independent 的测试误差与同秩 Single-Grassmann 之比（分类任务用错误率）；小于 1 表示该方法更好。</sub></p>

在 ETTh2 上，STRATA 取得五个优化器中最低的测试误差，低于全状态的 AdamW 和 GaLore，而优化器状态只有 AdamW 的约三分之一。AdamW 的训练损失远低于其他方法，但每种方法的测试误差都在早期达到最低点后随着拟合训练时段而回升，STRATA 回升得最少（图 4）。在两个 MovieLens 数据集上，嵌套降低了单子空间的误差，状态约为 AdamW 的三分之一。在气体传感器漂移上，微调时 STRATA 仅次于 GaLore，回放时与 AdamW 持平，状态约为后者的一半；在 Rotated MNIST 上，它相对单子空间的优势在回放下更大。

<p align="center">
  <img src="assets/etth2_curves.png" width="100%" alt="ETTh2 上 STRATA、Single-Grassmann、AdamW、GaLore 和 Independent 在 1000 个 epoch 内的训练、验证和测试 MSE（对数坐标）。">
</p>
<p align="center"><sub><b>图 4.</b> ETTh2 上各方法所选配置的训练、验证和测试 MSE（对数坐标）。</sub></p>

### 静态基准

嵌套在静态基准上同样有效。STRATA 在全部五个设置上都优于同秩的单子空间，在 PubMed + GraphSAGE 上最多高出 3.7 个百分点；在三个引文图设置上还优于全状态的 AdamW，而优化器状态只有 AdamW 的 38%–78%。在 red Wine Quality 的 MLP 上，它是五个方法中准确率最高的。

<p align="center"><sub><b>表 2.</b> 静态基准上秩为 64 时的测试准确率（%），以及 STRATA 的优化器状态与 AdamW 之比。论文给出了全部五个方法的结果。</sub></p>

<div align="center">

| 设置 | STRATA | Single-G | AdamW | Δ<sub>SG</sub> | State |
| :-- | :-: | :-: | :-: | :-: | :-: |
| CiteSeer, GraphSAGE | 55.75 | 53.98 | 55.30 | +1.77 | 0.38× |
| PubMed, GCN | 71.74 | 71.21 | 70.45 | +0.53 | 0.78× |
| PubMed, GraphSAGE | 71.62 | 67.90 | 69.06 | +3.72 | 0.58× |
| Adult, MLP | 81.51 | 81.28 | 81.91 | +0.23 | 0.54× |
| Wine (red), MLP | 71.50 | 69.70 | 71.49 | +1.80 | 0.47× |

</div>

### 嵌套为何有效

图 5 在 PubMed + GraphSAGE 上每次去掉或改动 STRATA 的一个组件；在这个设置上，STRATA 同时优于单子空间和 AdamW。十种改动全部降低了测试准确率。冻结旗、去掉动量搬运、把记忆顺序反过来让核心跟随最短记忆，这三种代价最大：内层块必须跟随最长的记忆，动量必须随旗移动，这与理论分析的要求一致。

<p align="center">
  <img src="assets/ablation.png" width="62%" alt="PubMed + GraphSAGE 上十种 STRATA 消融的测试准确率变化；全部为负，从等块权重的 -0.44 个百分点到预热后冻结旗的 -3.98 个百分点。">
</p>
<p align="center"><sub><b>图 5.</b> 在 PubMed + GraphSAGE 上去掉或改动 STRATA 的一个组件后，测试准确率的变化。</sub></p>

STRATA 存有三个 sketch，所以状态比同秩的单子空间多。把单子空间的秩从 64 提高到 82 使存储的状态持平，差距依然存在：在相同的学习率和旗步长搜索下，STRATA 仍然更准确，可见它的优势并非来自额外的内存。

## 快速开始

### 安装

STRATA 需要 Python ≥ 3.9 和 PyTorch ≥ 2.1。请先按 CPU 或 CUDA 版本安装 PyTorch，再运行：

```bash
git clone https://github.com/Hik289/manifold-strata-optimization.git
cd manifold-strata-optimization
pip install -e .                    # 优化器本身：torch、numpy、scipy
pip install -e ".[experiments]"     # 可选：训练脚本的依赖
```

下面两项检查在 CPU 上几秒内完成，不需要任何数据：

```bash
python examples/quickstart.py --steps 40    # 训练一个小型回归模型
python experiments/test_numerical.py        # 双精度下的 13 项数值检查
```

### 用法

在任何训练循环里，`STRATAAdamW` 都可以直接替换 `torch.optim.AdamW`。下面的参数就是论文使用的设置。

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

较短一边大于最大秩 $`R`$ 的权重矩阵使用嵌套状态，4D 卷积核会先展开成矩阵。向量、偏置、归一化参数和较小的矩阵使用 AdamW。`state_dict()` 和 `load_state_dict()` 的用法与其他 PyTorch 优化器相同。对比方法 `SingleGrassmannAdamW`、`IndependentGrassmannAdamW` 和 `GaLoreAdamW` 使用同样的接口（见 [API 说明](API.md)）。

### 超参数

| 参数 | 含义 | 论文中的设置 |
| :-- | :-- | :-- |
| `ranks` | 嵌套子空间的累计秩 $`r_1\lt\cdots\lt r_K=R`$ | `(R/4, R/2, R)`；漂移任务 `R = 32`，其余 `64` |
| `rhos` | 协方差记忆 $`\rho_k`$，从长到短 | `(0.999, 0.98, 0.9)` |
| `a_ks`、`a_perp` | 块权重 $`a_k`$ 和残差权重 $`a_\perp`$ | `(1, 0.7, 0.4)` 和 `0.2` |
| `omegas` | 能量权重 $`\omega_k`$ | `(1, 1, 1)` |
| `beta1s`、`beta2s` | 各块的 Adam 衰减率 | `0.9` 和 `0.999` |
| `tau` | 旗的刷新间隔 $`\tau`$ | `50` |
| `xi` | 旗步长 $`\xi`$ | `1e-3`；漂移任务在 `{1e-3, 0.1, 10}` 中搜索 |
| `p`、`gamma` | sketch 过采样数和 Nyström 正则项 | `8` 和 `1e-6` |
| `eps` | 自适应分母的下限 $`\epsilon`$ | `1e-6` |
| `weight_decay` | 解耦权重衰减 $`\lambda`$ | `0` |

请显式传入这些值，因为部分构造函数默认值与之不同，例如 `rhos=(0.999, 0.99, 0.9)` 和 `tau=25`。各步骤的精确顺序见[算法说明](algorithm.md)。

## 复现论文结果

除图 2 是解析曲线外，上面每个表和图都来自 [`experiments/revision/`](../experiments/revision) 中的一个训练脚本：

| 结果 | 训练脚本 | 设备 |
| :-- | :-- | :-: |
| 表 1、图 3–4：ETTh2、MovieLens-100K 和 -1M、气体传感器漂移 | [`train_new_families.py`](../experiments/revision/train_new_families.py) | CPU |
| 表 1、图 3：微调或回放下的 Rotated MNIST | [`train_stream.py`](../experiments/revision/train_stream.py) | CUDA |
| 表 2、图 5：CiteSeer 和 PubMed 上的 GCN 与 GraphSAGE，以及消融 | [`train_graph_extra.py`](../experiments/revision/train_graph_extra.py) | CUDA |
| 表 2：Adult 和 red Wine Quality | [`train_tabular.py`](../experiments/revision/train_tabular.py) | CUDA |

例如，下面先运行验证集为 STRATA 选出的 ETTh2 配置，再运行十种消融中的一种：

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

方法名为 `strata`、`single`、`independent`、`adamw` 和 `galore`。消融名为 `same_rho`、`reverse_rho`、`equal_a`、`no_residual`、`random_flag`、`no_transport`、`frozen_after_warmup`、`heterogeneous_memory`、`periodic_svd` 和 `least_squares_transport`。一次比较要运行每个方法的全部候选设置，并且只按验证集选择；[`configs/experiments.json`](../configs/experiments.json) 列出了所有候选，[`configs/README.md`](../configs/README.md) 说明如何把它们作为队列运行。[实验指南](EXPERIMENTS.md)介绍每个任务的数据准备，[复现指南](REPRODUCIBILITY.md)说明选择流程和参考环境。

## 仓库结构

```text
manifold-strata-optimization/
├── experiments/
│   ├── strata_pkg/          STRATA-AdamW、旗流形几何与低秩对比方法
│   ├── revision/            论文实验的训练、数据准备与分析脚本
│   ├── test_numerical.py    优化器的数值检查
│   └── train_*.py           较早的图像、图学习与科学计算训练脚本
├── examples/quickstart.py   不需要数据的 CPU 示例
├── configs/                 各项比较的候选设置与任务队列
├── docs/                    API、算法、实验与复现说明
├── analysis/                对结果和理论的独立检查
├── data/scripts/            数据检查与梯度测量
├── figures/                 绘图脚本
├── results/                 已完成运行的保存结果
├── tools/                   发布检查与队列设置
└── paper/                   论文较早版本的 LaTeX 源码
```

## 引用

如果 STRATA 对你的工作有帮助，请引用：

```bibtex
@software{strata2026,
  title  = {{STRATA}: Nested Multi-Timescale Subspaces for Memory-Efficient Adaptive Optimization},
  author = {{STRATA Contributors}},
  year   = {2026},
  url    = {https://github.com/Hik289/manifold-strata-optimization}
}
```

## 许可证

STRATA 以 [MIT 许可证](../LICENSE)发布。`experiments/revision/vendor/` 中的 Muon 对比方法是 [KellerJordan/Muon](https://github.com/KellerJordan/Muon) 的原样副本，沿用其 MIT 许可证（见[第三方说明](../THIRD_PARTY_NOTICES.md)）。仓库不包含数据集，数据集的使用遵守各自提供方的条款。
