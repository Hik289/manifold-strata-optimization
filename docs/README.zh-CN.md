<div align="center">

<h1>STRATA: Nested Multi-Timescale Subspaces<br>for Memory-Efficient Adaptive Optimization</h1>

官方 PyTorch 实现

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-2EA44F)](../LICENSE)

[方法](#方法) &nbsp;·&nbsp; [理论](#理论) &nbsp;·&nbsp; [实验结果](#实验结果) &nbsp;·&nbsp; [快速开始](#快速开始) &nbsp;·&nbsp; [复现](#复现论文结果) &nbsp;·&nbsp; [引用](#引用) &nbsp;·&nbsp; [English](../README.md)

</div>

<p align="center">
  <a href="assets/strata_overview.png">
    <img src="assets/strata_overview.png" width="100%" alt="STRATA 的一次迭代：上排是每一步的更新，嵌套的旗把梯度分成三个块和一个残差，每块对自己的投影运行 Adam，各块与归一化的残差合成权重更新；下排是多时间尺度协方差 sketch、每 tau 步一次的黎曼上升与 QR 收回，以及旋转一阶矩、重置二阶矩的 Procrustes 对齐。">
  </a>
</p>
<p align="center"><sub><b>图 1.</b> 含 K = 3 个块时，STRATA 对矩阵参数 W ∈ ℝ<sup>m×d</sup> 的一次迭代。上排：每一步的更新，各块对梯度在本块上的投影 Z<sub>k</sub> = G<sub>t</sub>U<sub>t</sub><sup>[k]</sup> 运行 Adam，残差 G<sub>⊥</sub> 做一步归一化更新。下排：每步更新的 sketch，以及每 τ 步一次的旗刷新：旗沿黎曼上升方向移动一步，一阶矩随之旋转。</sub></p>

**一句话总结。** 低秩优化器把 Adam 的状态压缩进一个在单一时间尺度上估计的梯度子空间，但没有哪一个记忆长度能同时照顾以不同速率漂移的方向。STRATA 把状态存放在一个旗（flag）上，即一串嵌套的子空间：核心保留最长的梯度记忆，越往外的层保留越短的记忆，于是同一份秩预算里既有稳定的核心，也有灵敏的外层。

## 摘要

自适应优化器为每个参数保存两个动量，仅优化器状态就是模型大小的两倍。低秩方法把这部分状态压缩进一个在单一时间尺度上估计的梯度子空间。当梯度几何发生漂移时，这迫使它做出折中：长记忆能抑制噪声，却跟不上漂移；短记忆能跟上漂移，却会放大噪声。我们证明，没有任何单一记忆能同时服务以不同速率漂移的方向，并提出 STRATA：它把优化器状态存放在一个旗上，即一串嵌套的子空间，其内层核心跟随最长的梯度记忆，外层依次跟随越来越短的记忆。STRATA 在多时间尺度能量上做黎曼上升来刷新旗，并用 Procrustes 搬运把 Adam 动量带过每次刷新。我们证明：当各协方差可交换时，最优旗恰好把方向分配到各个时间尺度；旗跟踪的噪声增益和漂移增益是紧的；收敛性、稳定性和 PAC-Bayes 保证对完整且不断演化的优化器状态都成立。实验表明，在全部五个漂移的真实数据任务上，STRATA 都同时优于同秩的单子空间和不嵌套的多时间尺度变体；在 ETTh2 预测上，它以约 AdamW 三分之一的优化器状态取得所有方法中最低的误差。

## 动态

- **[2026-12-13]** 随论文当前修订同步更新。图 2–5 按论文的样式重新绘制，[`figures/`](../figures) 可以原样复现它们。
- **[2026-12-11]** 随论文修订更新：摘要、定理编号，以及相对误差、消融和等状态对照的结果。[`figures/`](../figures) 现在可以重新生成图 2–5。
- **[2026-11-05]** 首次发布优化器、对比方法、训练脚本和数值检查。

## 方法

### 单一记忆无法照顾所有漂移速率

投影类方法在线估计梯度协方差 $`C_t\text{，}`$并且整个子空间只用一个时间尺度。标准做法是用记忆为 $`\rho=1-h`$ 的指数滑动平均，相当于平均最近约 $`1/h`$ 个梯度。它的误差主要由两项组成：噪声项随 $`h`$ 增大，漂移项随 $`h`$ 减小（推论 4.7）：

```math
f_\nu(h)=\underbrace{\sqrt{v\iota\,h}}_{\text{noise}}+\underbrace{\frac{\nu}{h}}_{\text{drift}},
\qquad
h_\nu=\arg\min_{h\gt 0}f_\nu(h)=\Big(\frac{4\nu^{2}}{v\iota}\Big)^{1/3},
```

其中 $`v\iota`$ 衡量梯度噪声，$`\nu`$ 是 $`C_t`$ 每一步的漂移量。因此最优记忆取决于漂移速率：漂移与噪声之比跨越三个数量级时，所需的记忆从 $`\rho=0.9`$ 到 $`\rho=0.999`$ 不等（图 2）。两种漂移速率相差 $`r`$ 倍时，最好的单一记忆至少在其中一种速率上比最优差 $`\mathsf m(r)\sim\frac23\,2^{-1/3}r^{2/9}`$ 倍，且 $`\mathsf m(10^3)\gt 2.5`$（命题 4.8）。

<p align="center">
  <img src="assets/memory_drift.png" width="58%" alt="慢、中、快三种漂移下，协方差误差与其最小值之比随平均速率 h 的变化（对数坐标），三条曲线的最小值分别位于 rho = 0.999、0.98 和 0.9。">
</p>
<p align="center"><sub><b>图 2.</b> 协方差误差与记忆。滑动平均的主误差 √(vιh) + ν/h 与其最小值之比，分别对应慢、中、快三种漂移。三个最优点正是 STRATA 使用的记忆 ρ = 0.999、0.98 和 0.9。</sub></p>

### 嵌套的多时间尺度状态

设权重矩阵的梯度为 $`G_t\in\mathbb R^{m\times d}\ (d\le m)\text{。}`$STRATA 取秩 $`r_1\lt\cdots\lt r_K=R`$ 和记忆 $`\rho_1\gt\cdots\gt\rho_K\text{，}`$并把正交基 $`U=[U^{[1]},\dots,U^{[K]}]\in\mathbb R^{d\times R}`$ 分成若干块。前缀投影 $`P_k=\sum_{j\le k}U^{[j]}U^{[j]\top}`$ 张成嵌套子空间 $`\mathrm{range}\,P_1\subset\cdots\subset\mathrm{range}\,P_K\text{。}`$这条子空间链在块内旋转下保持不变，所以状态位于旗流形上，$`K=1`$ 时退化为单子空间方法所用的 Grassmann 流形。设 $`C_k`$ 是记忆 $`\rho_k`$ 下的协方差估计，权重 $`\omega_k\gt 0\text{，}`$STRATA 跟踪多时间尺度旗能量的极大点：

```math
\Phi(U;C)=\sum_{k=1}^{K}\omega_k\,\mathrm{tr}\big(P_kC_k\big)
=\sum_{j=1}^{K}\mathrm{tr}\big(U^{[j]\top}A_jU^{[j]}\big),
\qquad
A_j=\sum_{k=j}^{K}\omega_kC_k .
```

放在第 $`j`$ 块的方向由 $`A_j`$ 打分，而 $`A_j`$ 汇集了所有不长于 $`\rho_j`$ 的记忆。因此核心偏好在每个时间尺度上都有能量的方向，最外层只看最短的记忆：持续存在的方向沉入核心，短暂出现的方向只在仍有能量时占据外层。

### 一次迭代

| 步骤 | 内容 | 频率 |
| :-- | :-- | :-: |
| **协方差&nbsp;sketch** | 每个记忆按 $`Y_k\leftarrow\rho_kY_k+(1-\rho_k)\,G_t^\top(G_t\Omega_k)`$ 维护一个 Nyström sketch，因此从不存储 $`d\times d`$ 的协方差。 | 每步 |
| **块更新** | 对每块的投影 $`Z_k=G_tU^{[k]}`$ 运行 Adam，并对残差 $`G_\perp=G_t(I-UU^\top)`$ 做一步归一化更新，残差不保存状态。 | 每步 |
| **旗刷新** | 用 sketch 重建的协方差在 $`\Phi`$ 上做一步黎曼上升，再用 QR 收回流形。 | 每&nbsp;<i>τ</i>&nbsp;步 |
| **动量搬运** | 用正交 Procrustes 把新块与旧块对齐，一阶矩随块旋转，二阶矩重新开始，并使用单独的偏差修正计数器。 | 每&nbsp;<i>τ</i>&nbsp;步 |

权重更新把各块提升回原空间的方向、残差步和解耦的权重衰减合在一起：

```math
D_t=\sum_{k=1}^{K}a_k\,\frac{\widehat M_k}{\sqrt{\widehat V_k}+\epsilon}\,U^{[k]\top}
+a_\perp\,\frac{G_\perp}{\lVert G_\perp\rVert_F/\sqrt{md}+\epsilon},
\qquad
W_{t+1}=(1-\eta_t\lambda)\,W_t-\eta_t D_t .
```

对 $`W\in\mathbb R^{m\times d}\ (d\le m)\text{，}`$STRATA 为动量、旗以及 sketch 和探针共存储 $`2mR+dR+2d\sum_k s_k`$ 个数，其中 $`s_k=\min(d,r_k+p)\text{；}`$AdamW 存储 $`2md`$ 个。秩取 (16,&nbsp;32,&nbsp;64)、$`p=8`$ 时，4096&nbsp;×&nbsp;1024 矩阵上的比值是 0.10，128&nbsp;×&nbsp;128 矩阵上却是 1.81，所以所有结果都报告从检查点实测的状态大小。

## 理论

分析刻画了刷新所寻找的旗，界定了带噪平均估计和跟踪这些旗的精度，证明了状态不断演化时的收敛性，并给出完整状态的泛化误差界。编号为 4.x 的结果在论文第 4 节给出，其余结果在附录 B 中给出，附录 B 证明了全部结果。

<p align="center"><sub><b>表 1.</b> 主要理论结果。</sub></p>

| 结果 | 内容 | 论文 |
| :-- | :-- | :-: |
| **最优旗是整数分配** | 协方差可交换时，在旗上最大化 $`\Phi`$ 等价于把特征方向线性分配到各块，且其线性松弛取值相同。 | 定理&nbsp;4.2 |
| **共同顺序下嵌套无损** | 若各协方差的特征值顺序一致，同一个旗对每个前缀同时最优。 | 推论&nbsp;B.2.6 |
| **单一记忆无法服务两种漂移速率** | 两种漂移速率相差 $`r`$ 倍时，最好的单一记忆至少在其中一种上损失 $`\mathsf m(r)`$ 倍，且 $`\mathsf m`$ 无界增长。 | 命题&nbsp;4.8 |
| **旗跟踪以紧的增益收缩** | 每次刷新把跟踪误差压缩到原来的 $`q\lt 1`$ 倍，漂移和噪声分别以紧的增益 $`1/(1-q)`$ 和 $`\xi^2/(1-q^2)`$ 进入。 | 定理&nbsp;4.11 |
| **逐坐标 Adam 依赖于基** | 块内旋转会改变 Adam 的更新，所以二阶矩无法被精确搬运，STRATA 因此将其重置。 | 命题&nbsp;B.4.15 |
| **演化状态下的驻点收敛** | 对不断演化的预条件子，非凸驻点收敛和 PL 收敛率都成立，动量滞后、搬运误差和归一化误差都显式出现。 | 定理&nbsp;4.15、<br>推论&nbsp;4.16 |
| **实际更新的收敛性** | 使用 STRATA 实际采用的、依赖当前梯度的归一化时，$`\frac1T\sum_t\mathbb E\lVert\nabla F(w_t)\rVert^2=O(T^{-1/2})\text{，}`$至多相差一个归一化缺陷项。 | 定理&nbsp;4.18 |
| **$`1/n`$ 阶的全状态稳定性** | 替换单个样本的稳定性分析同时追踪参数、旗、sketch 和两个动量；只要耦合递推是压缩的，泛化差距就是 $`O(1/n)\text{。}`$ | 定理&nbsp;4.19 |
| **旗对齐的 PAC-Bayes 界** | 每块按自身平均曲率的对数计入复杂度，而不是对所有方向统一使用最坏情况的曲率。 | 定理&nbsp;4.22 |
| **细化旗会降低复杂度** | 把一个块拆成平均曲率不同的子块，会严格降低 PAC-Bayes 复杂度。 | 命题&nbsp;B.12.7 |

## 实验结果

我们把 STRATA 与 AdamW、使用周期性 SVD 的 GaLore 以及两个同秩的对照进行比较。**Single-Grassmann** 即 $`K=1`$ 的 STRATA，是使用相同 sketch、刷新、搬运和残差步的单个子空间；**Independent-Grassmann** 为每个记忆各跟踪一个子空间但不嵌套。这两个对照分别用于单独考察多时间尺度状态和嵌套。所有方法都训练 1000 个 epoch，模型、学习率调度、梯度裁剪和数值精度都相同，搜索预算也相同：漂移任务上每个方法 6 个候选，其余任务上 2 个学习率。我们按最后 100 个 epoch 的验证指标均值选择配置，并报告同一窗口内的测试指标。STRATA 的秩取 $`(R/4,R/2,R)\text{，}`$漂移任务上 $`R=32\text{，}`$其余任务上 $`R=64\text{；}`$所有任务的记忆都是 $`\rho=(0.999,0.98,0.9)\text{。}`$

<p align="center"><sub><b>表 2.</b> 漂移的真实数据与持续学习。最后 100 个 epoch 的测试指标（↓/↑ 表示越低/越高越好）；最好的结果<b>加粗</b>，第二好的<ins>加下划线</ins>。State 为 STRATA 的优化器状态与 AdamW 之比。</sub></p>

<table align="center">
  <thead>
    <tr>
      <th align="left">任务</th>
      <th align="center">指标</th>
      <th align="center">STRATA</th>
      <th align="center">Single&#8209;G</th>
      <th align="center">Indep.</th>
      <th align="center">AdamW</th>
      <th align="center">GaLore</th>
      <th align="center">State</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="8">漂移的真实数据</td></tr>
    <tr><td>ETTh2</td><td align="center">MSE&nbsp;↓</td><td align="center"><b>1.744</b></td><td align="center">2.380</td><td align="center">2.189</td><td align="center">2.169</td><td align="center"><ins>1.792</ins></td><td align="center">0.37×</td></tr>
    <tr><td>MovieLens-100K</td><td align="center">RMSE&nbsp;↓</td><td align="center">0.969</td><td align="center">1.005</td><td align="center">1.018</td><td align="center"><b>0.933</b></td><td align="center"><ins>0.958</ins></td><td align="center">0.33×</td></tr>
    <tr><td>MovieLens-1M</td><td align="center">RMSE&nbsp;↓</td><td align="center">1.051</td><td align="center">1.094</td><td align="center">1.081</td><td align="center"><ins>0.981</ins></td><td align="center"><b>0.917</b></td><td align="center">0.27×</td></tr>
    <tr><td>Gas drift（微调）</td><td align="center">准确率&nbsp;(%)&nbsp;↑</td><td align="center"><ins>85.45</ins></td><td align="center">85.38</td><td align="center">80.66</td><td align="center">82.34</td><td align="center"><b>90.66</b></td><td align="center">0.55×</td></tr>
    <tr><td>Gas drift（回放）</td><td align="center">准确率&nbsp;(%)&nbsp;↑</td><td align="center"><ins>96.51</ins></td><td align="center">96.41</td><td align="center">96.34</td><td align="center"><b>96.54</b></td><td align="center">96.23</td><td align="center">0.55×</td></tr>
    <tr><td colspan="8">持续学习</td></tr>
    <tr><td>Rotated MNIST（微调）</td><td align="center">准确率&nbsp;(%)&nbsp;↑</td><td align="center">57.66</td><td align="center">57.11</td><td align="center">57.28</td><td align="center"><b>62.19</b></td><td align="center"><ins>59.69</ins></td><td align="center">0.58×</td></tr>
    <tr><td>Rotated MNIST（回放）</td><td align="center">准确率&nbsp;(%)&nbsp;↑</td><td align="center">88.58</td><td align="center">87.17</td><td align="center">87.14</td><td align="center"><b>90.72</b></td><td align="center"><ins>88.88</ins></td><td align="center">0.58×</td></tr>
  </tbody>
</table>

**嵌套同时优于两种几何基线。** 在全部七个漂移与持续学习任务上，STRATA 的测试误差都低于同秩的单子空间和不嵌套的 Independent 变体（表 2、表 3）。单子空间只用一个记忆服务所有方向，要么跟不上快速漂移的方向，要么在慢速方向上噪声大。Independent 拥有全部三个记忆，却只在三个任务上优于单子空间，因为它的每个子空间都各自重新估计主方向，而旗的外层与核心正交，会添加新的方向。可见提升来自嵌套。

<p align="center"><sub><b>表 3.</b> 相对测试误差。相对同秩 Single-Grassmann 的测试误差变化（%，分类任务用错误率）；负值表示该方法更好，两者中更好的<b>加粗</b>。</sub></p>

<div align="center">

| 任务 | STRATA | Independent |
| :-- | :-: | :-: |
| ETTh2 | **−26.7** | −8.0 |
| MovieLens-100K | **−3.6** | +1.2 |
| MovieLens-1M | **−4.0** | −1.2 |
| Gas drift（微调） | **−0.5** | +32.2 |
| Gas drift（回放） | **−2.7** | +1.8 |
| Rotated MNIST（微调） | **−1.3** | −0.4 |
| Rotated MNIST（回放） | **−11.0** | +0.2 |
| 误差更低的任务数 | **7/7** | 3/7 |

</div>

**以三分之一的状态取得最低的预测误差。** 在 ETTh2 上，STRATA 取得五个优化器中最低的测试误差，比 AdamW 低 20%，而优化器状态只有 AdamW 的 37%（图 3c）。AdamW 对训练时段拟合得最好，但所有方法的测试误差都在早期达到最低点后回升，STRATA 回升得最少（图 3a、b），这与它的核心在约一千步的窗口上平均梯度几何相符。

<p align="center">
  <img src="assets/etth2_curves.png" width="100%" alt="ETTh2 的三个子图：STRATA、Single-Grassmann、Independent、GaLore 和 AdamW 在 1000 个 epoch 内的训练 MSE 与测试 MSE，以及报告的测试 MSE 与优化器状态（相对 AdamW）的关系；STRATA 以 AdamW 0.37 倍的状态取得最低误差。">
</p>
<p align="center"><sub><b>图 3.</b> ETTh2 预测。(a) 训练 MSE 和 (b) 测试 MSE（粗线为 25 个 epoch 的滑动平均）；(c) 报告的测试 MSE 与优化器状态（相对 AdamW）的关系。</sub></p>

**漂移速率差异越大，提升越明显。** 在 MovieLens 上，嵌套把单子空间的误差降低约 4%，状态至多为 AdamW 的三分之一，且 STRATA 的留出误差在几何方法中回升最少。在气体传感器漂移上，STRATA 在两种设置下都排第二，状态约为 AdamW 的一半。在 Rotated MNIST 上，回放把它相对单子空间的提升从 0.55 个百分点提高到 1.41 个百分点。回放混合了以不同速率漂移的旋转方向，单一记忆无法同时照顾，旗却可以。

**每个组件都不可或缺。** 表 4 的十种消融在 PubMed + GraphSAGE 上全部降低了测试准确率；在这个设置上，STRATA 优于单子空间和 AdamW。代价最大的是冻结旗、去掉动量搬运和反转记忆顺序（3.7–4.0 个百分点）。正如分析所预测的，旗必须移动，动量必须随旗一起移动，核心必须保持最长的记忆。

<p align="center"><sub><b>表 4.</b> PubMed/GraphSAGE 上的消融。相对完整 STRATA（71.62%）的测试准确率变化（百分点）。</sub></p>

<div align="center">

| 组件 | 变体 | 变化 |
| :-- | :-- | :-: |
| 旗刷新 | 预热后冻结 | −3.98 |
| | 合并协方差的 SVD | −2.07 |
| | 固定的随机旗 | −1.46 |
| 动量 | 不搬运 | −3.80 |
| | 各块衰减率不同 | −0.79 |
| | 最小二乘搬运 | −0.72 |
| 记忆 | 反转（$`\rho`$ 递增） | −3.70 |
| | 相同（$`\rho_k=0.98`$） | −1.43 |
| 更新权重 | 去掉残差步（$`a_\perp=0`$） | −2.26 |
| | 等块权重 | −0.44 |

</div>

**优势并非来自额外的状态。** STRATA 存有三个 sketch，所以状态比同秩的单子空间多。在相同的六候选搜索（学习率与旗步长）下，秩为 82、存储状态与 STRATA 持平（2.31 MiB 对 2.32 MiB）的单子空间在 PubMed/GraphSAGE 上达到 72.92%，低于 STRATA 的 73.38%（论文表 12）。

<details>
<summary><b>静态基准</b>（论文表 14 和表 15）</summary>

<br>

嵌套在没有数据漂移时同样有效。STRATA 在每个静态设置上都优于同秩的单子空间，在 PubMed/GraphSAGE 上最多高出 3.7 个百分点，在三个引文图设置上还优于 AdamW。即使没有数据漂移，梯度协方差也会随参数变化，各方向在不同时刻稳定下来，旗把已经稳定的方向留在核心中。STRATA 存储的状态是 AdamW 的 38%–78%，而峰值内存与 AdamW 相差不超过 4%，因为这些小模型的峰值内存主要由权重、梯度和激活决定。

<p align="center"><sub><b>静态基准。</b>秩为 64 时，从两个学习率中按验证集选出的配置的测试准确率（%）；最好的结果<b>加粗</b>。State 和峰值内存均为 STRATA 相对 AdamW 的比值。</sub></p>

<table align="center">
  <thead>
    <tr>
      <th align="left">设置</th>
      <th align="center">STRATA</th>
      <th align="center">Single&#8209;G</th>
      <th align="center">Indep.</th>
      <th align="center">AdamW</th>
      <th align="center">GaLore</th>
      <th align="center">State</th>
      <th align="center">峰值内存</th>
    </tr>
  </thead>
  <tbody>
    <tr><td colspan="8">引文图</td></tr>
    <tr><td>CiteSeer, GraphSAGE</td><td align="center">55.75</td><td align="center">53.98</td><td align="center">55.84</td><td align="center">55.30</td><td align="center"><b>65.12</b></td><td align="center">0.38×</td><td align="center">0.96×</td></tr>
    <tr><td>PubMed, GCN</td><td align="center">71.74</td><td align="center">71.21</td><td align="center">68.78</td><td align="center">70.45</td><td align="center"><b>75.92</b></td><td align="center">0.78×</td><td align="center">1.00×</td></tr>
    <tr><td>PubMed, GraphSAGE</td><td align="center">71.62</td><td align="center">67.90</td><td align="center">74.15</td><td align="center">69.06</td><td align="center"><b>75.80</b></td><td align="center">0.58×</td><td align="center">1.00×</td></tr>
    <tr><td colspan="8">表格数据</td></tr>
    <tr><td>Adult, MLP</td><td align="center">81.51</td><td align="center">81.28</td><td align="center">81.51</td><td align="center"><b>81.91</b></td><td align="center">81.84</td><td align="center">0.54×</td><td align="center">0.99×</td></tr>
    <tr><td>Wine (red), MLP</td><td align="center"><b>71.50</b></td><td align="center">69.70</td><td align="center">70.18</td><td align="center">71.49</td><td align="center">71.05</td><td align="center">0.47×</td><td align="center">1.02×</td></tr>
  </tbody>
</table>

</details>

## 快速开始

### 安装

STRATA 需要 Python 3.9 或更高版本，以及 PyTorch 2.1 或更高版本。请先按 CPU 或 CUDA 版本安装 PyTorch，再运行：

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

较短一边大于最大秩 $`R`$ 的权重矩阵使用嵌套状态，4D 卷积核会先展开成矩阵。向量、偏置、归一化参数和较小的矩阵使用 AdamW。`state_dict()` 和 `load_state_dict()` 的用法与其他 PyTorch 优化器相同，对比方法 `SingleGrassmannAdamW`、`IndependentGrassmannAdamW` 和 `GaLoreAdamW` 也使用同样的接口（见 [API 说明](API.md)）。

### 超参数

| 参数 | 含义 | 论文中的设置 |
| :-- | :-- | :-- |
| `ranks` | 嵌套子空间的累计秩 $`r_1\lt\cdots\lt r_K=R`$ | `(R/4, R/2, R)` |
| `rhos` | 协方差记忆 $`\rho_k\text{，}`$从长到短 | `(0.999, 0.98, 0.9)` |
| `a_ks` | 块权重 $`a_k`$ | `(1, 0.7, 0.4)` |
| `a_perp` | 残差步的权重 $`a_\perp`$ | `0.2` |
| `omegas` | 能量权重 $`\omega_k`$ | `(1, 1, 1)` |
| `beta1s`、`beta2s` | 各块的 Adam 衰减率 | `0.9` 和 `0.999` |
| `tau` | 旗的刷新间隔 $`\tau`$ | `50` |
| `xi` | 旗步长 $`\xi`$ | `1e-3` |
| `p`、`gamma` | sketch 过采样数和 Nyström 正则项 | `8` 和 `1e-6` |
| `eps` | 自适应分母的下限 $`\epsilon`$ | `1e-6` |
| `weight_decay` | 解耦权重衰减 $`\lambda`$ | `0` |

最大秩在漂移任务上取 $`R=32\text{，}`$其余任务取 $`R=64\text{；}`$漂移任务还按验证集从 `1e-3`、`0.1` 和 `10` 中选择 `xi`。请显式传入这些值，因为部分构造函数默认值与之不同，例如 `rhos=(0.999, 0.99, 0.9)`、`a_perp=1.0` 和 `tau=25`。各步骤的精确顺序见[算法说明](algorithm.md)。

## 复现论文结果

上面的每个实验结果都来自 [`experiments/revision/`](../experiments/revision) 中的一个训练脚本，[`figures/`](../figures) 中的脚本可以重新生成论文的图 2–5。

| 论文中的结果 | 脚本 | 设备 |
| :-- | :-- | :-: |
| 表 2–3、图 3–4：ETTh2、MovieLens-100K 和 -1M、气体传感器漂移 | [`train_new_families.py`](../experiments/revision/train_new_families.py) | CPU |
| 表 2–3：微调或回放下的 Rotated MNIST | [`train_stream.py`](../experiments/revision/train_stream.py) | CUDA |
| 表 4、表 10–15：消融、旗步长与等状态对照、引文图 | [`train_graph_extra.py`](../experiments/revision/train_graph_extra.py) | CUDA |
| 表 14–15：Adult 和 red Wine Quality | [`train_tabular.py`](../experiments/revision/train_tabular.py) | CUDA |
| 图 2–5 | [`figures/`](../figures) | CPU |

例如，下面依次运行验证集为 STRATA 在 ETTh2 和回放下的 Rotated MNIST 上选出的配置，以及十种消融中的一种：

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

方法名为 `strata`、`single`、`independent`、`adamw` 和 `galore`。消融名为 `same_rho`、`reverse_rho`、`equal_a`、`no_residual`、`random_flag`、`no_transport`、`frozen_after_warmup`、`heterogeneous_memory`、`periodic_svd` 和 `least_squares_transport`。一次比较要运行每个方法的全部候选，并且只按验证集选择。[`configs/experiments.json`](../configs/experiments.json) 列出了所有候选，[`configs/README.md`](../configs/README.md) 说明如何把它们作为队列运行。[`results/`](../results) 保存了已完成运行的验证和测试指标，[实验指南](EXPERIMENTS.md)介绍每个任务的数据准备，[复现指南](REPRODUCIBILITY.md)说明选择流程和参考环境。

## 仓库结构

```text
manifold-strata-optimization/
├── experiments/
│   ├── strata_pkg/          STRATA-AdamW、旗流形几何与低秩对比方法
│   ├── revision/            论文实验的训练、数据准备与分析脚本
│   ├── test_numerical.py    优化器的数值检查
│   └── train_*.py           较早的图像、图学习与科学计算训练脚本
├── figures/                 图 2–5 的绘图脚本、共用样式与曲线数据
├── examples/quickstart.py   不需要数据的 CPU 示例
├── configs/                 各项比较的候选设置与任务队列
├── results/                 已完成运行的指标
├── docs/                    API、算法、实验与复现说明
├── analysis/                对理论的独立数值检查
└── tools/                   发布检查与队列设置
```

## 引用

如果 STRATA 对你的工作有帮助，请引用：

```bibtex
@software{strata2026,
  title  = {{STRATA}: Nested Multi-Timescale Subspaces for
            Memory-Efficient Adaptive Optimization},
  author = {{STRATA contributors}},
  year   = {2026},
  url    = {https://github.com/Hik289/manifold-strata-optimization}
}
```

## 许可证

STRATA 以 [MIT 许可证](../LICENSE)发布。`experiments/revision/vendor/` 中的 Muon 对比方法是 [KellerJordan/Muon](https://github.com/KellerJordan/Muon) 的原样副本，沿用其 MIT 许可证（见[第三方说明](../THIRD_PARTY_NOTICES.md)）。仓库不包含数据集，数据集的使用遵守各自提供方的条款。
