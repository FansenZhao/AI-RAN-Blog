# 同样是 9.1 dB，为什么一半的传输块会失败？用 NVIDIA Aerial SLS 做 5G 多小区仿真

**从 7 个站点、21 个小区和 210 个用户出发，理解 MU-MIMO 调度、CSI 反馈与小区边缘吞吐量**

2026 年 12 月 23 日 · NVIDIA Aerial CUDA-Accelerated RAN 26-3 · 5G NR / PyTorch / AI-RAN

假设一台终端分到了 16 个 PRB。第一种情况下，各个 PRB 的接收质量相同。第二种情况下，邻区恰好在半段频带上形成较强的干扰，另外半段的接收条件更好。把两组接收后的 SINR 在线性域取平均，再换算成 dB，结果都是 9.1 dB。

调度器能否给它们选同一个 MCS？

我们从 NVIDIA Aerial SLS 的公开代码中取出一条实际使用的误块率曲线，构造两组满足上述条件的输入。固定单层、MCS 10，频域平坦时，模型预测的初传误块率为 **3.07%**。让一半 PRB 的线性 SINR 低于平均值 30%，另一半高出 30%，预测误块率就升到了 **52.76%**。

这个例子只改变了频域起伏，没有改变平均信号质量。它解释了为什么研究多小区网络时，单看一张平均 SINR 热力图，很难预测最终的用户体验。

本文先搭出一套 5G NR 系统级实验，再用一段只依赖 Python 标准库的代码复算这两个数字。最后回到常见的 100 MHz TDD 网络，分析调度器如何利用 CSI-RS 和 SRS，以及为什么相同的下行占空比也可能得到不同的吞吐量。

> **数据说明**　开头的数字来自本文对官方曲线的独立计算，SINR 输入由本文构造。文中另列的网络吞吐量和 GPU 性能取自 NVIDIA 已发布的实验。本文提供的多小区对照实验供读者在自己的平台运行，没有将预测值当作空口实测值。

## 一、从一条 PUSCH 链路走向一张多小区网络

在上一篇 Aerial LLS 实验中，我们能从发送比特一路追到 DM-RS 信道估计、均衡符号、软比特和 CRC。给定一次分配，链路级仿真可以帮助定位译码为什么失败。

系统级仿真还要多问几个问题。为什么这个时隙选中了这个用户？相邻小区同时使用了哪些频率？上次得到的波束方向是否还有效？一个传输块失败后，下次重传会占掉谁的资源？

[NVIDIA Aerial SLS](https://docs.nvidia.com/aerial/sls/overview.html) 是基于 PyTorch 的系统级仿真器。它把一张网络中的多个小区、用户、无线信道、业务缓存和调度器放到同一条仿真时间轴上。在这个尺度上，逐比特运行每一条链路代价很高，SLS 使用物理层抽象，根据接收后的 SINR 和传输参数推算误块概率。

| 研究问题 | 更适合使用的工具 | 首先查看的结果 |
|---|---|---|
| 更换信道估计器，具体改善了哪些数据符号？ | Aerial LLS | 信道误差、EVM、LLR、CRC |
| 相同用户分布下，增加 MU-MIMO 配对能否提高边缘用户速率？ | Aerial SLS | UE 吞吐量分布、每个资源组的层数、调度历史 |
| 调整 CSI 更新周期后，重传会不会挤占新数据？ | Aerial SLS | 报告时刻、重传分配、实际交付比特 |
| 一台服务器能否按时完成真实基站的每个时隙？ | 目标硬件上的 cuPHY / cuBB 测试 | 处理时延、超时次数、前传和空口结果 |

[26-3 发布说明](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/release_notes/index.html)列出了 SLS 的 FDD/TDD 多小区下行、MU-MIMO、HARQ、OLLA、CSI-RS/SRS 反馈和 GPU 加速的 3GPP 信道模型。使用时有一条很重要的边界。

**当前公开的 `Simulation.run()` 支持 FDD 或 TDD 下行业务。** 虽然代码中已有上行和双向处理路径，公开入口仍会拒绝 `direction="ul"` 和 `direction="both"`。TDD 的 U 时隙可以承载 SRS 探测，但无法据此得到 PUSCH 用户面吞吐量。详见[仿真流程与方向限制](https://docs.nvidia.com/aerial/sls/guide/simulation)。

## 二、建立第一套实验环境

### 2.1 从 Aerial SDK 源码安装

如果已经为 LLS 克隆过 SDK，可以复用同一份仓库。LLS 与 SLS 各自维护 Python 项目和依赖锁文件，建议在新的终端中进入 SLS 目录，让 `uv` 管理它自己的环境。

截至撰写时，[官方快速入门](https://docs.nvidia.com/aerial/sls/quickstart)仍将 PyPI 安装列为后续发布方式。[源码项目](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/sls/pyproject.toml)声明 Python 版本至少为 3.12，仓库默认选用关闭 GIL 的 Python 3.14 自由线程版本，以便多个小区并行调度。已有仓库的读者跳过克隆步骤。

```bash
git clone https://github.com/NVIDIA/aerial-cuda-accelerated-ran.git
cd aerial-cuda-accelerated-ran/simulators/sls
git rev-parse HEAD
uv sync --locked
uv run aerial-sls --help
```

下面的检查会同时显示解释器、GIL、PyTorch 和 CUDA 状态。把它们与 Git 提交一起保存，可以避免换机器后只知道双方都安装了“Aerial 26-3”。

```bash
uv run python - <<'PY'
import sys
from importlib.metadata import version
import torch
import aerial_sls

print("Python:", sys.version)
print("GIL enabled:", getattr(sys, "_is_gil_enabled", lambda: "unknown")())
print("SLS:", version("aerial-sls"), aerial_sls.__file__)
print("Torch:", torch.__version__, "CUDA build:", torch.version.cuda)
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("CPU only")
PY
```

快速入门中的 PyTorch 最低版本与本文核对的主分支项目文件存在差异，前者列出 2.9.1，后者为 2.15.0。做复现实验时，以所选提交中的 `pyproject.toml` 和 `uv.lock` 为准。手工覆盖单个依赖会让后续排查困难。

### 2.2 CPU 和 GPU 分别能做什么

| 条件 | 建议配置 | 需要留意的限制 |
|---|---|---|
| 先确认安装、跑小场景 | CPU，`native`，UMa | 原生信道使用子载波级采样，大规模场景可能消耗大量内存 |
| 需要 GPU 加速的城区宏站场景 | CUDA，`gpu3gpp`，UMa | 可选择子载波、PRB 或 PRBG 采样 |
| 研究街道峡谷等微站环境 | CUDA，`gpu3gpp`，UMi | 原生后端没有 UMi 路径 |
| 希望同一脚本自动选择设备 | `RuntimeContext` 和后端使用默认值 | 正式对比时应记录实际选择，避免两台机器运行了不同模型 |

按[信道后端说明](https://docs.nvidia.com/aerial/sls/guide/channel)，GPU3GPP 路径需要兼容 CUDA 13 的驱动、支持 CUDA 的 PyTorch，以及 Ampere SM 8.0 或更新的 GPU。Linux 支持 x86_64 和 aarch64，要求 glibc 2.34 或更高。Linux 安装阶段会引入 GPU3GPP 依赖，即便最后仅使用 CPU，也要留意这一要求。

在 DGX Spark 或 GH200 上，aarch64 架构只是第一项检查。还要确认锁定版本的 Python、PyTorch 和 GPU3GPP 都能加载，再逐步扩大场景。本篇后面的性能表来自另一套参考服务器。

### 2.3 第一次运行，先检查小区和用户数量

把下面的代码保存为 `first_sls.py`，在 `simulators/sls` 中执行 `uv run python first_sls.py`。

```python
import aerial_sls as sls

experiment = sls.Simulation(
    scene=sls.Scene(num_tiers=0, num_ues_cell=2),
    channel=sls.Channel(model="UMa", backend="native"),
    runtime=sls.RuntimeContext(device="cpu"),
    phy=sls.Phy(bandwidth_mhz=20, subcarrier_spacing_khz=30),
    scheduler=sls.Scheduler(algorithm="greedy", allocation_size_rbs=4, num_threads=1),
    sim=sls.SimConfig(direction="dl", duplex="FDD", seed=7),
)
result = experiment.run(num_slots=5)
dl = result.downlink
assert dl is not None
print("UE bits:", tuple(dl.user_tbs.shape))
print("Cell bits:", tuple(dl.cell_tbs.shape))
print("Frame:", "".join(result.slot_types))
dl.summary()
```

预期可以看到 `user_tbs` 形状为 `(1, 6)`，`cell_tbs` 为 `(1, 3, 5)`，时隙序列为 `DDDDD`。第一个维度保留试验编号。一次公开调用运行一次试验，做多个随机落点时需要多次调用并自行汇总。5 个时隙只有 2.5 ms 的无线时间，主要用来确认环境和维度。

## 三、21 个小区如何从 7 个站点产生

### 3.1 布站、落点与实际接入

SLS 的默认六边形场景从中心站向外扩展。设外围环数为 $T$，则站点数和小区数为

$$
N_{\mathrm{site}}=1+3T(T+1),\qquad N_{\mathrm{cell}}=3N_{\mathrm{site}}.
$$

| `num_tiers` | 站点数 | 三扇区小区数 | `num_ues_cell=10` 时的 UE 总量 |
|---:|---:|---:|---:|
| 0 | 1 | 3 | 30 |
| 1 | 7 | 21 | 210 |
| 2 | 19 | 57 | 570 |

`num_tiers=0` 仍然有三个扇区。`num_ues_cell=10` 决定初始撒点规模，实际服务小区还要经过信道生成与接入选择。即使总量是 210，接入后也可能出现一个小区服务 6 个 UE、另一个小区服务 19 个 UE 的情况。这正是 [NVIDIA 入门 Notebook](https://docs.nvidia.com/aerial/sls/tutorials/walkthrough) 保存的一个例子。

有限拓扑最外侧缺少邻站，边缘 UE 容易获得过分乐观的 SINR。默认的 `wrap_around=True` 使用周期延拓，在计算站点到 UE 的链路时考虑最近的周期副本。如果实验本来就要研究校园边界外没有同频邻站的情形，可以关闭环绕，随后应说明边界条件。两种设置回答的研究问题不同。

### 3.2 12 × 8 的面板为什么是 64 个端口

默认基站面板为 `bs_ant=(12, 8)`，子阵为 `bs_subarray=(3, 1)`。每三个物理行合并为一个 TXRU 行，再计入双极化，调度器和接收机看到的有效端口数为

$$
N_{\mathrm{TX}}=(12/3)\times(8/1)\times2=64.
$$

UE 端的 `ue_ant=(1, 2)` 则对应 4 个接收端口。这里有三个不同的量，分别是面板位置数、有效射频端口数和空间层数。64 个发射端口不会自动产生 64 层数据。当前公开 CSI 配置的单用户最大秩支持 1 或 2，多用户同频复用时，各用户的层数才会叠加。

换成小型阵列时，还要核对反馈码本、子阵划分、端口数和调度算法是否相容。只改 `bs_ant` 这个参数，无法复现某款 4T4R O-RU 的辐射方向图或射频特性。具体定义见[场景与天线面板](https://docs.nvidia.com/aerial/sls/guide/scene)。

### 3.3 一次落点与每个时隙分别计算什么

仿真器把 3GPP TR 38.901 信道生成过程拆成几个阶段。几何阶段提供站点和 UE 的位置。`gen_drop()` 对应步骤 2 至 9，生成传播损耗、阴影衰落和射线簇等状态。后续时隙按配置演化信道系数，引入多普勒等影响。

对 UE $u$、小区 $c$、频率样点 $k$，接收端使用的信道矩阵为 $\mathbf H_u[c,k]\in\mathbb C^{N_{\mathrm{rx}}\times N_{\mathrm{tx}}}$。若把 210 个用户对 21 个小区的 3,264 个调度子载波全部保存在一块复数张量中，每个频点又有 $4\times64$ 个系数，单是这一份 `complex64` 数据就需要

$$
210\times21\times3264\times4\times64\times8
\approx 27.45\ \mathrm{GiB}.
$$

这还没有包括预编码器、干扰协方差和调度记录。正常运行时，SLS 逐批生成 UE 信道，接收机消费完一批再处理下一批。看到 `drop.H` 已释放时，不必马上判断信道生成失败。需要观察某个 UE 时，优先使用 `sim.plot_channel_slot(ue_id=0, slot=1)` 按需重建。只有明确需要整块数据时才考虑 `keep_channel=True`。

## 四、一个时隙内，调度、接收和反馈如何接起来

```mermaid
flowchart TD
    A["业务队列与待重传进程"] --> C["选择用户与频域资源"]
    B["最近可用的 CSI 报告"] --> C
    C --> D["MU 配对、预编码与 MCS"]
    D --> E["实际信道和同频干扰下的 MMSE-IRC"]
    E --> F["各层、各频点的接收后 SINR"]
    F --> G["EESM 与误块率曲线"]
    G --> H["抽样得到 ACK 或 NACK"]
    H --> I["更新 HARQ、业务缓存与 OLLA"]
    I --> A
    J["到期的 CSI-RS 或 SRS 测量"] --> B
```

调度器先看到的是已有报告。接收机随后面对的是当前时隙真实生成的信道，以及邻区已经做出的发射决定。调度时的预测与接收时的实际条件相差越大，选准 MCS 就越难。

### 4.1 两种调度器怎样分配同一片频谱

| 对比项 | `greedy` | `baseline` |
|---|---|---|
| 频域资源 | RAT 0，可分配不连续资源组 | RAT 1，按连续 PRB 放置 |
| 公共下行模式 | FDD、TDD | TDD |
| 信道信息 | 可选反馈源，TDD 可配置结合 SRS | CSI-RS 宽带 CQI 与 SRS 信道方向 |
| 比例公平历史 | 累计已调度的传输块大小 | 滑动窗口内成功交付的有效载荷 |
| 重传资源 | 保留原资源组位置、秩与 MCS | 允许移动频域位置，保留分配宽度、秩与 MCS |
| 多用户配对 | 逐组尝试加入候选 UE | 联合评估 RZF 和整组比例公平收益 |

对 `greedy`，可以把比例公平（PF）优先级写成

$$
M_u=\frac{\widehat{\mathrm{TBS}}_u}{\bar T_u^\alpha}.
$$

假设用户 A、B 的预测 TBS 分别为 12,000 和 8,000 bit，历史累计调度量分别为 120,000 和 40,000 bit。若 $\alpha=0$，A 的分数更高。若 $\alpha=1$，两人的分数变成 0.10 和 0.20，B 排到前面。

即便 B 排第一，它也未必占满这一组资源。尝试加入另一个用户时，调度器需要重新计算正则化迫零（RZF）预编码。新成员会改变所有成员分到的功率和互扰。只有矩阵条件、可用 MCS 和整组 PF 收益满足要求时，配对才成立。

两种算法对“过去服务了多少”也有不同记法。一个频繁收到 NACK 的 UE 可能已经消耗了大量调度资源，实际交付量却很少。直接比较两种调度器的最终平均吞吐量，会把资源连续性、反馈方式和历史统计的作用混在一起。第一次对照更适合在同一个调度器里只改 `pf_exponent`。详见[调度算法说明](https://docs.nvidia.com/aerial/sls/guide/scheduler)。

### 4.2 邻区干扰如何进入接收机

初始几何 SINR 按约定的发射协方差描述覆盖情况。实际传输时，谁被调度、哪些 PRB 发生重叠、波束朝向哪里，都会改变接收机看到的干扰。对显式建模的邻区发射，baseline 接收路径会考虑实际占用的 PRB；弱干扰仍可能使用聚合近似。

设预编码后的有效信道为 $\mathbf H$，干扰加噪声协方差为 $\mathbf R$。[MMSE-IRC 接收机](https://docs.nvidia.com/aerial/sls/guide/receiver)利用它们形成误差矩阵，并得到每条流的接收后 SINR。

$$
\mathbf E=(\mathbf I+\mathbf H^{\mathrm H}\mathbf R^{-1}\mathbf H)^{-1},
\qquad \gamma_i=\frac{1}{\operatorname{Re}(E_{ii})}-1.
$$

这一步保留了频率和空间层上的差异。接下来必须回答一个问题，几十个甚至几千个 SINR 样点，怎样对应一个传输块的成功概率？

## 五、把 9.1 dB 的例子算到底

### 5.1 从频域 SINR 到有效 SINR

SLS 使用指数有效信噪比映射（EESM）。把接收机输出的线性 SINR 样本记为 $\gamma_n$，候选 MCS 对应的校准参数为 $\beta_m$，则

$$
\gamma_{\mathrm{eff},m}=-\beta_m\ln\left(
\frac{1}{N}\sum_{n=1}^{N}\exp(-\gamma_n/\beta_m)
\right).
$$

信号质量低的资源项在指数和中占比更大。可以用一个简单的极限情况理解它。若所有 $\gamma_n$ 都相等，式子会原样返回这一数值。若保持平均值不变，增大频率间的差异，有效 SINR 就会下降。

两个细节会直接改变复算结果。第一，进入公式的 SINR 和 $\beta$ 均为线性值。第二，$\beta$ 随 MCS 与所用校准表而变。UMa 表使用 500 m 站间距、6° 机械下倾的场景校准。改成 200 m 后，SLS 仍使用这张 UMa 表，所以改变站间距时也要考虑校准条件的适用性。

### 5.2 为什么要查特定的一条曲线

当前[物理层抽象](https://docs.nvidia.com/aerial/sls/guide/phy)固定使用 TS 38.214 的 PDSCH MCS 表 2，并采用每 PRB 142 个数据 RE 的模型假设。选取 MCS 10，调制为 16-QAM，码率为 $658/1024$。16 个 PRB、单层时，量化前的信息量为

$$
N_{\mathrm{info}}=16\times142\times1\times4\times\frac{658}{1024}
=5839.75\ \mathrm{bit}.
$$

按传输块大小确定流程量化后，TBS 为 5,760 bit。加入 24 bit 传输块 CRC 后得到 5,784 bit，本例采用 BG1，只有一个码块。对应的查表条件如下。

| 字段 | 取值 |
|---|---:|
| MCS 表编号 | 2 |
| MCS 索引 | 10 |
| 空间层数 | 1 |
| LDPC 基图 | 1 |
| 分段后的码块大小 CBS | 5,784 bit |
| UMa EESM 参数 $\beta$ | 5.38736085356577 |

NVIDIA 公开的 [AWGN 曲线库](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/sls/src/aerial_sls/phy/tables/awgn_curves.json)保存了每个测量点的失败次数和总次数。[UMa 参数表](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/sls/src/aerial_sls/phy/tables/beta_uma.json)给出了各 MCS 的校准值。当前文件有 6,899 条测量曲线，运行时的单层、双层调度只用到其中一部分。文件里出现三层、四层记录，不能说明公开调度器已经支持相应的单用户秩。

**做下行研究时要特别说明曲线的来源。** NVIDIA 文档明确写明，这批 AWGN 数据由 cuPHY 的 PUSCH 链路测得，当前 PDSCH 仿真也复用了这批数据，尚未用独立的 PDSCH 链路完成相应测量和验证。SLS 在运行中读取预先生成的曲线。若论文的结论依赖下行接收机在某个绝对 SNR 上的误块率，还需要用目标下行链路校准。

### 5.3 从失败次数到误块概率

以 9.1 dB 为例，原始曲线记录了 1,024 次试验中的 31 次失败。SLS 先用 Jeffreys 先验的后验均值计算点估计。

$$
\widehat p_{\mathrm{CB}}=\frac{e+0.5}{n+1}
=\frac{31.5}{1025}\approx 3.073\%.
$$

如果相邻采样点因有限试验次数而出现 SNR 上升、误块率反而上升的波动，程序会用试验次数加权的 PAVA 算法合并违反单调性的相邻点。随后在 logit 概率域插值。低于曲线最低 SNR 时返回 1，高于最高点时保持最后一个重建概率。

对于包含 $C$ 个码块的传输块，SLS 使用码块错误独立、各码块错误概率相同的近似。

$$
p_{\mathrm{TB}}=1-(1-p_{\mathrm{CB}})^C.
$$

本例 $C=1$。如果一个传输块包含 10 个码块，即便每个码块只有 1% 的失败概率，整块失败概率也会达到约 9.56%。在获得这个概率后，接收模型再通过随机抽样产生一次 ACK 或 NACK。

### 5.4 独立复算，不需要安装 CUDA 或 PyTorch

把以下代码保存为 `eesm_demo.py`，使用 Python 3.10 或更高版本执行 `python3 eesm_demo.py`。为便于离线复核，代码内嵌了上述特定曲线的 12 个采样点。它们经 Jeffreys 修正后已经单调，因此这里只做检查；换成其他曲线时仍需执行完整的单调化过程。

```python
from bisect import bisect_right
from math import exp, log, log10

# UMa, MCS table 2, MCS 10, rank 1, BG1, CBS 5784
beta = 5.38736085356577
snr = [8.3, 8.4, 8.5, 8.6, 8.7, 8.8, 8.9, 9.0, 9.1, 9.2, 9.3, 9.4]
errors = [512, 512, 504, 480, 410, 277, 144, 55, 31, 36, 30, 0]
trials = [512, 512, 512, 512, 512, 512, 512, 512, 1024, 5120, 21504, 3072]
p = [(e + 0.5) / (n + 1) for e, n in zip(errors, trials, strict=True)]
assert all(a >= b for a, b in zip(p, p[1:]))  # 仅这条曲线可直接跳过单调化


def bler(db):
    if db < snr[0]:
        return 1.0
    if db >= snr[-1]:
        return p[-1]
    i = bisect_right(snr, db) - 1
    w = (db - snr[i]) / (snr[i+1] - snr[i])
    a, b = (log(v / (1-v)) for v in p[i:i+2])
    return 1 / (1 + exp(-((1-w)*a + w*b)))


def evaluate(delta):
    avg = 10 ** (9.1 / 10)
    samples = [avg*(1-delta)] * 8 + [avg*(1+delta)] * 8
    mean_exp = sum(exp(-x/beta) for x in samples) / len(samples)
    effective_db = 10 * log10(-beta * log(mean_exp))
    prob = bler(effective_db)
    return effective_db, prob, 5760 * (1-prob)


for i in range(9):
    delta = i * 0.05
    db, prob, bits = evaluate(delta)
    print(f"{delta:3.0%}  {db:.3f} dB  {prob:6.2%}  {bits:4.0f} bit")
```

令线性 SINR 均值为 $\mu=10^{9.1/10}\approx8.1283$。前 8 个 PRB 取 $\mu(1-\delta)$，后 8 个取 $\mu(1+\delta)$。下表为实际运行这段脚本得到的结果。最后一列按 $5760(1-p_{\mathrm{TB}})$ 计算，假定传输块满载，只看初传，尚未计入重传和调度开销。

| 线性 SINR 偏离均值的幅度 | 有效 SINR | 初传误块概率 | 每次初传期望交付量 |
|---:|---:|---:|---:|
| 0% | 9.100 dB | 3.07% | 5,583 bit |
| 5% | 9.092 dB | 3.42% | 5,563 bit |
| 10% | 9.067 dB | 4.69% | 5,490 bit |
| 15% | 9.026 dB | 7.86% | 5,307 bit |
| 20% | 8.969 dB | 14.87% | 4,904 bit |
| 25% | 8.895 dB | 29.26% | 4,075 bit |
| 30% | 8.805 dB | 52.76% | 2,721 bit |
| 35% | 8.698 dB | 80.44% | 1,127 bit |
| 40% | 8.574 dB | 95.48% | 260 bit |

```mermaid
xychart-beta
    title "固定 MCS 10 与平均 SINR 时的初传误块概率"
    x-axis "线性 SINR 偏离均值的幅度（%）" [0, 5, 10, 15, 20, 25, 30, 35, 40]
    y-axis "BLER（%）" 0 --> 100
    line [3.07, 3.42, 4.69, 7.86, 14.87, 29.26, 52.76, 80.44, 95.48]
```

如果给初传设置 10% 的 BLER 目标，15% 起伏时 MCS 10 仍满足要求，20% 起伏时就已经超过目标。调度器若能预见这种变化，就有机会选择更稳健的 MCS，或者避开干扰较强的频段。若报告过旧，调度决策可能建立在一个过于乐观的信道估计上。

这也解释了信道采样粒度为什么会影响系统级结论。假如把整个 16 PRB 资源组简化为一个信道样点，组内细节可能丢失。真实 GPU3GPP 粗粒度路径还会改变时延采样方式，误差方向需通过同一场景的多种粒度复核。

## 六、反馈、OLLA 和 HARQ 如何影响下一次调度

### 6.1 从 10% 的目标 BLER 推出 OLLA 步长

内环链路自适应（ILLA）使用调度时可见的 SINR 预测不同 MCS 对应的 BLER，再选出满足目标的最高 MCS。外环链路自适应（OLLA）利用实际初传结果纠正长期偏差。

[当前实现](https://docs.nvidia.com/aerial/sls/guide/la)按 UE 和同组用户数分别维护修正量。假设 NACK 下调 0.25 dB，目标误块率为 10%，为了让目标附近的平均修正接近零，ACK 的上调步长应为

$$
\Delta_{\mathrm{up}}=0.25\times\frac{0.1}{1-0.1}
\approx0.02778\ \mathrm{dB}.
$$

因此，在未触及最高 MCS 或修正边界时，9 次符合条件的初传 ACK 大致抵消 1 次初传 NACK。修正范围限制在 ±6 dB。当前时隙的调度已经完成，这次更新最早影响下一次决策。读取 `dl.scheduler.olla_offset` 时还要注意，内部保存的是线性乘数，换算到 dB 需使用 $10\log_{10}o$。

### 6.2 重传怎样改变频谱使用

| `Harq.mode` | 接收端的模型处理 | 适合观察的现象 |
|---|---|---|
| `off` | 关闭重传 | 隔离初传调度和链路自适应的影响 |
| `chase` | 对应位置的线性 SINR 跨次相加，保留原 MCS | 重复传输带来的合并收益和资源开销 |
| `ir` | 合并多轮样本，按降低后的有效频谱效率选择对应曲线 | 增量冗余在抽象模型下的效果 |

[HARQ 模型](https://docs.nvidia.com/aerial/sls/guide/harq)默认至少间隔 4 个完整时隙才允许同一传输块重试。以 `DDDSU` 为例，时隙 0 的初传若失败，时隙 4 虽然已满足最小间隔，但它是 U 时隙。下行最早要等到时隙 5 才有机会重传，还要看调度器能否分配资源。

该模型没有逐项模拟 K1、PUCCH 反馈资源和完整的 NR 时序过程。它适合研究重传对用户吞吐量和调度资源的影响。若要验证真实终端的 ACK/NACK 时序，需要另外采集协议与空口记录。

### 6.3 TDD 时隙里的反馈时刻

30 kHz SCS 下，一个时隙为 0.5 ms。对 `DDDSU`，若 CSI-RS 周期设为 10 ms、偏移 0，SRS 周期设为 5 ms、偏移 4，则前 21 个时隙中会出现如下事件。

| 时隙编号 | 类型 | 事件与影响 |
|---:|:---:|---|
| −1 | 初始化 | 为第一次调度准备报告，不占无线时隙，不计入公开反馈历史 |
| 0 | D | 先用初始化报告调度。接收后生成 CSI-RS 报告，供后续调度使用 |
| 3 | S | 整个时隙跳过 |
| 4 | U | 生成首份运行期 SRS 测量 |
| 5 | D | 调度器可以使用时隙 4 得到的 SRS |
| 9 | U | 本例 SRS 周期为 10 个时隙，此处没有新的探测 |
| 14 | U | 第二次 SRS 测量 |
| 20 | D | 产生下一份 CSI-RS 报告 |

对常见的 `DDDDDDSUUU`，索引 0 至 5 是 D，6 是 S，7 至 9 是 U。若照搬偏移 4，SRS 会落在 D 时隙。保持 5 ms 周期时，可以将偏移改为 9。这个偏移对 `DDDSU` 和 `DDDDDDSUUU` 都有效，适合比较两种帧结构。

官方[反馈模型](https://docs.nvidia.com/aerial/sls/guide/feedback)把 S 时隙整体当作保护间隔，不能配置其中的下行符号或上行探测符号。下行专用 TDD 场景中的 SRS 使用初始确定的上行功率与噪声加干扰估计，不模拟业务上行干扰的动态调度、SRS 碰撞，也不扣除 SRS 资源开销。缩短 SRS 周期得到的收益，需要再放回真实系统的开销条件下评估。

## 七、动手比较两种下行占比相同的 TDD 帧结构

以下实验沿用 NVIDIA [高级教程](https://docs.nvidia.com/aerial/sls/tutorials/baseline_scheduler)的 CSI-RS、SRS、baseline 调度与 Chase HARQ 组合，调整了测量周期和试验长度。我们要检验的假设是，**即使下行时隙数量完全相同，连续发送长度和重传等待时间仍会影响交付结果。**

### 7.1 把两种帧结构对齐到同一个周期

下表按 10 个时隙计数，两个方案的下行业务时间都是 3 ms。

| 帧结构 | 10 个时隙内的 D 位置 | S 位置 | U 位置 | 下行占比 |
|---|---|---|---|---:|
| `DDDSU` 重复两次 | 0、1、2、5、6、7 | 3、8 | 4、9 | 60% |
| `DDDDDDSUUU` | 0、1、2、3、4、5 | 6 | 7、8、9 | 60% |

只看最早重传机会就能发现差异。时隙 0 的初传若失败，最小等待为 4 个时隙。第一种配置最早可以在时隙 5 重试，第二种可以在时隙 4 重试。反过来，若初传发生在时隙 2，第一种配置可以在 6 重试，第二种配置需要等到 10。没有哪一种帧结构在所有初传位置上都更早。

把所有 D 位置依次当作一次初传，并假设一到合法时隙就能重试，可以算出一个与流量、信道和 GPU 都无关的下界。

```python
from statistics import mean

for pattern in ("DDDSUDDDSU", "DDDDDDSUUU"):
    waits = []
    for slot, kind in enumerate(pattern):
        if kind != "D":
            continue
        retry = slot + 4
        while pattern[retry % len(pattern)] != "D":
            retry += 1
        waits.append(retry - slot)
    print(pattern, waits, f"mean={0.5 * mean(waits):.3f} ms")
```

得到的最短等待时隙分别为 `[5, 4, 4, 5, 4, 4]` 和 `[4, 4, 8, 7, 6, 5]`，平均值分别为 **2.167 ms** 和 **2.833 ms**。这 0.667 ms 的差值来自帧结构和等权假设。实际 NACK 在各时隙的分布、调度冲突和资源可用性都会改变真实等待时间。

### 7.2 运行配对实验并保存结果

将以下脚本保存为 `tdd_compare.py`。默认先运行小场景，检查每个反馈时刻、TDD 占比和比特总量。加上 `--large` 后，脚本使用 CUDA、100 MHz、7 个站点、21 个小区、210 个 UE，以及 64 个基站端口和 4 个 UE 端口。两种配置共享同一组种子和反馈偏移。

```python
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import aerial_sls as sls


def build(large, pattern, slots, seed):
    scene = sls.Scene(
        num_tiers=int(large), num_ues_cell=10 if large else 3,
        isd=500.0, carrier_frequency_ghz=3.5, ue_speed_kmh=3.0,
        bs_ant=(12, 8) if large else (2, 2),
        bs_subarray=(3, 1) if large else (1, 1),
        ue_ant=(1, 2) if large else (1, 1), wrap_around=True,
    )
    channel = (sls.Channel(model="UMa", backend="gpu3gpp",
                           freq_granularity="prbg", rbs_per_prbg=16)
               if large else sls.Channel(model="UMa", backend="native"))
    feedback = (
        sls.Csi(type="csirs", cqi_granularity="wideband", max_rank=2,
                availability_rate_ms=10.0, offset_slots=0),
        sls.Csi(type="srs", max_rank=2, availability_rate_ms=5.0, offset_slots=9),
    )
    return sls.Simulation(
        scene=scene, channel=channel, csi=feedback,
        scheduler=sls.Scheduler(algorithm="baseline", allocation_size_rbs=16,
                                num_threads=0 if large else 1),
        phy=sls.Phy(bandwidth_mhz=100 if large else 20, subcarrier_spacing_khz=30,
                    receiver_num_threads=0 if large else 1),
        sim=sls.SimConfig(duplex="TDD", direction="dl", tdd_pattern=pattern,
                          seed=seed, num_slots=slots),
        harq=sls.Harq(mode="chase", max_retx=3, min_delay_slots=4),
        traffic=sls.Traffic(model="full_buffer"),
        runtime=sls.RuntimeContext(device="cuda" if large else "cpu"),
    )


def measure(model, slots, out):
    result = model.run()
    dl = result.downlink
    assert dl is not None and result.uplink is None
    assert sum(t == "D" for t in result.slot_types) == slots * 6 // 10
    history = result.feedback.occasion_slots
    assert tuple(history["srs"]) == tuple(range(9, slots, 10))
    assert tuple(history["csirs"]) == tuple(range(0, slots, 20))
    print(out.name, history)

    ue = dl.ue_throughput().detach().cpu().double().flatten() / 1e6
    cell = dl.cell_throughput().detach().cpu().double().flatten() / 1e6
    assert torch.isclose(ue.sum(), cell.sum(), rtol=1e-5, atol=1e-6)
    jain = (ue.sum()**2 / (ue.numel() * ue.square().sum())).item() \
           if ue.square().sum().item() else float("nan")
    q05, q50, q95 = [torch.quantile(ue, p).item() for p in (0.05, 0.5, 0.95)]
    for tag, ax in (("cdf", dl.plot_throughput_cdf()),
                    ("grid", dl.plot_scheduler_grid(slot=0, cell=0))):
        ax.figure.savefig(f"{out}-{tag}.png", dpi=160, bbox_inches="tight")
        plt.close(ax.figure)
    with open(f"{out}-ue.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["ue", "Mbps"])
        writer.writerows(enumerate(ue.tolist()))
    return [cell.mean().item(), q05, q50, q95, jain, dl.duty_cycle]


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--large", action="store_true")
    cli.add_argument("--slots", type=int, default=40)
    cli.add_argument("--seeds", type=int, nargs="+", default=[7])
    cli.add_argument("--out", type=Path, default=Path("tdd-output"))
    opts = cli.parse_args()
    if opts.slots < 20 or opts.slots % 20:
        cli.error("Use a positive multiple of 20 slots to align both report periods")
    opts.out.mkdir(parents=True, exist_ok=False)
    with (opts.out / "summary.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["seed", "pattern", "slots", "cell_mean_Mbps", "ue_p05_Mbps",
                    "ue_p50_Mbps", "ue_p95_Mbps", "jain", "dl_duty"])
        for seed in opts.seeds:
            for frame in ("DDDSU", "DDDDDDSUUU"):
                model = build(opts.large, frame, opts.slots, seed)
                row = measure(model, opts.slots, opts.out / f"{seed}-{frame}")
                w.writerow([seed, frame, opts.slots, *row])
                f.flush()
                del model
```

```bash
# 三小区、9 个 UE，检查两种模式的反馈历史和结果结构
uv run python tdd_compare.py --out tdd-small

# 需要兼容的 CUDA 环境。先用一个种子确认内存和耗时
uv run python tdd_compare.py --large --slots 40 --seeds 7 --out tdd-check

# 扩大时间窗口与独立落点。这里的三个种子仅用于演示
uv run python tdd_compare.py --large --slots 200 --seeds 7 17 27 --out tdd-study
```

输出目录包含 `summary.csv`、逐 UE 速率、吞吐量累积分布图和小区 0 在时隙 0 的频率与空间层分配图。脚本要求新的输出目录，防止不同试验混写。限制时隙数为 20 的倍数，是为了让本实验覆盖完整的反馈周期，SLS 本身可以运行其他长度。

脚本中有三项值得保留的检查。

1. **时间轴。** 在 40 个时隙内，两种模式都应有 24 个 D 时隙。CSI-RS 应在 0、20 生成，SRS 应在 9、19、29、39 生成。最后一次 SRS 的结果要到后续调度才能使用。
2. **比特总量。** 所有 UE 吞吐量之和应与所有小区吞吐量之和一致。若差距明显，先检查时间窗口、单位、无效时隙和是否重复累计重传。
3. **用户分布。** P5 是所有用户吞吐量的第 5 百分位，P50 是中位数。P5 能反映低速用户的体验，但这些 UE 可能因为深衰落、负载集中或调度机会少而变慢。若研究几何意义上的小区边缘，应按距离或初始几何 SINR 预先划分固定用户组。

脚本还计算 Jain 公平指数。设 $x_u$ 为同一时间窗口内第 $u$ 个 UE 的有效吞吐量，则

$$
J=\frac{(\sum_u x_u)^2}{N\sum_u x_u^2}.
$$

所有 UE 速率相等且非零时，$J=1$。所有人都没有收到数据时，分母为零，脚本会返回 `NaN`。解读公平性时应同时看小区均值和 P5，所有用户一起变慢也可能让公平指数升高。

不同随机种子之间，优先计算同一种子下两种帧结构的指标差，再汇总差值和不确定性。相同种子有利于对齐初始条件，但调度和重传路径分叉后，随机抽样顺序也可能改变。正式研究还应核对两组的 UE 落点、服务小区和初始几何指标，并增加独立落点数量。

### 7.3 一个值得单独做的扩展实验

继续保留原来的场景和帧结构，把 `traffic` 换成 `sls.Traffic(model="nfb", arrival_lambda=50.0, file_size_bytes=5120)`。此时每个 UE 按泊松过程到达文件，平均业务输入为 $50\times5120\times8=2.048$ Mbps。若一个小区实际关联了 10 个用户，平均输入为 20.48 Mbps。

这时应同时看已确认的有效载荷和完整文件完成情况。一个文件若只传完一半，已确认的部分会计入交付吞吐量，但这个文件还没有完成时延。只统计成功完成的文件，很容易在拥塞时忽略大量仍在队列中的慢用户。

[官方业务结果示例](https://docs.nvidia.com/aerial/sls/guide/results)给出了一个很直观的账目。在 100 ms 内，小区 0 到达 14.56 Mbit 数据，确认交付 3.01 Mbit，仍有 11.55 Mbit 未完成。此时仅报告 30.1 Mbps 的交付速率，会漏掉缓存持续增长这个更值得关注的现象。

## 八、怎么读懂官方的 671 Mbps

[NVIDIA 入门教程](https://docs.nvidia.com/aerial/sls/tutorials/walkthrough)保存了一次 7 站点、21 小区、210 UE 的运行输出。配置为 FDD 下行、100 MHz、30 kHz SCS、CSI-RS 反馈、Chase HARQ、满缓存业务，共 10 个时隙。

| 指标 | P5 | P50 | P95 | 平均值 |
|---|---:|---:|---:|---:|
| UE 吞吐量 | 2.46 Mbps | 43.00 Mbps | 218.46 Mbps | 67.10 Mbps |
| 小区吞吐量 | 358 Mbps | 630 Mbps | 1,237 Mbps | 671 Mbps |

先做一个总量校验。$210\times67.10=21\times671=14{,}091$ Mbps。以 5 ms 仿真时间计算，全网交付量约为 70.46 Mbit。这个等式能帮助发现把单小区均值、单用户均值或全网总和混为一谈的问题。

接下来再看分布。用户均值为 67.10 Mbps，中位数只有 43 Mbps，第 5 百分位更低至 2.46 Mbps。平均速率较高的网络完全可能同时存在一批体验很差的用户。若要评价一项新的 AI 调度策略，至少应该同时报告小区均值与 UE P5。

读这张表还有三项前提。

- **版本。** 教程注明保存结果采用早期 `cu3gppchan 0.1.3` 和当时的 200 m UMa 默认站间距。当前配置采用 `gpu3gppchan 0.1.7`、500 m 默认站间距。这些旧数字只能用来解释指标，不能作为新版环境的通过门限。
- **时间窗口。** 30 kHz 下，10 个时隙仅覆盖 5 ms，甚至比常用的 10 ms CSI-RS 周期还短。它足以演示接口，很难说明长期公平性、移动性或 OLLA 收敛情况。
- **默认参数。** 裸 Python 构造器默认使用理想 CSI，而仓库参考 `params.toml` 采用 CSI-RS。教程的单行简写与分块示例也可能采用不同的 HARQ 设置。不能仅凭两次打印出的平均吞吐量就把差额归因于某一个功能。

### TDD 吞吐量的分母

`dl.cell_throughput()` 返回覆盖完整仿真时间的小区吞吐量。`dl.cell_rate_per_active_slot()` 则用于查看每个下行活动时隙内的速率。公式写成

$$
R_{\mathrm{DL}}=\frac{\sum_{s\in D}B_s}{N_{\mathrm{all}}T_{\mathrm{slot}}}
=\frac{N_D}{N_{\mathrm{all}}}\,\bar R_{\mathrm{active}}.
$$

例如 100 个时隙里有 60 个 D 时隙，若这些时隙的平均速率为 1 Gbps，那么完整时间上的下行吞吐量就是 600 Mbps。这是一个算术例子。把 FDD 的 671 Mbps 直接乘以 0.6，并不能预测一次新的 TDD 仿真，因为反馈时刻和重传机会也同时发生了变化。

还应区分非下行时隙与下行零交付。`cell_tbs` 在非活动时隙用 `NaN` 表示不适用；活动时隙一个比特也没交付则为零。如果自行用 `nanmean` 求均值，就会跳过 U 和 S 时隙。需要完整时间口径时，要用累计成功比特除以全部时隙对应的时间。

## 九、算力和显存怎么估算

### 9.1 频域分辨率比想象中更重要

在 100 MHz、30 kHz SCS 下，载波网格可容纳 273 个 PRB。若调度器每 16 个 PRB 组成一个固定资源组，只保留 17 个完整组，共计 272 个调度 PRB，即 3,264 条子载波。与前一篇 LLS 中 3,276 条载波网格子载波相比，这里少了一个 PRB，原因是统计范围不同。

[官方扩展性测试](https://docs.nvidia.com/aerial/sls/performance/scaling)使用 21 小区、210 UE、64 个 BS 端口、4 个 UE 端口和 10 个 FDD 下行时隙。下表摘取同一组频域粒度扫描的测量值，每项使用三个独立进程运行结果的中位数。

| 信道频域采样 | 频率样点数 | 完整运行 | 每个活动时隙平均耗时 | 观测 GPU 显存峰值 |
|---|---:|---:|---:|---:|
| 子载波 | 3,264 | 30.33 s | 2.41 s | 72.25 GiB |
| PRB | 272 | 13.82 s | 0.82 s | 17.10 GiB |
| PRBG | 17 | 14.85 s | 0.93 s | 7.60 GiB |

这组测试中，子载波级采样的显存峰值约为 PRBG 的 9.5 倍。PRB 在这一组里反而比 PRBG 稍快，官方将其归因于该种子下后续调度和接收工作量的差异。性能测试还以 100 ms 周期采集显存，短时峰值有可能被漏掉。

[参考服务器](https://docs.nvidia.com/aerial/sls/performance/profiling)使用 96 GB 的 NVIDIA RTX PRO 6000 Blackwell Server Edition、双路 Xeon Gold 6336Y 和 540 GB 主机内存。该次性能测试的软件版本与当前安装要求也有差异。不能直接把上表的 7.60 GiB 当成其他平台的最低显存，更不能由此推断真实基站容量。

### 9.2 小区数量增加后，为什么不再按比例增长

同一份报告里还有一组独立的拓扑扫描，保持每小区初始 10 个 UE，使用 PRBG 信道粒度。

| 小区数 | UE 总量 | 完整运行时间 | 信道初始化时间 | GPU 显存峰值 |
|---:|---:|---:|---:|---:|
| 3 | 30 | 4.79 s | 1.50 s | 2.77 GiB |
| 21 | 210 | 14.88 s | 4.12 s | 7.60 GiB |
| 57 | 570 | 44.05 s | 16.06 s | 38.36 GiB |

从 21 个小区扩展到 57 个小区，用户数增加到约 2.71 倍，而小区与用户的候选链路组合从 $21\times210=4{,}410$ 增加到 $57\times570=32{,}490$，约为 7.37 倍。实际实现使用分批计算和干扰近似，显存不必严格按组合数增长，但这个计算能解释为何大场景比单纯增加小区数量昂贵得多。

另一个常见现象是 GPU 没有持续满载。调度时每加入一名用户都可能改变下一名候选人的收益，同一小区内部存在顺序依赖；多个小区则可以并行。自由线程 Python 有利于小区之间的调度并行，信道和接收机的张量计算更适合 GPU。遇到性能瓶颈，先分开测量初始化、调度、信道与接收阶段，再决定是否增加线程或改变采样精度。可参考 [CPU 与 GPU 分工](https://docs.nvidia.com/aerial/sls/performance/cpu-gpu)和[模型取舍](https://docs.nvidia.com/aerial/sls/performance/alternatives)。

## 十、如何把仿真结果用于 AI-RAN 实验平台

如果目标是评估一项新的调度算法或波束选择策略，建议把第一次实验拆成下面四组，每组只改变一类条件。

| 实验 | 固定项 | 改变量 | 重点观察 |
|---|---|---|---|
| 调度公平性 | 同一批落点、相同 CSI 和 HARQ | `greedy` 的 `pf_exponent` 取 0、0.5、1 | 小区平均吞吐量、UE P5、Jain 指数 |
| 反馈老化 | 同一帧结构、速度和阵列 | 选择与帧结构相容的 CSI-RS 或 SRS 更新周期 | 反馈历史、初传结果、重传资源和交付量 |
| 帧结构 | 下行占比、SRS 偏移和业务量 | `DDDSU` 与 `DDDDDDSUUU` | 重传等待、低速用户和文件完成时延 |
| 数值精度 | 射频与业务配置、调度算法 | PRBG、PRB、子载波采样 | 算法排名是否改变、内存和耗时 |

从仿真走向真实 4T4R O-RU 时，有三件事值得提前核对。

**先标定发射功率。** `Phy.tx_power_dbm` 表示天线增益之前、跨所有端口和可用子载波的整小区传导功率。假设某台设备的规格明确写着每路 24 dBm，四路等功率同时发射，功率和约为 $24+10\log_{10}4=30.02$ dBm。若规格写的是整机合计 24 dBm，就不能再加 6.02 dB。实际还要确认测量带宽、占空比与增益口径。

**再对齐可观测指标。** 对 DGX Spark 或 GH200 搭配 WNC R1220 的实验，可以按相同 MCS、PRB 数、层数和时间窗整理实测数据，先看初传 BLER、重传比例和有效载荷，再比较用户速率分布。不要拿系统级模型中的几何 SINR 直接替代 UE 报告的 CQI 或均衡后 SINR。跨层比较还需扣清协议开销，避免把应用层测速与物理层有效载荷混在一起。

**最后验证实时性。** 如果学习型策略依赖全网即时信道矩阵，需要先确认真实基站能否在调度截止时间之前获得这些信息。只使用现场可获得的 CSI、队列和调度历史再跑一次，对比两次收益，就能看出多少优势依赖理想观测。随后在目标平台测量推理、数据搬运和时隙处理延迟。O-RAN 前传接入、时钟同步和实时策略部署仍需在真实基站平台上单独完成。

## 结语

开头的两组资源有完全相同的平均 SINR。频域起伏从零增加到 30% 后，有效 SINR 只降低了约 0.295 dB，每次初传的期望交付比特数却从 5,583 降到了 2,721。接收机刚好工作在误块率曲线最陡的区间，平均值掩盖的那一点差别，足以改变一次调度的价值。

因此，在评价一个新的 AI-RAN 调度器时，可以先保留三张图。第一张是用户吞吐量 CDF，告诉我们收益落在了谁身上。第二张是频率与空间层分配图，解释资源如何重新分配。第三张是重传和缓存时间线，用来确认眼前的速率提升有没有把代价推迟到后续时隙。

当这三张图能够互相解释，再去看全网平均吞吐量，结论会更有说服力。

---

## 参考资料与复现入口

**复现说明**　文中的 EESM 脚本、最早重传时刻计算均已执行，且内嵌数据已与 NVIDIA 对应的曲线和参数表逐项核对。依赖 Aerial SLS 的脚本依据公开接口编写并完成语法检查，未在本文环境中执行完整的多小区仿真。

- [NVIDIA Aerial SLS 概览](https://docs.nvidia.com/aerial/sls/overview.html) · [源码目录](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/simulators/sls) · [快速安装](https://docs.nvidia.com/aerial/sls/quickstart)
- [参数与默认值](https://docs.nvidia.com/aerial/sls/parameters) · [Python 公共 API](https://docs.nvidia.com/aerial/sls/reference/public) · [结果字段定义](https://docs.nvidia.com/aerial/sls/reference/results)
- [多小区 FDD 教程](https://docs.nvidia.com/aerial/sls/tutorials/walkthrough) · [TDD、CSI-RS 与 SRS 教程](https://docs.nvidia.com/aerial/sls/tutorials/baseline_scheduler) · [业务到达与缓存](https://docs.nvidia.com/aerial/sls/guide/traffic)
- [物理层抽象原理](https://docs.nvidia.com/aerial/sls/guide/phy) · [EESM 实现](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/sls/src/aerial_sls/phy/eesm.py) · [曲线重建](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/sls/src/aerial_sls/phy/awgn_curves.py) · [传输块与码块计算](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/sls/src/aerial_sls/phy/segmentation.py)
-- [GPU 与 CPU 性能分解](https://docs.nvidia.com/aerial/sls/performance/profiling) · [多种规模的性能测试](https://docs.nvidia.com/aerial/sls/performance/scaling) · [仿真结果与绘图](https://docs.nvidia.com/aerial/sls/guide/results)
