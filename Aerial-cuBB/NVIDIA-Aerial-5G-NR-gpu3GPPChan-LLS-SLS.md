# 16 个 PRB 该分给谁？从一条多径信道到 21 个小区的 NVIDIA Aerial 仿真实战

**把 gpu3GPPChan、Aerial LLS 和 Aerial SLS 放进同一个 5G NR 研究问题**

2026 年 12 月 23 日 · Aerial CUDA-Accelerated RAN 26-3 文档背景 · 3GPP TR 38.901 · 100 MHz · 30 kHz SCS

基站还剩一组连续的 16 个 PRB。两个用户都有数据要发，暂时固定调制编码、层数和发射功率。如果只能选一个，调度器应该把这组资源给谁？

先看本文离线实验里的一对用户。两人的接收机都知道理想信道，每人都能用同样的 5.76 MHz 频谱。我们把每条子载波的接收质量折算成一个等效值，随后试着减少计算量。第一次只看频带中央，第二次把频带分成四段，各看一处，第三次保留全部 192 条子载波。

| 观察方式 | 用户 A 的有效 SINR | 用户 B 的有效 SINR | 选择 |
|---|---:|---:|---|
| 整组只看一个频点 | 6.221 dB | 12.166 dB | B |
| 每 4 个 PRB 看一个频点 | 9.174 dB | 8.663 dB | A |
| 逐子载波计算 | 9.074 dB | 8.705 dB | A |

按逐子载波结果和本文选定的误块率曲线，A 的初传失败概率约为 4.32%，B 约为 79.05%。同一个 5,760 bit 传输块，选 A 和选 B 的期望交付量相差 **4,304 bit**。若只存下第一行，事后再去调调度器权重，也很难找回那 191 个没观察到的频点。

这是从 16,384 对样本中挑出的一个明显反例。整组只看一个频点时，所有用户对平均损失约 **267 bit/次选择**。把采样加密到每 4 个 PRB 一次，平均损失降至 **9.58 bit**。这个落差值得追查。它来自传播模型、接收机、误块率映射，还是选择用户时用的规则？

为回答这个问题，我们会在三个尺度之间来回走。先从路径时延算出频率上的变化，再用逐比特链路看一次 CRC 为什么失败，接着打开 Aerial LLS 和 SLS 共同使用的三份数据表，最后把干扰、反馈、排队和重传逐项加回来。到文末还会回到 4T4R 实验室，说明哪些量可以从真实基站获得，哪些需要靠仿真保留。

> **数字怎么读**　开篇是本文运行的 NumPy 配对实验，使用完整 TDL-A 功率时延谱和 NVIDIA 公开的物理层抽象数据。它隔离了频率采样的影响，未运行完整基站或多小区调度器。文中另外区分了 NVIDIA 已发布的测量、对公开记录的复算和供读者在 SDK 中执行的实验。GPU、MEX、cuPHY 和 O-RU 的操作步骤未在本文环境中实机执行。

### 阅读目录

**从多径到频率采样**

- [01 三个工具在哪里交换数据](#map)
- [02 从迟到的反射波到频域网格](#cir)
- [03 选择 TDL、CDL 与视距成分](#tdl)
- [04 16 个 PRB 共用一个样点的误差](#tdlmath)
- [05 用 gpu3GPPChan 检查第一条信道](#probe)
- [06 4×4 MIMO 的空间秩与天线虚拟化](#mimo)
- [07 让两套 UMa 实现面对同一条链路](#uma)

**从导频到一次译码**

- [08 在 LLS 中追踪一块上行数据](#lls)
- [09 搭建 24 PRB 单层四收 PUSCH](#pusch)
- [10 从接收网格追到 CRC](#crc)
- [11 重算 600 次 PUSCH 试验](#bler)
- [12 多径下如何比较 MMSE、DFT 和 RKHS](#est)

**让链路测量进入系统模型**

- [13 三份表、五个字段与 15,288 种分配](#tables)
- [14 用 LLS 生成曲线并校准 TDL-A 和 UMa](#fit)
- [15 调度与接收如何产生每个频点的 SINR](#slot)
- [16 同样是 9.1 dB，误块率为何相差悬殊](#eesm)
- [17 配对实验，逐子载波重算 16,384 次用户选择](#bridge)

**从两个用户到多小区网络**

- [18 启动 SLS 并搭建 7 站 21 小区场景](#scene)
- [19 多小区中的活动链路与信道粒度](#cluster)
- [20 移动的终端和过期的 CSI](#motion)
- [21 OLLA、反馈时刻和 HARQ](#feedback)
- [22 搭建相同下行占比的 TDD 对照组](#tdd)
- [23 固定调度宽度，扫描信道分辨率](#network)
- [24 如何解读官方的 671 Mbps](#throughput)

**验证模型与移植接收机**

- [25 用共享状态与统计分布验证信道](#calibration)
- [26 GH200 信道性能与整网显存预算](#compute)
- [27 用 C++、MATLAB 和 Octave 留存信道](#archive)
- [28 把 LLS 的测试向量交给 cuPHY](#vectors)
- [29 替换 AI 估计器，再检验原有抽象](#ai)
- [30 切换到通感一体化时要保留什么](#isac)

**与真实基站对照**

- [31 从算法实验到 4T4R 基站](#lab)
- [32 用 SRS、调度和 CRC 记录追查异常](#debug)
- [33 最后，这组资源该分给谁](#end)
- [34 复现入口、源码和数据版本](#refs)

如果只想复算开篇，先读[曲线重建](#eesm)和[跨工具实验](#bridge)，再回到[时延谱](#tdlmath)核对物理假设。准备做项目时，建议从下一节开始，先把三个程序的输入输出分清。

<a id="map"></a>

## 01　三个工具在哪里交换数据

判断一组无线资源值多少，可以从传播、接收和调度三个角度入手。传播模型描述同一频带内各条子载波的信道。链路级接收机用比特验证误块率。系统级调度器在多名用户之间分配这组资源，并跟踪成功交付。

| 组件 | 它负责的计算 | 比较有用的观测量 |
|---|---|---|
| **gpu3GPPChan** | 建立传播状态，生成随时间变化的多径信道，也可对输入信号施加衰落和噪声 | 路径损耗、时延、CIR、CFR、经过信道的 IQ |
| **Aerial LLS** | 对具体链路执行物理层处理和验证 | 信道估计误差、均衡符号、错误比特、BLER、测试向量 |
| **Aerial SLS** | 在多小区中组合信道、反馈、调度、业务、接收与重传 | 每个 UE 和小区的吞吐量、调度历史、公平性、缓存 |

三者之间有明确的接口，也保留了各自的实现路径。按[官方架构说明](https://docs.nvidia.com/aerial/gpu3gppchan/architecture)，LLS 的常规 UMa 采样以及 TDL/CDL 基础计算使用原生 PyTorch。它在 UMa 对照验证、物理层抽象校准等选定流程中调用 `gpu3gppchan.StatisticalChannel`。看到 LLS 在 GPU 上运行，不能据此判断所有信道都由这个 CUDA 库生成。

SLS 则把 `gpu3gpp` 作为可选的信道后端。在当前公开的 [SLS 信道接口](https://docs.nvidia.com/aerial/sls/guide/channel)中，UMa 可以选择原生 PyTorch 或 GPU3GPP，UMi 需要 GPU3GPP。底层信道库还实现了 RMa 和 SMa，能否从上层直接选择，要看对应仿真器公开的参数。

[26-3 发布说明](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/release_notes/index.html)列出了 SLS 的 FDD/TDD 多小区下行、MU-MIMO、HARQ、OLLA、CSI-RS/SRS 反馈和 GPU 加速的 3GPP 信道模型。使用时有一条很重要的边界。

**当前公开的 `Simulation.run()` 支持 FDD 或 TDD 下行业务。** 虽然代码中已有上行和双向处理路径，公开入口仍会拒绝 `direction="ul"` 和 `direction="both"`。TDD 的 U 时隙可以承载 SRS 探测，但无法据此得到 PUSCH 用户面吞吐量。详见[仿真流程与方向限制](https://docs.nvidia.com/aerial/sls/guide/simulation)。

### 在哪里交换数据

同一个项目里有两条不同的计算路线。一条离线进行，目的是得到每个传输配置的误块概率模型。另一条在每次系统仿真时运行，用当时的信道和调度结果去查询模型。二者相遇的地方，是接收后信干噪比、编码配置和曲线表。

```mermaid
flowchart TD
    A["LLS 的 AWGN 编码与译码试验"] --> B["按码块配置保存失败数与试验数"]
    C["gpu3GPPChan 的 UMa 参考链路"] --> D["LLS 的衰落链路校准"]
    E["LLS 原生 TDL-A"] --> D
    B --> D
    D --> F["不同 MCS 的 EESM 参数"]
    G["多小区几何、阵列和时隙"] --> H["SLS 信道后端"]
    H --> I["调度、预编码、干扰与接收"]
    I --> J["接收后 SINR 与码块配置"]
    F --> K["SLS 预测传输块失败概率"]
    B --> K
    J --> K
    K --> L["反馈、重传与下一轮调度"]
    L --> I
```

图中左侧计算可以提前完成。系统仿真时，同一条分段后的码块曲线会被不同小区、不同用户乃至同一用户的不同分配反复读取。反过来，时隙里的某次失败不会自动回写曲线。若实际接收机已经换成新的算法，研究者需要决定是否重新生成、校准并独立验证这套映射。

### 先把实验条件写在同一张纸上

本文使用一个共同的频率坐标和几组有意分开的试验。共同坐标是 3.5 GHz 附近的 FR1 场景、100 MHz 载波、30 kHz 子载波间隔和 0.5 ms 时隙。某些官方小例子只激活一部分资源或采用其他规模，各节单独列明。下表尤其适合在交叉复现时核对。

| 试验 | 实际研究对象 | 保持不动的条件 | 交给下一步的证据 |
|---|---|---|---|
| 频率分组 | TDL-A 复信道 | 路径功率、时延扩展、同一批路径系数 | CFR 误差、相关性和取样索引 |
| 接收机检查 | 24 PRB 上行 PUSCH | 一层四收、相同载荷和噪声种子 | 逐块 CRC、错误比特和中间张量 |
| 物理层抽象 | MCS 表 2、单层 16 PRB 主例 | 数据 RE 预算、基图、码块大小 | AWGN 计数曲线及相应信道族的 β |
| 选择用户 | 一个资源组、两个候选 | 同一批信道、同一曲线、同一选择准则 | 换人次数、少交付的期望比特 |
| 多小区网络 | 7 站 21 小区为主场景 | 同一落点、帧结构、业务与反馈条件 | UE 速率分布、重传、资源占用和耗时 |
| 实验室对照 | 一台或多台 4T4R O-RU | 端口、发射功率、时钟及可观测的调度条件 | 按用户、分配、时间窗整理的实际统计 |

这里故意留下了两个不同的 PRB 数。24 PRB 有公开的逐次译码记录，便于检查错误从哪里来。16 PRB 恰好是一种系统调度粒度，便于观察一个用户选择如何翻转。二者之间应传递的是**按配置重新确定曲线的方法**。把 24 PRB 的某个 SNR 直接填进 16 PRB 的下行模型，会同时换掉编码长度、接收端和统计含义。

### 对每一个 dB 数字追问两件事

第一件事是量在哪里测。信号进入某根接收天线前的 SNR、合并后的 SINR、反馈报告中的量化质量和跨频率压缩的有效 SINR，虽然都可以写成 dB，却位于不同处理阶段。第二件事是量对什么求平均。线性功率平均、dB 平均、瞬时比值的平均、总信号功率与总噪声功率之比，只有在很受限的条件下才会一致。

举例来说，两个等权频点的线性 SINR 分别是 1 和 9。先平均再取对数得到 6.99 dB，先换成 dB 再平均得到 4.77 dB。前者对应算术平均，后者对应几何平均。译码器处理的却是可靠度差别很大的软比特。要把这两个频点折算成一个可查表的量，还要知道调制编码和误块曲线。

<a id="cir"></a>

## 02　从迟到的反射波到频域网格

### 同一组多径的两种表达

设发送端到接收端之间有多条传播路径，第 $\ell$ 条路径的复系数为 $a_\ell(t)$，时延为 $\tau_\ell$。在一个足够短的观察窗口内，信道冲激响应（CIR）可以写成

$$
h(t,\tau)=\sum_\ell a_\ell(t)\,\delta(\tau-\tau_\ell).
$$

把它沿时延轴做傅里叶变换，得到信道频率响应（CFR）。

$$
H(t,f)=\sum_\ell a_\ell(t)e^{-j2\pi f\tau_\ell}.
$$

这两行公式解释了频率选择性衰落。假设有两条等幅路径，相对时延为 100 ns，在某个频点恰好同相。频率移动 5 MHz 后，两条路径的相对相位改变 $\pi$，同相叠加变成相消。再移动 5 MHz，又回到同相。

对 30 kHz SCS 来说，16 个 PRB 占用 $16\times12\times30$ kHz，即 **5.76 MHz**。在这个例子里，一个资源组已经宽到足以同时包含强峰和深衰落。只在组中间采一个样点，很可能看不到其中一个。

这里的 100 ns 是两条等功率路径的**相对时延**，对应 RMS 时延扩展为 50 ns。后面 TDL-A 实验中的 100 ns 则是整个 TDL-A 功率时延谱的 RMS 时延扩展。二者不能直接互换。

### 放到 100 MHz NR 载波上

| 参数 | 本文使用的配置 | 对信道处理的影响 |
|---|---:|---|
| 子载波间隔 | 30 kHz | 正常 CP 下每时隙 0.5 ms |
| FFT 长度 | 4,096 | 对应 122.88 MS/s 的采样率 |
| 采样间隔 | 约 8.138 ns | 决定整采样点时延的量化粒度 |
| 载波资源网格 | 273 PRB，3,276 条子载波 | 占用带宽 98.28 MHz |
| 每组 16 PRB 且只保留完整组 | 17 组，272 PRB | 对应 SLS 例子中的 3,264 条调度子载波 |
| 每时隙 OFDM 符号数 | 14 | 可比较逐符号与逐时隙更新的差别 |

MIMO 场景还要保留天线维度。对一个频点，$\mathbf H$ 的行对应接收端口，列对应发射端口。若有效发射端口数为 64、接收端口数为 4，则每个频点有 256 个复数系数。把端口和空间层混为一谈，后续计算预编码矩阵时就会出错。

### 频域乘法什么时候不够用

当循环前缀足够、符号内信道变化可以忽略等条件成立时，单个频点可以近似写成

$$
\mathbf y_k=\mathbf H_k\mathbf x_k+\mathbf n_k.
$$

用它比较信道估计器、均衡器或多天线处理，计算很高效。若研究高速移动造成的符号内变化、载波间干扰（ICI）或跨符号泄漏（ISI），则要检查时域波形与信道处理链能否表示目标效应。[链路级指南](https://docs.nvidia.com/aerial/gpu3gppchan/user-guide/link-level-channels)明确指出，频域处理不建模 ICI 和 ISI。逐 OFDM 符号刷新 CFR 也无法自动补回符号内部的变化。

<a id="tdl"></a>

## 03　选择 TDL、CDL 与视距成分

### 同一个 A、B、C、D、E 字母，信息量并不相同

TDL（抽头延迟线）以多个时延抽头及相应功率描述多径，适合控制时延扩展、多普勒和链路条件。CDL（簇延迟线）进一步引入簇内射线、到达角、离开角、极化和阵列响应。若想研究基站垂直子阵、阵列方向图或不同入射方向对空间可分性的影响，CDL 更直接。

| 对比项 | TDL | CDL |
|---|---|---|
| 主要描述 | 路径时延与功率 | 路径簇、射线角度、极化及阵列几何 |
| 完整模型 | TR 38.901 A–E | TR 38.901 A–E |
| 直射分量 | 完整 D、E 含 LOS | D、E 含 LOS |
| 简化模型 | A10、A30、B100、C300、D10、D30 | 没有对应的简化模式开关 |
| 常用控制量 | 天线数、时延扩展、最大多普勒 | 面板尺寸、间距、极化、运动方向、角扩展 |
| 原生链路执行 | GPU | GPU |

对于“做一个 TDL-A、30 ns”的需求，必须说明采用完整还是简化功率时延谱。完整 TDL-A 有 23 条模型路径，简化 A30 为 12 个抽头。高层 Python 配置默认采用完整谱，直接使用原生 `tdlConfig_t` 时，历史默认值为简化谱。跨语言对照应显式写出 `use_simplified_pdp=False` 或 `useSimplifiedPdp=false`。

TDL-E 只提供完整谱。简化 D10/D30 的两端天线数各自限于 1、2、4、8。完整 TDL-D/E 和 CDL-D/E 可以设置 `k_factor_db`，A–C 与简化 TDL 不接受这一覆盖。更多组合限制见[功能覆盖表](https://docs.nvidia.com/aerial/gpu3gppchan/capabilities)。

### K 因子决定直射与散射怎样分配功率

这里的 K 因子定义为全信道 LOS 功率与全部漫散射功率之比。若总功率归一化，线性值 $K=10^{K_{\mathrm{dB}}/10}$，则

$$
P_{\mathrm{LOS}}=\frac{K}{1+K},\qquad
P_{\mathrm{diffuse}}=\frac{1}{1+K}.
$$

当 K 为 10 dB 时，直射分量约占总功率的 90.91%。若只计算第一条路径中直射与散射功率的比值，得到的是另一种口径。库在覆盖完整 D/E 的 K 因子时还会调节时延，以保持指定的 RMS 时延扩展。很大的正 K 可能增加时延缓存需求。

### 23 条路径为什么可能只看到 15 个时延位置

完整 TDL-A 的前几条归一化时延为 0、0.3819、0.4025、0.5868。按 30 ns 缩放，第二和第三条分别位于 11.457 ns 和 12.075 ns。两者相差 0.618 ns，远小于 122.88 MS/s 对应的 8.138 ns 采样间隔。

把全部 23 条路径四舍五入到最近的整采样点后，本例只留下 **15 个不同的采样位置**。这与[官方快速入门](https://docs.nvidia.com/aerial/gpu3gppchan/tutorials/quickstart)里单天线 TDL-A 的 MEX 示例给出的 CIR 元素数相符。看到 15 时，先检查路径量化和合并，不能据此断定自己误用了简化 A30。

若启用 `fractional_delays=True`，落在相同整数采样点附近的路径仍保留各自的连续时延。CFR 直接使用连续时延计算，相应的时域处理使用 33 点 Lanczos 插值和边界补零。复核 HDF5 数据时要读取 `firDelaySamples`，只拿四舍五入后的 `firNzIdx` 重建会丢掉相位信息。

<a id="tdlmath"></a>

## 04　16 个 PRB 共用一个样点的误差

以 100 MHz、30 kHz 子载波间隔的 Aerial SLS 下行网络为例，按 16 个 PRB 一组调度。若每组只保留一个信道样点，272 个调度 PRB 就只需 17 个频域样点。若细化到每条子载波，同样一段频谱需要 3,264 个样点。

两者的样点数相差 **192 倍**。省下的显存很好算，丢掉了多少传播细节却很难从吞吐量报表中看出来。

### 先定义什么叫误差

本文选取 [3GPP TR 38.901 V19.4.0 表 7.7.2-1](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/19.04.00_60/tr_138901v190400p.pdf)的完整 TDL-A 数据。设各路径零均值、互不相关，平均功率为 $p_\ell$，且功率和为 1。使用相对于第一条路径的连续超额时延，不叠加公共传播时延、噪声、接收机估计误差或额外的定时补偿。

两个相距 $\Delta f$ 的频点之间的复相关函数为

$$
\rho(\Delta f)=\mathbb E[H(f+\Delta f)H^*(f)]
=\sum_\ell p_\ell e^{-j2\pi\Delta f\tau_\ell}.
$$

取组内索引 $k_0=\lfloor N/2\rfloor$ 的子载波作为代表值，索引从 0 开始。16 PRB 对应 192 条子载波，因此选取索引 96。对整个组使用 $\widehat H_k=H_{k_0}$，把平均误差功率除以平均信道功率，可得

$$
\mathrm{NMSE}=
\frac{\sum_k\mathbb E|H_k-H_{k_0}|^2}
     {\sum_k\mathbb E|H_k|^2}
=\frac{1}{N}\sum_k\left[2-2\operatorname{Re}\rho((k-k_0)\Delta f_{\mathrm{SC}})\right].
$$

这里用复相关的**实部**。只看相关系数幅值会忽略相位旋转。例如两个频点仅相差一个固定的反相因子，相关幅度仍为 1，直接复制系数却会把正负方向弄反。

### 用 Python 标准库计算 15 组配置

将下列代码保存为 `tdl_resolution.py`，使用 Python 3.10 或更新版本执行 `python3 tdl_resolution.py`。三种时延扩展都采用完整 TDL-A，保持归一化时延谱形状不变。300 ns 这一行也使用 A 谱，便于单独考察时延扩展。

```python
from cmath import exp
from math import pi, log10

# TR 38.901 Table 7.7.2-1, full TDL-A
delay = [0, .3819, .4025, .5868, .4610, .5375, .6708, .5750, .7618,
         1.5375, 1.8978, 2.2242, 2.1718, 2.4942, 2.5119, 3.0582,
         4.0810, 4.4579, 4.5695, 4.7966, 5.0066, 5.3043, 9.6586]
db = [-13.4, 0, -2.2, -4, -6, -8.2, -9.9, -10.5, -7.5, -15.9, -6.6,
      -16.7, -12.4, -15.2, -10.8, -11.3, -12.7, -16.2, -18.3, -18.9,
      -16.6, -19.9, -29.7]
power = [10**(d/10) for d in db]
taps = [(t, p/sum(power)) for t, p in zip(delay, power, strict=True)]


def rho(offset_hz, ds_ns):
    return sum(p * exp(-2j*pi*offset_hz*t*ds_ns*1e-9) for t, p in taps)


def grouped_error(prbs, ds_ns, scs_hz=30000):
    count = 12 * prbs
    r = [rho((k-count//2)*scs_hz, ds_ns) for k in range(count)]
    mse = sum(2*(1-v.real) for v in r) / count
    return 10*log10(mse), abs(r[0])


if __name__ == "__main__":
    for ds in (30, 100, 300):
        for width in (1, 2, 4, 8, 16):
            err, edge = grouped_error(width, ds)
            print(f"{ds:3d} ns  {width:2d} PRB  {err:6.2f} dB  |rho_left|={edge:.4f}")
```

### 计算结果

下表单位为 dB。每个单元格给出整组复信道系数的 NMSE，越负越好。

| RMS 时延扩展 | 1 PRB | 2 PRB | 4 PRB | 8 PRB | 16 PRB |
|---:|---:|---:|---:|---:|---:|
| 30 ns | −31.58 | −25.61 | −19.65 | −13.79 | −8.36 |
| 100 ns | −21.16 | −15.29 | −9.71 | −5.12 | −2.21 |
| 300 ns | −11.92 | −6.82 | −3.29 | −0.91 | +2.04 |

```mermaid
xychart-beta
    title "完整 TDL-A，100 ns 时延扩展下的单点复制误差"
    x-axis "每组包含的 PRB 数" [1, 2, 4, 8, 16]
    y-axis "NMSE（dB）" -25 --> 0
    bar [-21.16, -15.29, -9.71, -5.12, -2.21]
```

如果把 −15 dB 当作一个**示例性的工程误差预算**，30 ns 一行可以先试 4 PRB，100 ns 一行可以先试 2 PRB，300 ns 一行即便 1 PRB 也达不到。此时可以尝试更密集的采样、频域插值，或者先补偿确定性的时延相位斜率，再重新测量。这一预算由研究者设定，不能当成 3GPP 的验收门限。

表中 +2.04 dB 表示近似误差功率已经大于原信道平均功率。复制一个相位严重失配的复数，有时比直接用零作为估计更差。这是当前误差定义允许的结果。

### 用 32,768 组独立随机信道交叉验证

下面的脚本保存为 `check_tdl.py`，与 `tdl_resolution.py` 放在同一目录。它为每条路径生成独立复高斯系数，并用样本协方差一次性计算所有频点的平均功率。这样可以复用同一批信道，避免为每种组宽重新生成数百万个复数输出。

```python
import numpy as np
from tdl_resolution import taps, grouped_error

rng = np.random.default_rng(20261223)
tau, power = np.asarray(taps).T
z = rng.standard_normal((32768, len(taps), 2))
a = (z[:, :, 0] + 1j*z[:, :, 1]) * np.sqrt(power / 2)
cov = a.T @ a.conj() / len(a)

for ds in (30, 100, 300):
    for width in (1, 2, 4, 8, 16):
        n = 12 * width
        f = (np.arange(n) - n//2) * 30000.0
        h = np.exp(-2j * np.pi * np.outer(f, tau * ds * 1e-9))
        d = h - h[n//2]
        def energy(x):
            return np.sum((x @ cov) * x.conj()).real
        observed = 10 * np.log10(energy(d) / energy(h))
        exact, _ = grouped_error(width, ds)
        print(ds, width, f"{observed:.3f}", f"{observed-exact:+.3f}")
```

使用 NumPy 2.3.5、固定种子 20261223 运行后，15 组结果与解析计算的最大绝对差小于 **0.02 dB**。以 100 ns 为例，1、4、16 PRB 的随机验证结果分别为 −21.138、−9.693、−2.207 dB。

这个实验验证的是给定功率时延谱和独立散射假设下的期望误差。换成按组平均、去相位斜率后平均、带插值的信道估计或实际 UMa 阵列信道，结果都会改变。SLS 的 GPU3GPP 粗粒度路径还可能使用不同的时延网格，不能把上表当作生产代码切换采样模式后的误差承诺。

<a id="probe"></a>

## 05　用 gpu3GPPChan 检查第一条信道

### 分清 SDK、源码和预编译包版本

SDK 发布号、Python 包版本和源码版本需要分开记录。本文对应 Aerial 26-3 的文档背景。撰写时，[PyPI 的发布文件](https://pypi.org/project/gpu3gppchan/0.1.7/)提供 `gpu3gppchan 0.1.7`，[SDK 主分支的 Python 构建文件](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/channels/gpu3GPPChan/python/setup.py)已经标为 `0.1.8`。看到源码中有新参数时，先检查已安装版本是否提供该接口。

| 运行环境 | 预编译包的主要要求 |
|---|---|
| Python | CPython 3.12–3.14，也提供自由线程 CPython 3.14 的独立 Wheel |
| Linux | x86_64 或 aarch64，glibc 2.34 或更新 |
| Windows | x86_64，需 Microsoft Visual C++ Redistributable |
| GPU 路径 | NVIDIA Ampere SM 8.0 或更新架构，驱动支持 CUDA 13 |
| 安装依赖 | 使用 Wheel 时由 pip 安装 CUDA 运行时依赖，随包提供 HDF5 和 yaml-cpp |

在 DGX Spark、GH200 或 x86 GPU 工作站上，建议先按下面的命令检查实际机器。安装演示选用 Linux 和 Python 3.12，使用独立虚拟环境，以免覆盖已部署的 LLS、SLS 或 cuBB 依赖。

```bash
uname -m
getconf GNU_LIBC_VERSION
nvidia-smi
python3.12 -m venv .venv-gpu3gpp
source .venv-gpu3gpp/bin/activate
python -m pip install --upgrade pip
python -m pip install "gpu3gppchan==0.1.7"
python -m pip check
```

导入成功后，再检查运行时能否看见 GPU 和后文要用的接口。

```python
import inspect
from importlib.metadata import version
import cupy as cp
from gpu3gppchan import FadingChannel, TdlChannelConfig

print("gpu3gppchan", version("gpu3gppchan"), "CuPy", cp.__version__)
print("CUDA devices", cp.cuda.runtime.getDeviceCount())
print(inspect.signature(TdlChannelConfig))
print("CFR getter:", hasattr(FadingChannel, "get_channel_frequency_response"))
```

如果使用已经提供 Aerial 容器的 SDK，也可以从源码构建。下面命令在容器内部执行。没有使用容器时，把第一行换成实际的组件路径，并按[安装文档](https://docs.nvidia.com/aerial/gpu3gppchan/installation)准备 CUDA Toolkit、编译器和 MathDx/cuFFTdx 等依赖。

```bash
cd /opt/nvidia/cuBB/simulators/channels/gpu3GPPChan
git rev-parse HEAD
bash tooling/install_deps.sh --check
python3 -m venv .venv-source
source .venv-source/bin/activate
python -m pip install -r tooling/requirements.txt
bash tooling/build.sh --python --cuda-archs native
python -m pip install -e python
python -c 'import gpu3gppchan as g; print(g.__version__, g.__file__)'
```

独立构建默认使用 Release 19 参数。为了复现历史 UMa/UMi 校准条件，可按对应流程使用 `--rel18`，或在 CMake 构建中选择 `TR38901_REL18_PARAMS=ON`。切换参数表不能证明库中所有模型和所有可选过程都符合某一个规范修订号。

### 用全 1 输入检查 TDL-A

先把接收机移开。发送一张全 1 频域网格，在单天线、无噪声、无额外频偏的条件下，$Y=HX$ 退化为 $Y=H$。这是很实用的一步检查，能够把接收信号的符号轴与 CFR 的符号轴直接对齐。

下面的 `probe_tdl.py` 面向[当前高层 API](https://docs.nvidia.com/aerial/gpu3gppchan/api-reference/python/wrappers)。若安装的 Wheel 缺少连续时延选项或 CFR 读取接口，使用上一节匹配文档的源码环境。

```python
import cupy as cp
import numpy as np
from gpu3gppchan import FadingChannel, TdlChannelConfig

cfg = TdlChannelConfig(
    delay_profile="A", delay_spread=100.0, max_doppler_shift=5.0,
    n_bs_ant=1, n_ue_ant=1, rand_seed=7,
    use_simplified_pdp=False, fractional_delays=True,
)
channel = FadingChannel(channel_config=cfg, n_sc=3276, n_fft=4096,
                        numerology=1, n_symbol_slot=14, disable_noise=True)
tx = cp.ones((1, 1, 1, 14, 3276), dtype=cp.complex64)
rx = channel.run(freq_in=tx, tti_idx=0, snr_db=20.0)
h = channel.get_channel_frequency_response(granularity="subcarrier")
assert rx.shape == tx.shape and h.shape == (1, 1, 14, 1, 1, 3276)
y = cp.asnumpy(rx)[0, 0, 0]
cfr = h[0, 0, :, 0, 0, :]
assert np.isfinite(y).all() and np.isfinite(cfr).all()
print("max |Y-H|:", np.max(np.abs(y-cfr)))
print("mean |H|^2:", np.mean(np.abs(cfr)**2))

# 只取 272 个 PRB，使所有实验组都完整
for prbs in (1, 2, 4, 8, 16):
    n = 12 * prbs
    groups = cfr[:, :3264].reshape(14, -1, n).astype(np.complex128)
    residual = groups - groups[:, :, n//2:n//2+1]
    ratio = np.sum(np.abs(residual)**2) / np.sum(np.abs(groups)**2)
    print(prbs, "PRB:", 10*np.log10(max(ratio, 1e-30)), "dB")
```

运行 `python probe_tdl.py` 后，先检查 `max |Y-H|`，再看最后五行。这里的 `snr_db` 是接口要求的参数，`disable_noise=True` 时不加噪声。全 1 网格用于探测频域传递函数，不能用来代表真实 PUSCH 载荷的时域峰均比。

一个时隙里的 14 个符号通常高度相关。就算得到 14 × 3,264 个复数，也没有获得同样数量的独立信道实现。若要对照第 04 节的理论均值，建议在多个独立种子上分别累计误差能量与信道能量，最后求两者之比，再转 dB。直接平均每次输出的 dB 值，会引入不同的统计权重。

### 接口返回值最容易混淆的三个地方

| 对象 | 高层接口的维度顺序 | 数据位置 |
|---|---|---|
| `freq_in` | 小区、UE、发射天线、OFDM 符号、子载波 | NumPy 或 CuPy |
| `FadingChannel.run()` 的结果 | 小区、UE、接收天线、OFDM 符号、子载波 | 与输入数组类型一致 |
| `get_channel_frequency_response()` | 小区、UE、符号、UE 天线、BS 天线、频率样点 | 主机端 NumPy `complex64` |

NumPy 输入会被复制到 GPU 处理，随后将结果传回主机。它不会把 TDL/CDL 切换为 CPU 实现。做大量模型训练或接收机仿真时，若每个时隙都将全量 CFR 读回主机，主机与设备间的传输可能成为主要成本。性能测试需把诊断数据导出与信道生成分开计时。

另一个细节是时间单位。`delay_spread` 使用纳秒，额外传播时延 `delay` 使用秒，`max_doppler_shift` 与 `cfo_hz` 使用 Hz。`tti_idx` 是非负时隙索引。高层封装依据 CP 和时隙位置计算有效 OFDM 符号的起始时间。`enable_swap_tx_rx=True` 可交换发射和接收角色，使用时要同时检查输入天线维度和信道矩阵约定。

<a id="mimo"></a>

## 06　4×4 MIMO 的空间秩与天线虚拟化

### 先理解阵列尺寸

高层 CDL 的 `bs_ant_size` 和 `ue_ant_size` 接受五维形式 $(M_g,N_g,M,N,P)$。前两项描述面板排列，接着是单面板行列数，最后是极化数。五项相乘得到对应的物理天线数量。

| 阵列配置 | 天线数量 | 用途示例 |
|---|---:|---|
| `(1, 1, 1, 1, 1)` | 1 | 单天线链路检查 |
| `(1, 1, 1, 2, 2)` | 4 | 双极化小阵列 |
| `(1, 1, 8, 4, 2)` | 64 | 多天线空间信道 |
| `(1, 1, 8, 8, 2)` | 128 | 更大规模面板的计算与内存研究 |

CDL 的每个簇使用 20 条射线。阵元间距按波长给出，极化角按度给出。运动方向 `v_direction=(90, 0)` 对应天顶角 90°、方位角 0°，即水平沿 +x 运动。速度所对应的最大多普勒由另一个字段控制。

### 用奇异值观察 4 × 4 空间信道

给四个发射端口配置四套独立单位功率输入会使总功率也变为四倍。下面的例子把每个端口的幅度设为 0.5，将每个资源元素上四端口功率之和固定为 1。要分析空间信道，直接读取完整 CFR，再对每个子载波的矩阵做奇异值分解。

```python
import numpy as np
from gpu3gppchan import CdlChannelConfig, FadingChannel

panel = (1, 1, 1, 2, 2)
cfg = CdlChannelConfig(
    delay_profile="C", delay_spread=100.0, rand_seed=11,
    bs_ant_size=panel, ue_ant_size=panel,
    n_ray=20, max_doppler_shift=30.0, fractional_delays=True,
)
model = FadingChannel(channel_config=cfg, disable_noise=True)
x = np.full((1, 1, 4, 14, 3276), 0.5, dtype=np.complex64)
y = model.run(freq_in=x, tti_idx=0, snr_db=20.0)
cfr = model.get_channel_frequency_response(granularity="subcarrier")
H = np.moveaxis(cfr[0, 0, 0], -1, 0)  # [频率, UE 接收端口, BS 发射端口]
assert H.shape == (3276, 4, 4)
pred = np.einsum("krt,tk->rk", H, x[0, 0, :, 0])
print("max |Y-HX|:", np.abs(y[0, 0, :, 0] - pred).max())
sv = np.linalg.svd(H.astype(np.complex128), compute_uv=False)
spread_db = 20*np.log10(np.maximum(sv[:, 0], 1e-15) /
                         np.maximum(sv[:, -1], 1e-15))
print("singular-value spread P10/P50/P90 (dB):",
      np.percentile(spread_db, [10, 50, 90]))
```

四个端口提供了一个 $4\times4$ 矩阵。若最小奇异值远小于最大奇异值，最弱空间方向上的接收条件会很差，直接复用四层可能给均衡器增加很大的噪声代价。真正可用的秩还取决于 SNR、干扰、预编码和接收算法。

这里的四个发射端口发送相同数值，只用来检查矩阵乘法。奇异值来自库导出的完整矩阵。仅靠四路相同的探测序列和接收信号，无法独立辨识四个发射端口的信道。

### 用天线虚拟化把 64 个物理阵元合成为 8 个端口

SDK 的 [天线虚拟化配置](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/channels/gpu3GPPChan/config/statistic_channel_config_antVirtual.yaml)提供了一个具体例子。基站物理阵列为 `[1,1,8,4,2]`，虚拟阵列为 `[1,1,2,2,2]`。按行列分组，每个虚拟端口对应 $4\times2=8$ 个物理阵元，两种极化分别保留。

把物理信道写成 $\mathbf H_{\mathrm{phys}}$，基站侧合成权重为 $\mathbf W_{\mathrm{BS}}$。只在基站端进行合成时，下行等效信道为 $\mathbf H_{\mathrm{port}}=\mathbf H_{\mathrm{phys}}\mathbf W_{\mathrm{BS}}$。若 UE 端也有合成，还要在左边乘接收合成矩阵的共轭转置。

示例配置使用 12° 局部电下倾、0° 方位角，`antenna_virtual_coe: -1` 表示按指向产生归一化权重。机械下倾决定面板安装方向，电下倾通过权重实现。同一角度如果在两个位置都施加一次，最终波束方向就可能偏离预期。

当前通信模型要求参与虚拟化的物理面板满足 $M_g=N_g=1$，每个虚拟端口最多合成 64 个物理阵元。单站 ISAC 暂不支持这条虚拟化路径。

<a id="uma"></a>

## 07　让两套 UMa 实现面对同一条链路

### 同一个 UMa 场景，两种实现如何认出彼此

从 TDL 走向城市宏站，首先改变的是随机对象。TDL 把功率时延谱给定了。UMa 需要先知道站高、距离、室内外状态、视距条件和天线方向，再生成路径损耗、时延扩展、角度与簇。对于接收机算法，最有价值的接口之一是把采样与求值分开。抽出一份状态后，可以在几个不同的频率网格、几个不同的时刻询问同一条信道。

下面的例子按 [LLS 原生 UMa 说明](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/lls/docs/UMa.md)编写。它需要 LLS 环境，可以先读懂形状，待后文完成安装后执行。我们直接检查完整网格和稀疏坐标的求值能否对齐。

```python
import torch
from aerial_lls.channel import UmaArray, UmaConfig, sample_uma, uma_frequency_response

cfg = UmaConfig(ue_xyz_m=(100.0, 0.0, 1.5), outdoor=True, los=None,
                ue_array=UmaArray(polarization_deg=(0.0, 90.0)),
                velocity_mps=(3.0/3.6, 0.0, 0.0))
state = sample_uma(cfg, seed=101, device="cpu", dtype=torch.float64)
f = torch.arange(-1638, 1638, dtype=torch.float64) * 30000
times = [0.0, 0.00025, 0.0005]

def response(freq):
    return uma_frequency_response(
        state, frequencies_hz=freq, times_seconds=times,
        remove_large_scale_gain=True)

full = response(f)
idx = torch.arange(96, 3264, 192)
thin = response(f[idx])
assert full.shape == (4, 2, 3276, 3)
assert thin.shape == (4, 2, 17, 3)
print((full[:, :, idx, :] - thin).abs().max().item())
```

这里的 17 个索引从网格第 0 条开始分组，前 3,264 条组成 17 组，最后 12 条不参与。若另一个程序从频域右端截去 6 条、左端截去 6 条，形状仍然是 17，中心频率却错开 180 kHz。保存索引比只存 `shape` 有用。比较时先检查频率单位和端点，再解释复数之间的微小数值差异。

这个例子还能设计三种强度不同的检验。

| 问题 | 共享什么 | 应该比较什么 |
|---|---|---|
| 一份状态能不能重复求值 | 同一份 `UmaRealization` | 同一时刻、同一频点的复数及最大偏差 |
| 两套合成实现是否一致 | 从参考生成器导出的链路、簇、射线、相位和扇区 | 同一物理状态合成的 CIR、CFR、端口顺序和功率 |
| 两套随机采样器是否生成同类场景 | 相同几何条件和配置，各自独立随机流 | LOS/NLOS 分组下的统计量、联合分布、尾部和置信区间 |

第二行可以从 `aerial_lls.channel.uma.reference` 中的 `realization_from_reference` 入手。轮包生成器与 Torch 生成器即便都写 `seed=101`，也可能抽到完全不同的簇。用不同的簇去做逐元素相减，测到的主要是两次衰落之间的差别。做第三行时恰好相反，反复重放一份状态无法告诉我们新采样器有没有把某类极端时延压缩掉。

[官方对照记录](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/lls/docs/UMa.md)给出了一个很有研究价值的边界。在固定几何的独立采样检查里，每个后端使用 16,384 次新 LOS 抽样，NLOS、室外到室内和室外混合条件各 4,096 次。92 项特征检查通过 91 项。留下的一项是 LOS 保留簇功率的标准差，两个数分别为 $6.69527\times10^{-5}$ 和 $6.00242\times10^{-5}$，相差约 11.543%，超过预设的 10%。标准差比值区间又包含 1。准确的结论是这项方差一致性尚未按原判据得到确认，单凭这个观察还找不到确定的公式缺陷。

如果课题是长期平均路径损耗，这一项的影响可能很小。如果课题直接使用被保留的弱簇做超分辨时延估计，就值得单独检查。把没有通过的统计量与最终研究指标对应起来，比只报一个总通过率更有用。

### 五个常见的接口误差

1. **时间单位。** 参考状态的 `DS` 用 ns，`delay_spread_seconds` 才是秒。簇时延与 `delta_tau` 本身以秒记录。把它们统一乘一次 $10^{-9}$，会把已经是秒的量再缩小十亿倍。
2. **绝对时间。** `times_seconds` 接受秒。要看连续 0.5 ms 的相位变化，使用上面的三个时刻。把它传成 `[0, 1, 2]` 表示相距一秒，移动相位会完全不同。
3. **互易与共轭。** 此处原生接口切到下行时对物理端口矩阵做转置，不额外取共轭。波束赋形器里出现的共轭属于另一项运算。先用一个已知复相位的单径检查两处处理，再引入多端口。
4. **功率参考。** 上面移除的是公共路径损耗和阴影衰落幅度，仍保留方向图和小尺度衰落。校准 SISO 参考链路时还会按相应定义移除报告的天线增益。任意把每个样本归一到单位功率，会削弱深衰落在曲线中的作用。
5. **空间连续性。** 在两个位置分别调用原生固定几何采样器，得到的是两次落点。要模拟穿过街角的 UE，应使用能保持相关状态的移动信道过程。否则，位置只变了一厘米，阴影衰落和簇也可能全部重抽。

保存状态还要注意参考版本。官方说明中有两个容易被高精度选项掩盖的细节。LOS 距离相位保留了参考实现的单精度舍入行为，GPU 路径在加直射分量之前决定散射簇的删减与最强两簇。若 CPU 路径顺序不同，增大输出张量的浮点精度并不能消除两种处理顺序造成的差异。

<a id="lls"></a>

## 08　在 LLS 中追踪一块上行数据

在 NVIDIA 公布的一组 PUSCH 仿真中，信噪比从 3.00 dB 提高到 3.25 dB，50 个传输块里，CRC 失败的数量从 39 个降到了 8 个。再提高 0.25 dB，50 个块全部译码成功。

有意思的是，把这 50 组试验按随机种子一一对齐，能看到曲线上的每个点是怎么来的。以种子 8 为例，三个信噪比下的错误比特数依次为 **28、1、0**。在中间那个点，9,480 个有效载荷比特只错了一个，接收机仍然判定整块失败。

如果你正在改进一个上行信道估计器，这样的样本值得单独拿出来看。究竟是哪一步把误差留到了译码器？换一个估计器，能否救回这些只差一两个比特的块？最终又怎样让 cuPHY 对同一份接收数据做一次可核对的计算？

Aerial LLS（Link-Level Simulator）是 NVIDIA 面向 5G NR 物理层的链路级仿真器。[Aerial 26-3 发布说明](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/release_notes/index.html)把它列为 5GModel 向 GPU 加速 PyTorch 迁移的成果，支持 CUDA Graph，为 PUSCH 和 SRS 增加了 RKHS 与 DFT 信道估计方法，并集成机器学习信道估计和波束赋形参考模型。

从一次上行传输看，LLS 的价值在于同时保留了发送端的已知信息、接收机实际看到的信号，以及接收机对它的估计。实验室里拿到一份带噪的 IQ 数据时，通常很难知道每个资源元素上的真实信道。仿真中可以保留无噪声参考，再按处理阶段核对偏差。

```mermaid
flowchart TD
    A["UE 载荷与 PUSCH 分配"] --> B["编码、调制与资源映射"]
    B --> C["信道与噪声"]
    C --> D["接收网格"]
    D --> E["DM-RS 信道估计"]
    D --> F["数据均衡与软解调"]
    E --> F
    F --> G["速率恢复与 LDPC 译码"]
    G --> H["传输块与 CRC"]
    A -.-> I["与发送比特比对"]
    H --> I
```

这条链路可以回答三类问题。它们用到的处理模块有重叠，判断成功的依据却各不相同。

| 想回答的问题 | 入口 | 应当保留的证据 |
|---|---|---|
| 在同一分配和载荷下，发射端生成的网格与 MATLAB 一致吗？ | `runRegression --mode compliance` | 比较对象、参考版本、误差和判定阈值 |
| 换一个信道估计器后，接收机少错了多少块？ | `Scenario.run()`、`run_perfsim` 或回归的 `performance` 模式 | 信道条件、尝试数、错误数、统计区间和接收机配置 |
| 另一套实现能否对相同输入给出预期结果？ | `runRegression --mode gentv` 或单用例生成器 | 配置、输入、参考输出，以及下游程序的比对报告 |

举个例子，即使 MATLAB 与 LLS 的发射网格完全一致，接收机仍可能在低信噪比下译码失败。反过来，一次译码成功也不能证明导频映射在所有配置下都正确。这个区分决定了后面该运行哪一个命令。

### 先认清支持范围

官方把直接生成测试向量的用例分为 11 类。下行包括 SSB/PBCH、PDCCH、PDSCH 和 CSI-RS，上行包括 PRACH、PUCCH、PUSCH 和 SRS。另有 DLMIX、ULMIX 用于同一时隙内的组合分配，BFW 用于波束赋形权重计算。DM-RS 随相应信道出现，BFW 本身也不单独发射无线波形。

要特别留意[功能支持表](https://docs.nvidia.com/aerial/lls/capabilities)。本文查阅的版本中，LLS 与 cuPHY 在 PUSCH/PDSCH 上支持 Type 1 DM-RS，暂不支持 Type 2 DM-RS 和 PT-RS，另有下行 PRS 尚未支持。手册介绍某项标准机制、Python 能构造某个字段、某条执行路径接受这组配置，分别代表不同层次的支持。

<a id="pusch"></a>

## 09　搭建 24 PRB 单层四收 PUSCH

### 从 SDK 源码安装

26-3 已加入 Wheel 支持，但截至本文撰写时，[PyPI 上的 aerial-lls](https://pypi.org/project/aerial-lls/) 仍仅有 `0.0.0a0` 占位包。[官方安装页](https://docs.nvidia.com/aerial/lls/installation)推荐从 SDK 源码安装。核对过的 [pyproject.toml](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/lls/pyproject.toml) 声明组件版本为 `0.1.0`，要求 Python 3.12，并固定了 Torch 2.11.0、NumPy 2.2.6 和 h5py 3.16.0。SDK 发布号与 Python 包版本号要分别记录。

以下以 Linux 和 Bash 为例，先安装 Git、Git LFS 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。已经有 SDK 源码的读者直接进入仓库根目录，跳过克隆步骤。

```bash
git clone --recurse-submodules https://github.com/NVIDIA/aerial-cuda-accelerated-ran.git
cd aerial-cuda-accelerated-ran
```

默认分支会更新。复现已有项目时应使用项目记录的提交。以下命令从 SDK 根目录运行，本节及后续 LLS 命令默认以 `simulators/lls` 为工作目录。

```bash
git rev-parse HEAD
cd simulators/lls
uv python install 3.12
uv sync --locked --extra dev --python 3.12
source .venv/bin/activate

which python
python -c 'import aerial_lls as a, torch; print(a.__version__, a.__file__, torch.__version__, torch.cuda.is_available())'
python -m aerial_lls.test.runRegression --help
python -m aerial_lls.test.run_perfsim --help
```

最后一项 CUDA 检测如果返回 `False`，仍可以继续下面的 CPU 实验。只做基础链路仿真和本例的测试向量生成，无须启动完整 gNB，也无须 MATLAB 许可证。需要独立发射端对照时再准备 MATLAB 环境。

### 搭建单层、四接收天线的 PUSCH

我们沿用[官方 PHY 教程](https://docs.nvidia.com/aerial/lls/tutorials/simulation)的无线配置，随后只改变 SNR 和随机种子。这个例子看上去很像常用的 100 MHz、30 kHz SCS 实验平台，但有一个关键细节，UE 只获分配 24 个 PRB。

| 参数 | 本例取值 | 如何理解 |
|---|---|---|
| 子载波间隔与时隙 | 30 kHz，正常 CP，14 个 OFDM 符号 | `numerology=1`，每时隙 0.5 ms |
| 载波网格与 FFT | 273 PRB，FFT 4096 | 3,276 条网格子载波，FFT 点数另计 |
| PUSCH 分配 | PRB 0 至 23 | 288 条子载波，频域跨度 8.64 MHz |
| UE 与基站 | UE 单天线、单层，基站 4 根接收天线 | 同一数据层有 4 路接收观测 |
| 调制编码 | 本例 MCS 索引 10，对应 16-QAM | 复现时要同时保留 MCS 表 |
| 信道 | AWGN，初始 SNR 为 20 dB | 先隔离噪声对接收机的影响 |
| 数值设置 | CPU、exact、FP64、Threefry | 与公开 BLER 实验的设置一致 |

将下面的代码保存为 `pusch_lab.py`。`RadioUnit`、`Du` 和 `Gnb` 在这里描述仿真实体及其归属关系，运行时不会向物理 O-RU 发送 eCPRI 报文。

```python
from dataclasses import replace

import aerial_lls as lls
import torch

torch.set_num_threads(1)
cell = lls.Cell(id="cell-0", numerology=1, physical_cell_id=0, grid_size_rb=273)
ru = lls.RadioUnit(id="ru-0", antennas=4, cell_ids=(cell.id,))
ue = lls.Ue(id="ue-0", antennas=1)
gnb = lls.Gnb(id="gnb-0", antennas=4, cells=(cell,))
du = lls.Du(id="du-0", gnb_id=gnb.id, cell_ids=(cell.id,), radio_unit_ids=(ru.id,))
grant = lls.Pusch(allocation_id="pusch-0", radio_unit_id=ru.id,
                  rnti=1, prb=range(24), mcs=10)
radio = lls.AwgnRadioLink(ue_id=ue.id, cell_id=cell.id, snr_db=20.0, seed=0)
base = lls.Scenario(carrier=lls.Carrier(), channels=(grant,), gnb=gnb, du=du,
                    radio_units=(ru,), ues=(ue,), radio_links=(radio,))


def receive(snr_db, seed):
    link = replace(radio, seed=seed, snr_db=float(snr_db))
    job = replace(base, radio_links=(link,))
    run = job.run(device="cpu", fidelity="exact", precision="fp64",
                  noise_backend="threefry")
    if run.pusch is None:
        raise RuntimeError("Missing PUSCH output")
    return run


if __name__ == "__main__":
    base.to_yaml("pusch-base.yaml")
    for snr in (20, 2):
        result = receive(snr, 0)
        p = result.pusch
        print(snr, tuple(result.grid_rx.shape), p.tb_bits.numel(),
              p.bit_errors.item(), p.block_error.item())
        for view in result.analysis[0].tensors:
            if view.name.endswith(("channel_estimate.estimate", "equalizer.symbols")):
                print(view.name, tuple(view.tensor.shape))
```

执行 `python pusch_lab.py`。脚本保存的 `pusch-base.yaml` 记录初始配置，后面的 `replace` 调用为每次试验创建新的配置。也可以用 `lls.Scenario.from_yaml("pusch-base.yaml")` 读回它。每次试验实际采用的 SNR 和种子还需要单独记录。

[Python API](https://docs.nvidia.com/aerial/lls/experiment-api) 有两处容易踩坑。直接运行 `Scenario.run()` 默认选择 `cuda:0`，本文显式指定 CPU。当前非目录用例的直接 PUSCH 路径只接受 AWGN，若想研究 TDL 或 CDL，应使用受支持的目录用例或 `ScenarioSpec` 工作流。仅把 `AwgnRadioLink` 换成另一个类，通常过不了配置检查。

<a id="crc"></a>

## 10　从接收网格追到 CRC

### 为什么只有 24 个 PRB，接收张量却有 3,276 行

这条链路返回的 `grid_rx` 形状为 `(3276, 14, 4)`。三个轴依次是整幅载波网格上的子载波、OFDM 符号和接收天线。把第 0 根天线的前 400 条子载波画出来，索引 0 到 287 落在分配范围内，288 到 399 则能看到分配外的噪声。若把整个网格都当作用户数据计算平均功率，结果会被大量空闲资源影响。

再看符号维度。本例采用从零开始的编号。符号 2 上的偶数子载波承载 DM-RS，奇数子载波保留。其余 13 个符号都用于数据。于是可以逐项核算资源元素（RE）数量。

| 用途 | 数量 |
|---|---:|
| 分配范围内的全部 RE | 288 × 14 = 4,032 |
| DM-RS 导频 | 144 |
| 同一符号内的保留 RE | 144 |
| 数据 RE | 288 × 13 = 3,744 |
| 单层 16-QAM 数据位置可承载的调制比特 | 3,744 × 4 = 14,976 |
| 本例译码后的传输块有效载荷 | 9,480 bit |

最后两行回答的是不同问题。调制比特数说明资源映射能装下多少编码后的比特。传输块大小还受 MCS、目标码率和 NR 的 TBS 确定过程影响。四根接收天线各自观测这同一层数据，不能再把 9,480 乘以 4。

### 信道估计与均衡在哪一步起作用

用 $k$ 表示子载波，$l$ 表示 OFDM 符号，$r$ 表示接收天线。这个单层例子可以写成

$$
y_r[k,l] = h_r[k,l] x[k,l] + n_r[k,l].
$$

DM-RS 位置上的发送符号已知。以最简单的单端口观测为例，接收机可以用 $y_r/x_{\mathrm{DMRS}}$ 获得带噪的信道估计，再利用邻近导频的信息得到数据位置上的估计。多端口时还需要先完成相应的端口分离。[信道估计手册](https://docs.nvidia.com/aerial/lls/processing/channel-estimation)解释了导频观测与统计估计的关系。

本例的 `result.receiver.channel_estimate.estimate` 形状是 `(4, 1, 3276)`，轴顺序为接收天线、层、子载波。均衡器把四路观测合成一层，`result.receiver.equalizer.symbols` 的形状变为 `(3276, 13, 1)`。要计算有效数据上的误差，应截取分配内的 288 条子载波，并让发送网格跳过符号 2。直接把两块完整张量相减，连比较的坐标都没有对齐。

### 20 dB 和 2 dB 的差异

下表取自 NVIDIA [单次链路实验](https://docs.nvidia.com/aerial/lls/tutorials/simulation)，两次运行都使用种子 0，保持有效载荷、发送网格与信道矩阵相同。

| 输入 SNR | 信道估计 NMSE | 天线 0 原始 EVM | 均衡后第 0 层 EVM | 错误比特 | CRC |
|---:|---:|---:|---:|---:|---|
| 20 dB | −32.10 dB | 9.95% | 5.12% | 0 | 通过 |
| 2 dB | −14.15 dB | 79.05% | 39.39% | 662 | 失败 |

这张表可以做两次交叉检查。

第一，输入 SNR 降低 18 dB，噪声幅度应放大 $10^{18/20}\approx7.94$ 倍。天线 0 的原始 EVM 从 9.95% 变成 79.05%，两者之比约为 7.94。这里的 EVM 以该天线的无噪声接收信号为参考，符合控制变量的预期。

第二，20 dB 时均衡后的 EVM 约为单天线原始 EVM 的一半。若四根天线上的信号等幅、噪声独立且信道完全已知，理想相干合并能带来 $10\log_{10}4\approx6.02$ dB 的信噪比收益，误差幅度约减半。这个数量级有助于理解结果。实际均衡后 EVM 用发送星座作参考，包含信道估计等误差，不能直接将两列 EVM 的比值当成实测的阵列增益。

还要注意，仿真器的输入 SNR、导频上的信噪比、均衡后 SINR 和基站日志中的测量值可能采用不同的参考位置与归一化方式。[功率与噪声](https://docs.nvidia.com/aerial/lls/processing/power-noise)和[均衡](https://docs.nvidia.com/aerial/lls/processing/equalization)两节给出了相应的定义。

<a id="bler"></a>

## 11　重算 600 次 PUSCH 试验

一次成功或失败只能说明一个传输块的命运。要描述接收机在某个 SNR 上的表现，需要累计相同配置下的试验。这里以传输块 CRC 为判据，同时保留错误比特数。

$$
\widehat{\mathrm{BLER}}=\frac{N_{\mathrm{CRC\ fail}}}{N_{\mathrm{TB}}},\qquad
\widehat{\mathrm{BER}}=\frac{\sum_i e_i}{\sum_i K_i}.
$$

其中 $e_i$ 是第 $i$ 个块的错误有效载荷比特数，$K_i$ 是该块的有效载荷长度。实际接收机能读到 CRC，仿真还知道当初发了哪些比特，因此可以直接计算 BER。

### 先读取官方原始数据

NVIDIA 的 [BLER 教程](https://docs.nvidia.com/aerial/lls/bler)提供了[完整的逐次试验 JSON](https://docs.nvidia.com/aerial/lls/_fern-files/aerial-lls.docs.buildwithfern.com/42ad6a00532951d32751905d0737262763d760de46fc5f5edfe4701dcc9cdb36/assets/bler-tutorial-measurements.json)。共 12 个 SNR 点，每点固定 50 次试验，没有提前停止。各点重复使用 0 至 49 号种子，让同一行种子对应的载荷和噪声抽样可配对。原记录采用单线程 CPU、FP64、Threefry。下表按逐次记录汇总，区间采用逐点的双侧 95% Wilson 得分区间。

| SNR（dB） | 失败块 / 总块 | BLER | 错误比特合计 | 95% Wilson 区间 |
|---:|---:|---:|---:|---:|
| 0.00 | 50/50 | 100% | 69,497 | 92.9% – 100.0% |
| 1.00 | 50/50 | 100% | 57,511 | 92.9% – 100.0% |
| 2.00 | 50/50 | 100% | 36,857 | 92.9% – 100.0% |
| 2.50 | 50/50 | 100% | 15,997 | 92.9% – 100.0% |
| 2.75 | 49/50 | 98% | 5,153 | 89.5% – 99.6% |
| 3.00 | 39/50 | 78% | 705 | 64.8% – 87.2% |
| 3.25 | 8/50 | 16% | 22 | 8.3% – 28.5% |
| 3.50 | 0/50 | 0% | 0 | 0.0% – 7.1% |
| 3.75 | 0/50 | 0% | 0 | 0.0% – 7.1% |
| 4.00 | 0/50 | 0% | 0 | 0.0% – 7.1% |
| 5.00 | 0/50 | 0% | 0 | 0.0% – 7.1% |
| 6.00 | 0/50 | 0% | 0 | 0.0% – 7.1% |

从 0 到 2.5 dB，BLER 一直是 100%，错误比特总数却从 69,497 降到了 15,997。如果只看误块率，这段变化完全不可见。改进接收机时，在高误块区同时保留 BER、均衡后 EVM 或软信息分布，就能判断算法有没有在接近可译码区域。

在 3.25 dB，50 个块共有 474,000 个有效载荷比特，只错了 22 个，BER 约为 **0.00464%**。这 22 个错误分散在 8 个块中，BLER 仍有 **16%**。因此用一个很低的平均 BER 推断重传压力很小，可能得到错误结论。

### 对齐种子，比只看两条曲线多走一步

把 3.00 dB 和 3.25 dB 的结果按种子配对，可以得到下面的转移表。

| 3.00 dB 的结果 | 3.25 dB 通过 | 3.25 dB 失败 | 合计 |
|---|---:|---:|---:|
| 通过 | 11 | 0 | 11 |
| 失败 | 31 | 8 | 39 |
| 合计 | 42 | 8 | 50 |

**有 31 个块被更高的 SNR 救回。** 仍然失败的种子是 `1、2、8、18、28、35、43、47`，其中种子 8、18、35、43 各只错了 1 bit。可以先用这四组样本定位译码临界点，再用另一批未参与调参的种子评价新算法。只挑这四个块来报告性能会高估收益。

### 用一个脚本复算公开记录，或重新运行链路

把上面的 JSON 下载到工作目录，命名为 `bler-tutorial-measurements.json`。下面的脚本保存为 `bler_study.py`。读取公开数据时仅需 Python 标准库。加上 `--simulate` 后，脚本会调用前面的 `pusch_lab.py` 重新执行 600 次译码。两个模式各自输出 CSV，便于逐行比较。

```python
import csv
import json
import math
import sys
from collections import Counter
from pathlib import Path

points = (0, 1, 2, 2.5, 2.75, 3, 3.25, 3.5, 3.75, 4, 5, 6)


def samples(simulate):
    if simulate:
        from pusch_lab import receive
        for snr in points:
            for seed in range(50):
                p = receive(snr, seed).pusch
                yield snr, seed, int(p.block_error.item()), int(p.bit_errors.item())
    else:
        raw = json.loads(Path("bler-tutorial-measurements.json").read_text())
        for row in raw["measurements"]:
            for t in row["trials"]:
                yield row["snr_db"], t["seed"], t["block_error"], t["bit_errors"]


def wilson(k, n):
    z = 1.959963984540054
    p = k / n
    den = n + z*z
    mid = (k + z*z/2) / den
    half = z * math.sqrt(k*(1-p) + z*z/4) / den
    return (0.0 if k == 0 else mid-half, 1.0 if k == n else mid+half)


if __name__ == "__main__":
    simulate = "--simulate" in sys.argv
    prefix = "local" if simulate else "reference"
    data = {snr: {} for snr in points}
    for snr, seed, bad, errors in samples(simulate):
        assert seed not in data[snr] and bad in (0, 1)
        data[snr][seed] = (bad, errors)

    with open(prefix + "-trials.csv", "w", newline="") as detail, \
         open(prefix + "-bler.csv", "w", newline="") as summary:
        rows, stats = csv.writer(detail), csv.writer(summary)
        rows.writerow(["snr_db", "seed", "block_error", "bit_errors"])
        stats.writerow(["snr_db", "failed", "n", "bit_errors", "bler", "lo", "hi"])
        for snr, group in data.items():
            assert set(group) == set(range(50))
            for seed, pair in sorted(group.items()):
                rows.writerow([snr, seed, *pair])
            k = sum(b for b, e in group.values())
            errors = sum(e for b, e in group.values())
            n = len(group)
            stats.writerow([snr, k, n, errors, k/n, *wilson(k, n)])
            print(f"{snr:4.2f} dB  {k:2d}/{n}  BLER={k/n:.1%}  bits={errors}")

    pairs = Counter((data[3][i][0], data[3.25][i][0]) for i in range(50))
    print("CRC transitions (0=pass, 1=fail):", pairs)
    print("Failed seeds at 3.25 dB:", sorted(i for i, v in data[3.25].items() if v[0]))
```

```bash
# 读取公开记录，生成 reference-trials.csv 和 reference-bler.csv
python bler_study.py

# 可选。安装 LLS 后重新仿真，生成 local-trials.csv 和 local-bler.csv
python bler_study.py --simulate
```

要画出带误差棒的曲线，可以在已安装 Matplotlib 的环境中执行以下代码。横坐标使用真实的浮点 SNR 值，避免把 0.25 dB 和 1 dB 的步进画成等距。

```python
import csv
import matplotlib.pyplot as plt

with open("reference-bler.csv", newline="") as f:
    rows = list(csv.DictReader(f))

x, y, lo, hi = ([float(r[key]) for r in rows]
                for key in ("snr_db", "bler", "lo", "hi"))
err = [[v-a for v, a in zip(y, lo)], [b-v for v, b in zip(y, hi)]]
fig, ax = plt.subplots(figsize=(7.5, 4.2), layout="constrained")
ax.axvspan(3, 3.5, color="#efad39", alpha=0.16)
ax.errorbar(x, y, yerr=err, fmt="o-", capsize=3, color="#126782")
ax.set(xlabel="Input SNR (dB)", ylabel="Transport-block error rate",
       title="PUSCH | 24 PRB | 1 layer, 4 RX | 50 trials per point",
       ylim=(-0.04, 1.04))
ax.grid(alpha=0.22)
fig.savefig("pusch-bler.svg")
```

### 50 次零失败意味着什么

在 3.50 dB 的 50 次试验里，观测到的 BLER 为 0，双侧 95% Wilson 区间的上端仍约为 7.1%。这组数据能帮我们定位转折区域，却不足以证明该点满足 1% 的误块率要求。

如果预先选定一个 SNR 点，假设块之间独立、失败概率恒定，且沿用这个双侧 Wilson 区间，那么零次失败时的上端为 $z^2/(n+z^2)$，其中 $z\approx1.96$。要让上端低于 1%，至少需要 **381 次零失败试验**。这个数字只适用于上述统计口径。连续衰落、多次查看结果后再决定停止、从多个 SNR 点里挑最好的点，都会影响证据的解释。

实际操作时，可以先对 3.25 至 3.50 dB 之间加密采样，再用一批独立种子验证选定的工作点。多个 SNR 点共享种子也意味着它们之间存在配对关系，不能将五个不同 SNR 上的零失败合并成某一个点的 250 次试验。

<a id="est"></a>

## 12　多径下如何比较 MMSE、DFT 和 RKHS

前面的实验故意把信道做得简单。进入多径环境后，接收机还要判断频域起伏有多少来自真实传播、有多少来自噪声。估计器对这个问题的处理方式，会直接影响均衡。

- **MMSE** 利用信道和噪声的统计信息分配观测权重。统计假设与实际信道的匹配程度会影响结果。
- **DFT** 类方法可以把频域导频观测变换到时延域，按有效信道抽头的位置做筛选，再重建频域响应。选择过窄的时延范围容易丢掉实际路径。
- **RKHS** 指再生核希尔伯特空间。直观地说，核函数描述不同位置的信道取值如何关联，估计器利用这种关联从带噪的导频重建信道。
- **已知信道** 作为诊断对照。它帮助研究者观察去掉信道估计误差后还能改善多少，实际接收机并不拥有这个输入。

### 用具体用例读懂“所需 SNR”

[官方接收机性能报告](https://docs.nvidia.com/aerial/lls/test-vectors/performance)中，Group 3 对四接收链 PUSCH 进行测试。下面只取两个单层用例的 MCS 24 列，比较满足该报告传输块错误率（TBER）判据时的输入 SNR。数值越低，表示达到这一判据所需的输入信噪比越低。

| 用例 | 信道 | MMSE | DFT | RKHS | 已知信道 |
|---|---|---:|---:|---:|---:|
| TC7913 | TDLB100-400-Low | 26.25 dB | 26.50 dB | 26.50 dB | 20.50 dB |
| TC7914 | TDLC300-100-Low | 20.75 dB | 18.75 dB | 20.00 dB | 18.50 dB |

在 TC7914 上，DFT 比 MMSE 少需要 2.00 dB，距离已知信道的结果仅有 0.25 dB。换到 TC7913，三种实际估计器只差 0.25 dB，最好的一个与已知信道仍相差 5.75 dB。前一个用例适合检查算法切换能否带来收益，后一个用例更值得深入检查信道跟踪、导频时间间隔和估计误差。仅凭这张表还不能断定哪一种原因占主导。

这里的判据也与上一节的 BLER 扫描不同。报告在所列 SNR 和低 0.25 dB 的位置各运行 5 帧，要求前者 TBER 小于 0.3，后者大于或等于 0.3。0.25 dB 正好是一次搜索步长。因此不应把一个步长的差异直接宣传为稳定增益，更不应拿 MCS 24 的结果去解释上面 MCS 10 的绝对门限。

### 选对接收机性能测试组

| `run_perfsim` 测试组 | 主要对象 | 使用场景 |
|---|---|---|
| Group 1 | gNB 接收机规范用例 | 按指定标准版本、帧计划和指标检查接收性能 |
| Group 2 | 64TR 大规模 MIMO 的 PDSCH、PUSCH | 比较 SRS 更新周期、信道知识和多用户接收结果 |
| Group 3 | 4TR PUSCH | 观察信道估计误差、均衡后 SINR 和不同 MCS 下的性能 |
| Group 4 | 1TR、AWGN、PUSCH | 研究不同波形和 MCS 的误块率门限 |

最初的示例有 4 根接收天线。Group 4 同样包含 AWGN，但接收分支数不同，不能把它当作相同实验的批量运行版本。

下面先预览 TC7913 的信道估计误差测试计划。具备兼容 CUDA 环境后，去掉最后的 `--dry-run` 即可真正执行。这里将帧数设成 2，用于观察接收机中间量，不会复现上一张表的双点门限判定。

```bash
mkdir -p results
python -m aerial_lls.test.run_perfsim \
  --test-group 3 --case 7913 --campaign estimation-error \
  --frames 2 --workers 1 --device cuda:0 \
  --backend graph --require-graph \
  --output results/tc7913-estimation.log --dry-run
```

若只想检查完整测试套件选了哪些任务，可以运行下面的预览命令。

```bash
python -m aerial_lls.test.run_perfsim --level 2 --device cpu --dry-run
```

这里的 CPU 仅用于列计划。实际运行完整 `--level` 套件需要 CUDA 和 `fast / fp32 / torch / graph` 组合。`run_perfsim --level 2` 选择 Group 1 和 Group 4 的指定任务，而 `runRegression --level 2 --mode gentv` 选择测试向量的日常用例清单。两者的数字相同，工作量与含义都不同。

### GPU 加速该测什么

CUDA Graph 可以减少重复提交相似计算时的开销。对于固定配置、多次执行的仿真任务，可以先预热，再统计单位时间内完成的有效传输块数。若要比较 CPU 与 GPU，至少要写清是否计入首次建图、主机与设备之间的数据拷贝、文件写入和结果同步。

还需固定数值策略。直接从 CPU 的 FP64、Threefry 切到 GPU 的 FP32、Torch 噪声，设备、精度和随机数来源都变了。此时适合比较统计表现，逐个种子出现不同结果并不意外。若目标是评估 DGX Spark 或 GH200 上的实时 cuPHY 处理能力，则要在目标平台准备时隙负载，测量实际执行时间和超时情况。LLS 在一秒里完成了多少次离线试验，无法直接换算成基站能承载多少个小区。

<a id="tables"></a>

## 13　三份表、五个字段与 15,288 种分配

从上一组 PUSCH 试验，可以为某个接收机画出一条 BLER 曲线。把它交给系统仿真器前还有两个问题。不同分配需要哪条曲线？频率选择性衰落下，曲线横轴该填哪个数？

NVIDIA 在 LLS 目录中提供了[两步物理层抽象工作流](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/lls/docs/phy_abstraction_workflow.md)。第一步 `generate` 建立加性白高斯噪声下的码块参考。第二步 `calibrate` 在指定衰落场景中测量并拟合压缩频域 SINR 所需的参数。只有第二步里的特定场景用到物理 UMa 生成器。这种分工让我们可以直接检查传递的文件。

### 打开两端的目录

| 文件 | 记录的内容 | 用来回答的问题 |
|---|---|---|
| `awgn_curves.json` | 按五字段键组织的 SNR 序列、失败次数、试验次数和来源配置 | 给定等效信号质量，这种码块有多大概率译码失败？ |
| `beta_tdl_a.json` | TDL-A 参考条件与每个 MCS 对应的正线性 β | 如何把有频率起伏的信号质量映射回 AWGN 坐标？ |
| `beta_uma.json` | 500 m 站间距、6° 机械下倾的 UMa 参考及相应 β | 换用当前 UMa 传播假设时，如何完成同类映射？ |

这三份表分别放在 [LLS 数据目录](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/simulators/lls/src/aerial_lls/data/phy_abstraction) 与 [SLS 表目录](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/simulators/sls/src/aerial_sls/phy/tables)。对本文核对的仓库快照，将同名文件解析成 JSON 对象再比较，三对内容均相等。原始文本存在数字格式等差异，例如整数写成带小数点的数。功能核对应先比较结构、单位、键和值。保留原始文件还有利于回溯数据来源。

这里有一个容易忽略的细节。两边带着同一套历史测量数据，不代表当前 Python 代码刚刚用另一套接收机重新测过。原表的来源、算法和验证条件仍要按记录解释。对某个开发版本执行一次 `generate`，得到的也是那次配置的结果，不能据此推断它与历史记录逐比特一致。

### 用一个键寻找一条曲线

假设有一个任务写着“表 2、MCS 10、一层、16 PRB”。SLS 先用每个 PRB 的数据 RE 数、调制阶数、目标码率和层数计算有效信息量，量化为传输块大小 TBS，再加上必要的 CRC 并做 LDPC 分段。最终查表使用五个字段。

| 顺序 | 字段 | 为什么需要它 |
|---:|---|---|
| 1 | `mcs_table` | 相同的 MCS 数字在不同表中可代表不同调制编码 |
| 2 | `mcs` | 决定本次使用的调制阶数、码率及配套 β |
| 3 | `layers` | 发送层数影响传输块大小与对应测量条件 |
| 4 | `base_graph` | 基图决定分段和提升相关参数 |
| 5 | `cbs` | 指填充比特加入之前的分段码块大小，不能填整个 TB 长度 |

PRB 数影响计算过程，但最后没有作为第六个键。举个容易验证的例子，在 142 RE 预算下，表 2 的 MCS 10、单层、43 PRB 得到 15,624 bit 的传输块，切成两个码块。233 PRB 得到 86,040 bit，切成 11 个码块。两次计算如下。

$$
(15624+24)/2+24=7848,\qquad
(86040+24)/11+24=7848.
$$

两次的查询键都是 `(2, 10, 1, 1, 7848)`。假设给出的单码块错误概率恰好都是 1%，使用系统模型中的独立码块近似，两个码块的整块失败概率是 1.99%，11 个则达到 10.47%。**复用一条码块曲线，不等于复用一个传输块出错概率。** 若把 TB BLER 缓存在五字段键下面，第二次请求就可能直接读到错误的结果。

这是验证自己的加速实现时相当好用的一对输入。先断言码块曲线索引相同，再断言传输块错误概率不同。它同时检查了查表层和重组层，又不需要任何 CUDA 设备。

### 把 142、144 和 156 放进同一套计算

三个数字的来历各不相同。142 是本文核对的 SLS 物理层抽象预算。144 来自原生 SISO 校准例子，分配 13 个符号并拿出一个完整 DM-RS 符号，留下 $12\times12$ 个数据 RE。156 来自前面 14 个符号的 24 PRB 教程，扣掉一个符号后是 $13\times12$。下面只改变数据预算，统一采用表 2、MCS 10、单层，调用 [SLS 的传输块大小与分段实现](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/sls/src/aerial_sls/phy/segmentation.py)计算。

| 每 PRB 数据 RE | 分配 | TBS（bit） | 码块数 | 每块 CBS（bit） | 每块填充位数 |
|---:|---:|---:|---:|---:|---:|
| 142 | 16 PRB | 5,760 | 1 | 5,784 | 552 |
| 144 | 16 PRB | 5,888 | 1 | 5,912 | 424 |
| 156 | 16 PRB | 6,400 | 1 | 6,424 | 600 |
| 142 | 24 PRB | 8,712 | 2 | 4,392 | 184 |
| 144 | 24 PRB | 8,968 | 2 | 4,520 | 56 |
| 156 | 24 PRB | 9,480 | 2 | 4,776 | 152 |
| 142 | 32 PRB | 11,784 | 2 | 5,928 | 408 |
| 144 | 32 PRB | 11,784 | 2 | 5,928 | 408 |

16 PRB 一组，每个 PRB 只多两个 RE，TBS 跨过了一个量化边界，查表键随之改变。32 PRB 一组，两个预算恰好落在同一量化结果上，但可用的编码比特数仍相差 $32\times2\times4=256$。如果只比较键，一种潜在的速率匹配差异就看不见了。更新测量库时还要保留代表性分配及相应的速率匹配长度。

### 6,899 条记录中，哪些真的会被查到

对 MCS 0 至 27、分配宽度 1 至 273、秩 1 或 2 一一枚举，共有 $28\times273\times2=15288$ 种组合。本文逐项计算键后，与随包表的键集合做差，得到下表。后两行为改变预算后的独立推演，SLS 默认值保持不变。

| 数据 RE 预算 | 不同的五字段键 | 6,899 条记录中缺失的所需键 | 找不到键的调度组合 |
|---:|---:|---:|---:|
| 142 | 4,807 | 0 | 0 |
| 144 | 4,794 | 815 | 846 |
| 156 | 4,681 | 901 | 1,210 |

这里的缺失数按全库计算。如果只拿 144 所需集合去对比 142 所需集合，还会发现 880 个新增键。两者相差 65，说明随包数据里确实存在一部分默认运行时未用到、切换预算又可能被命中的记录。全库中有 3,116 条单层、2,672 条双层、558 条三层和 553 条四层记录。总条数大于所需条数，依然可能缺关键配置。

配套的 `audit_tables.py` 和 `coverage_nr.py` 支持从可信任的本地 SDK 目录只读复查。脚本直接加载该版本的纯 Python 分段文件，不需要安装完整 SLS。将两份脚本放在同一目录，在该目录执行下列命令，把第二个参数换成实际仓库根目录。

```bash
python3 audit_tables.py /path/to/aerial-cuda-accelerated-ran
```

先比较各文档，再检查曲线键唯一性、参考配置覆盖及两个 β 表的索引与正值。若本地版本的两份文档不再相同，脚本会停止并指出文件名。遇到这种情况应分别记录两个版本及差异，不能简单用一端覆盖另一端。对齐了数量，还要在目标 SLS 加载器上检查支持范围并跑小场景。

<a id="fit"></a>

## 14　用 LLS 生成曲线并校准 TDL-A 和 UMa

### 先在 CPU 上确认一条曲线的身份

在 SDK 的 `simulators/lls` 工作目录下，使用已经同步的 LLS 环境。给每次试验分配一个新目录，避免把原始表和试验表混在一起。这里选的是开篇 16 PRB 那一条键，粗看 8 至 10 dB 区间。它用来验证命令与键的生成，不承担重新拟合整套模型的任务。

```bash
RUN_DIR="$(mktemp -d "$PWD/phy-study.XXXXXX")"
echo "$RUN_DIR"
.venv/bin/python -m aerial_lls.phy_abstraction.workflow generate \
  --device cpu --mcs 10 --prbs 16 --layers 1 \
  --data-re-per-prb 142 --snr=8:10:0.25 \
  --max-trials 256 --target-errors 32 --seed 2312 \
  --output "$RUN_DIR/awgn_curves.json"

.venv/bin/python - "$RUN_DIR/awgn_curves.json" <<'PY'
import json, sys
row, = json.load(open(sys.argv[1]))["curves"]
print(row["key"])
curve = row["curve"]
for x, e, n in zip(curve["snr_db"], curve["n_errors"],
                   curve["n_trials"], strict=True):
    assert 0 <= e <= n and n > 0
    print(x, e, n, (e + .5)/(n + 1))
PY
```

新曲线有自己的随机样本、译码路径和试验次数。即使键相同，也不应期待它给出与随包表完全相同的 31 次错误。检查的顺序是键、SNR 坐标、每点样本量、转折区位置和重复试验的不确定度。如果转折区在所选范围以外，先把横轴拉宽。

[命令行实现](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/lls/src/aerial_lls/test/phy_abstraction.py)区分了每个 SNR 的最大码块试验数和目标错误数。多码块传输要保留完整的传输块，因此总试验数可能比上限少几个码块。参数 `--base` 可以从已有表读入记录，在新文件中只替换命中的键。在确实要更新共享表之前，应先列出同一个键会被哪些 PRB 宽度复用，尤其留意前述 43 PRB 和 233 PRB 这样的例子。

### 再用相同的编码预算做衰落校准

以下是一组独立的原生研究配置。13 个符号、一整个 DM-RS 符号、单层 24 PRB，数据预算 144。先生成更宽的 AWGN 参考，再选择 TDL-A 做校准。运行时使用一个可见的兼容 GPU，执行前检查本地显存和预计时间。前一条 CPU 小曲线无法替代这一步。

```bash
STUDY="$(mktemp -d "$PWD/phy-native.XXXXXX")"
mkdir -p "$STUDY/native" "$STUDY/reports"
export CUDA_VISIBLE_DEVICES=0
.venv/bin/python -m aerial_lls.phy_abstraction.workflow generate \
  --mcs 0:27 --prbs 24 --layers 1 --data-re-per-prb 144 \
  --snr=-20:40:1 --output "$STUDY/native/awgn_curves.json"

.venv/bin/python -m aerial_lls.phy_abstraction.workflow calibrate \
  --channel tdl-a --prbs 24 --symbols 13 \
  --awgn "$STUDY/native/awgn_curves.json" \
  --output "$STUDY/native/beta_tdl_a.json" \
  --report "$STUDY/reports/tdl.json"
```

在同一 Shell 里保留 `STUDY`，装好可选 UMa 依赖后，还能在相同编码条件下切换到 UMa 参考。建议让 `uv` 按这个提交的锁文件建立环境。本文核对的 [LLS 项目文件](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/lls/pyproject.toml)把 UMa 额外依赖固定在 `gpu3gppchan==0.1.6`，与单独体验信道库时选用的版本有差别。

```bash
uv sync --locked --extra uma
.venv/bin/python -m aerial_lls.phy_abstraction.workflow calibrate \
  --channel uma --prbs 24 --symbols 13 \
  --awgn "$STUDY/native/awgn_curves.json" \
  --output "$STUDY/native/beta_uma.json" \
  --report "$STUDY/reports/uma.json"
```

这一步使用已知信道的 SISO PUSCH 和 MMSE 接收。TDL-A 选择 23 条路径、30 与 100 ns、3 km/h。UMa 取 500 m 站间距和 6° 机械下倾的参考服务链路，按报告的大尺度增益做处理。它并没有同时验证高速列车、短站间距、四路接收和学习型估计器。后面的研究若依赖其中任何一项，需设计对应的留出试验。

### 为什么优化器需要独立的验证信道

取一个 MCS，设第 $i$ 条衰落样本在逐比特试验中的码块误块率估计为 $q_i$。用一个候选参数 $\beta$ 压缩该样本的接收后 SINR，查 AWGN 曲线得到预测 $\hat q_i(\beta)$。用下面的简化表达可以理解拟合方向。

$$
L(\beta)=\frac{1}{|\mathcal I|}\sum_{i\in\mathcal I}
\left[\log_{10}\hat q_i(\beta)-\log_{10}q_i\right]^2.
$$

这里用有限的正概率估计，不能把原始的零失败次数直接放进对数。使用对数后，从 0.1 预测到 0.01，与从 0.01 预测到 0.001，误差都跨了一个数量级。哪个样本进入集合 $\mathcal I$ 同样关键。如果参数 A 只对容易的样本计算误差，参数 B 还要处理难样本，那么损失值不能直接比较。官方流程先识别在搜索区间内无法始终得到 AWGN 支持的训练点，固定可比较的集合，再拟合各个 MCS。

拿到报告后，可以按以下顺序决定下一步。

| 报告现象 | 风险 | 下一次改动 |
|---|---|---|
| 大量点落到 AWGN 测量区外 | 参数主要靠截断后的概率决定 | 补宽真实 SNR 扫描，记录新增支持区间 |
| 个别 MCS 的验证误差显著偏大 | 总平均值掩盖某个工作区 | 固定该 MCS，按时延扩展与接收质量拆分残差 |
| 最优值落在搜索边界 | 数据或模型可能不足以确定参数 | 先检查功率单位、样本范围及预算，再决定如何重做研究 |
| 训练误差很小，独立信道上误差回升 | 随机样本覆盖不足，或压缩丢了关键信息 | 增加独立落点，比较相同有效 SINR 下不同频率形状 |
| 曲线覆盖充足，换接收机后整体偏移 | 新接收机改变了 BLER 与 SINR 的关系 | 用新链路重新测量，并以原接收机作为对照 |

生产用表还需要完整的调度范围。上述原生研究目录即便已经生成三份同名文件，也只代表特定 24 PRB、144 RE 研究。保留它们和报告做对照即可。若要在 SLS 中测试新表，在独立的源码副本里部署经过覆盖检查的完整数据，确认实际导入的 `aerial_sls` 路径和读取位置，再运行最小场景。正式运行时只需要三份表，报告保存在试验记录目录。

<a id="slot"></a>

## 15　调度与接收如何产生每个频点的 SINR

在前面的 Aerial LLS 实验中，我们能从发送比特一路追到 DM-RS 信道估计、均衡符号、软比特和 CRC。给定一次分配，链路级仿真可以帮助定位译码为什么失败。

系统级仿真还要多问几个问题。为什么这个时隙选中了这个用户？相邻小区同时使用了哪些频率？上次得到的波束方向是否还有效？一个传输块失败后，下次重传会占掉谁的资源？

[NVIDIA Aerial SLS](https://docs.nvidia.com/aerial/sls/overview.html) 是基于 PyTorch 的系统级仿真器。它把一张网络中的多个小区、用户、无线信道、业务缓存和调度器放到同一条仿真时间轴上。在这个尺度上，逐比特运行每一条链路代价很高，SLS 使用物理层抽象，根据接收后的 SINR 和传输参数推算误块概率。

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

### 两种调度器怎样分配同一片频谱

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

### 邻区干扰如何进入接收机

初始几何 SINR 按约定的发射协方差描述覆盖情况。实际传输时，谁被调度、哪些 PRB 发生重叠、波束朝向哪里，都会改变接收机看到的干扰。对显式建模的邻区发射，baseline 接收路径会考虑实际占用的 PRB。弱干扰仍可能使用聚合近似。

设预编码后的有效信道为 $\mathbf H$，干扰加噪声协方差为 $\mathbf R$。[MMSE-IRC 接收机](https://docs.nvidia.com/aerial/sls/guide/receiver)利用它们形成误差矩阵，并得到每条流的接收后 SINR。

$$
\mathbf E=(\mathbf I+\mathbf H^{\mathrm H}\mathbf R^{-1}\mathbf H)^{-1},
\qquad \gamma_i=\frac{1}{\operatorname{Re}(E_{ii})}-1.
$$

这一步保留了频率和空间层上的差异。接下来必须回答一个问题，几十个甚至几千个 SINR 样点，怎样对应一个传输块的成功概率？

<a id="eesm"></a>

## 16　同样是 9.1 dB，误块率为何相差悬殊

假设一台终端分到了 16 个 PRB。第一种情况下，各个 PRB 的接收质量相同。第二种情况下，邻区恰好在半段频带上形成较强的干扰，另外半段的接收条件更好。把两组接收后的 SINR 在线性域取平均，再换算成 dB，结果都是 9.1 dB。

调度器能否给它们选同一个 MCS？

我们从 NVIDIA Aerial SLS 的公开代码中取出一条实际使用的误块率曲线，构造两组满足上述条件的输入。固定单层、MCS 10，频域平坦时，模型预测的初传误块率为 **3.07%**。让一半 PRB 的线性 SINR 低于平均值 30%，另一半高出 30%，预测误块率就升到了 **52.76%**。

这个例子只改变了频域起伏，没有改变平均信号质量。它解释了为什么研究多小区网络时，单看一张平均 SINR 热力图，很难预测最终的用户体验。

### 从频域 SINR 到有效 SINR

SLS 使用指数有效信噪比映射（EESM）。把接收机输出的线性 SINR 样本记为 $\gamma_n$，候选 MCS 对应的校准参数为 $\beta_m$，则

$$
\gamma_{\mathrm{eff},m}=-\beta_m\ln\left(
\frac{1}{N}\sum_{n=1}^{N}\exp(-\gamma_n/\beta_m)
\right).
$$

信号质量低的资源项在指数和中占比更大。可以用一个简单的极限情况理解它。若所有 $\gamma_n$ 都相等，式子会原样返回这一数值。若保持平均值不变，增大频率间的差异，有效 SINR 就会下降。

两个细节会直接改变复算结果。第一，进入公式的 SINR 和 $\beta$ 均为线性值。第二，$\beta$ 随 MCS 与所用校准表而变。UMa 表使用 500 m 站间距、6° 机械下倾的场景校准。改成 200 m 后，SLS 仍使用这张 UMa 表，所以改变站间距时也要考虑校准条件的适用性。

### 为什么要查特定的一条曲线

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

### 从失败次数到误块概率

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

### 独立复算，不需要安装 CUDA 或 PyTorch

把以下代码保存为 `eesm_demo.py`，使用 Python 3.10 或更高版本执行 `python3 eesm_demo.py`。为便于离线复核，代码内嵌了上述特定曲线的 12 个采样点。它们经 Jeffreys 修正后已经单调，因此这里只做检查。换成其他曲线时仍需执行完整的单调化过程。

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


if __name__ == "__main__":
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

<a id="bridge"></a>

## 17　配对实验，逐子载波重算 16,384 次用户选择

现在已经具备重建开篇实验所需的全部材料。我们知道如何生成频率相关的复信道，如何把一层数据的接收质量折算成有效 SINR，也知道去哪里找 5,784 bit 码块对应的测量曲线。还缺一件事，怎样判断节省下来的信道样点值不值得？

只测复数 NMSE 容易遇到一个反例。把每个频点都乘以随频率变化的单位模相位，原始 CFR 和新 CFR 逐点相减可以得到很大的误差，但在单天线、理想信道已知、逐频点相干均衡的情况下，接收功率没有变。若接收机只关心模平方，这种变化不会改变选人结果。相反，几个恰好处于深衰落的频点可能改变误块率，却在平均功率里不太显眼。

因此，下面让采样误差经过两个决策。第一个是给定目标 BLER，是否愿意用 MCS 10 发送。第二个是手上有两个备选用户，应该把一次发送机会给谁。

### 让每一种观察方式面对同一条信道

每个实现取 23 个独立复高斯路径系数，平均功率按前面的 TDL-A 表归一。一次生成 192 条子载波，频率相对载波从 −2.88 MHz 到 +2.85 MHz。对 16 PRB 的整数分组，中心落在两条子载波之间，本文固定取靠高频的一条。每次都先形成完整矩阵，然后用索引抽取，避免把另一组衰落混进比较。

| 每个样点代表的宽度 | 取样索引，从零开始 | 送入 EESM 的样本数 |
|---|---|---:|
| 1 条子载波 | 0 至 191 | 192 |
| 1 PRB | 6、18、30，直到 186 | 16 |
| 2 PRB | 12、36、60，直到 180 | 8 |
| 4 PRB | 24、72、120、168 | 4 |
| 8 PRB | 48、144 | 2 |
| 16 PRB | 96 | 1 |

主例采用单发单收，先固定平均接收信噪比为 10 dB。这里的平均针对随机信道总体。每个实现可以有不同的总能量，深衰落也保留。扩展例取四条相互独立的接收支路，已知信道，噪声互不相关，按理想最大比合并计算。为了只观察分集对起伏的影响，将固定的平均信号预算分摊到各支路，使用

$$
\gamma[k]=\frac{10^{10/10}}{N_{\rm rx}}\sum_{r=1}^{N_{\rm rx}}|H_r[k]|^2.
$$

所以四收例中各支路平均 SNR 约为 3.98 dB。若把每一条支路都设为 10 dB，再做合并，平均值会多 6.02 dB，工作点可能离开曲线的转折区。这里也没有加入天线互耦、相关噪声、信道估计误差和邻区干扰。

码块仍用 `(2, 10, 1, 1, 5784)`，切换到 [TDL-A 参数表](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/sls/src/aerial_sls/phy/tables/beta_tdl_a.json)中 MCS 10 对应的 $\beta=5.861236533591933$。前面的 9.1 dB 例使用 UMa 参数，二者不能混用。TDL-A 表的参考条件是单层单发单收、30 和 100 ns。四收和 300 ns 只用于检验这个数学模型对条件变化的敏感程度。静态谱的独立抽样也没有生成完整移动波形。

### 第一个决策，目标误块率能否低于 10%

对每个样本按逐子载波结果建立参考判断。如果预测失败概率不超过 10%，标记为可选。随后用一组更少的频点重做同样计算。下表为 100 ns、单接收支路、32,768 个独立信道实现的结果。“多选”和“漏选”均相对逐子载波参考。“入选后 BLER”取粗粒度方法选中的样本，再按完整分辨率重新评估其平均预测失败概率。

| 表示方式 | 有效 SINR 绝对误差 P95 | 可选总数 | 多选 | 漏选 | 决策变化比例 | 入选后 BLER |
|---|---:|---:|---:|---:|---:|---:|
| 逐子载波 | 0 dB | 11,746 | 0 | 0 | 0 | 0.26% |
| 每 1 PRB | 0.029 dB | 11,740 | 13 | 19 | 0.10% | 0.26% |
| 每 2 PRB | 0.092 dB | 11,747 | 58 | 57 | 0.35% | 0.29% |
| 每 4 PRB | 0.701 dB | 11,764 | 519 | 501 | 3.11% | 2.46% |
| 每 8 PRB | 2.904 dB | 12,562 | 2,235 | 1,419 | 11.15% | 15.14% |
| 每 16 PRB | 7.316 dB | 14,846 | 4,770 | 1,670 | 19.65% | 29.37% |

读这张表时，很容易跳过每 4 PRB 一行。11,764 和 11,746 只差 18，资源使用总量似乎没有明显改变。把两个方向拆开，519 个参考认为风险较高的样本被放行，另外 501 个本来可以用的样本失去资格。总共 1,020 次判断改变，净差只有 18。前面 LLS 按随机种子对齐 CRC 的方法，在这里同样有效。

另一个问题是目标写了 10%，为什么最精细的一行只有 0.26%？这里固定一种 MCS，信号条件特别好的样本也照样用它。10% 是能否入选的上限。真正运行链路自适应时，条件更好的样本往往会被分到更高的 MCS，入选后的分布随之改变。这个试验没有运行外环控制。

### 第二个决策，两个人争一个资源组

把相邻两行配成一对，得到 16,384 次选择。对每一对，先按所选频率粒度比较两个有效 SINR，把机会给较高的一方。再用逐子载波计算的误块率给所选用户打分。选择时比较未截断的有效 SINR，避免曲线两端相同的概率造成大量平局。评价时使用同一条固定 MCS 的概率曲线。

设 $p_A,p_B$ 是两人的精细参考概率，$u_w$ 是采用组宽 $w$ 时选中的用户。每次期望少交付的比特数为

$$
D_w=5760\big[p_{u_w}-\min(p_A,p_B)\big].
$$

在固定 TBS、单调误块率、没有公平性权重的假设下，$D_w$ 非负。若换人后两边同样都能成功，$D_w$ 可以接近零。若一个人正好跌到转折区下侧，差别就很大。

| 观察方式 | 改选另一位用户 | 平均期望交付（bit/次） | 较精细参考少交付（bit/次） |
|---|---:|---:|---:|
| 逐子载波 | 0 | 3,540.05 | 0 |
| 每 1 PRB | 0.10% | 3,540.05 | 0.0044 |
| 每 2 PRB | 0.49% | 3,539.90 | 0.15 |
| 每 4 PRB | 3.22% | 3,530.47 | 9.58 |
| 每 8 PRB | 11.91% | 3,429.59 | 110.47 |
| 每 16 PRB | 19.81% | 3,273.31 | 266.74 |

平均损失除以本实验的精细参考交付量，每 4 PRB 约为 0.27%，每 16 PRB 约为 7.53%。在同一数据集里，用独立用户对的损失标准差除以 $\sqrt{16384}$ 估算标准误，再乘 1.96，两个均值的近似 95% 区间半宽分别为 2.85 和 17.68 bit。区间只描述有限抽样的波动，没有纳入 β、测量曲线、真实传播与模型之间的差异。

再看两组可以在 `paired_db.csv` 中直接定位的样本。序号从 0 开始，开篇使用 172 与 173。下表再加一对，说明平均表现更好的方法也不会逐次占优。

| 样本号 | 逐子载波 | 每 4 PRB | 每 16 PRB | 逐子载波预测 BLER |
|---:|---:|---:|---:|---:|
| 172 | 9.074 dB | 9.174 dB | 6.221 dB | 4.32% |
| 173 | 8.705 dB | 8.663 dB | 12.166 dB | 79.05% |
| 2752 | 8.687 dB | 9.020 dB | 7.162 dB | 82.64% |
| 2753 | 9.001 dB | 8.527 dB | 9.308 dB | 10.70% |

第二对中最粗的中心点恰好选对。四点采样反而选错，期望交付损失约 4,143 bit。看一张挑出来的信道图，既可以讲出“加密很有用”，也可以讲出“一个样点就够了”。实验结论要靠所有配对样本，具体样本负责解释原因。

### 放大样本 172 和 173，看看中心频点漏掉了什么

再往前追一步。把同一批随机数恢复为路径系数，查看两个用户在整个 5.76 MHz 内的接收质量。为便于在窄屏上阅读，图中每个 PRB 只标一个靠中心的点，横轴从 0 开始。第一条线是用户 A，在 PRB 0 约为 9 dB。第二条线是用户 B，起点约为 3 dB。

```mermaid
xychart-beta
    title "开篇两个用户的 16 个 PRB 中心样点"
    x-axis "PRB 编号" [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
    y-axis "接收信噪比（dB）" -2 --> 14
    line [8.96, 8.88, 9.19, 9.29, 8.48, 7.62, 7.10, 6.26, 6.76, 8.58, 10.29, 11.78, 12.42, 11.84, 10.63, 9.61]
    line [2.86, 8.41, 11.47, 12.89, 13.21, 12.65, 11.90, 11.92, 12.40, 12.51, 11.83, 9.80, 5.52, -0.59, 1.57, 5.03]
```

A 恰好在频带中间陷入衰落，越过 PRB 9 后逐渐恢复。B 的中段很强，但两端较弱，特别是 PRB 13 附近。整组只取的第 96 号子载波正落在 A 的谷底附近和 B 的强信号区。注意它在 PRB 8 的起点，与图里 PRB 8 自己的中心样点相差 6 条子载波。

把 192 个点都展开，A 的最弱点为 6.17 dB，最强点为 12.42 dB。B 的最强点达 13.23 dB，最弱点却跌至 −1.04 dB。对 EESM 求导可以看到每一个频点对结果的影响权重。

$$
\frac{\partial\gamma_{\mathrm{eff}}}{\partial\gamma_j}
=\frac{\exp(-\gamma_j/\beta)}{\sum_k \exp(-\gamma_k/\beta)}.
$$

这个权重和为 1，信号质量较差的点权重更高。以 B 的最强和最弱两点为例，先转回线性功率比，约为 21.03 和 0.79。弱点与强点的局部权重之比约为 $\exp[(21.03-0.79)/5.8612]\approx31.6$。同样增加一小份线性 SINR，修复弱点比继续提高峰值更能改变这个映射的结果。这是有效 SINR 公式的局部性质，实际能否重分配功率还取决于预编码和发射约束。

配套 `pair_report.py` 会从相同种子重新生成这一对信道，保存每条子载波的相对频率与两人接收质量，并依据 `paired_db.csv` 计算平均损失的区间半宽。需要进一步比较插值与中心点复制时，可以从这份逐频点数据开始做标量试验。研究相位或预编码时应保留原始复矩阵，仅保存功率会丢掉相位信息。

### 改变时延扩展和支路数

再把同一段计算放到更短、更长的时延谱和四条接收支路上。每组 32,768 个实现，保持总平均信号预算。每次只改变传播或接收条件，不重新拟合参数。

| 接收支路 | RMS 时延扩展 | 每 4 PRB 的改选率 | 每 4 PRB 损失 | 每 16 PRB 的改选率 | 每 16 PRB 损失 |
|---:|---:|---:|---:|---:|---:|
| 1 | 30 ns | 0.26% | 0.03 bit | 6.47% | 27.79 bit |
| 1 | 100 ns | 3.22% | 9.58 bit | 19.81% | 266.74 bit |
| 1 | 300 ns | 12.86% | 96.09 bit | 21.85% | 277.98 bit |
| 4 | 30 ns | 0.32% | 0.05 bit | 6.32% | 29.78 bit |
| 4 | 100 ns | 1.84% | 2.58 bit | 18.85% | 268.73 bit |
| 4 | 300 ns | 11.07% | 92.14 bit | 20.54% | 324.76 bit |

多支路可以减弱某些深衰落。采样的代价还取决于信号质量分布与误块率曲线如何重叠。在 300 ns 扩展例里，四支路每 16 PRB 采样的改选率略低于单支路，平均损失却更大。换人次数和每次换人的后果需要分开统计。

### 可信范围与复算方法

这条曲线只有 8.3 至 9.4 dB 的实测点。100 ns 单收主例中，精细参考有 56.04% 的样本低于 8.3 dB，31.39% 达到或超过 9.4 dB。很多概率由端点规则给出。对于判断是否跨过 10% 门限，转折区的位置最敏感。对于计算期望比特，尾部近似也会进入数值。开篇那对用户的精细结果都在测量范围内。若要估算真实收益，优先扩展支撑区间并用逐块译码验证。

脚本使用同一份路径表和前面的 `bler` 函数。为便于直接导入，将 `eesm_demo.py` 最后的演示循环放在主程序保护语句中。把下列代码保存为 `bridge.py`，与 `tdl_resolution.py`、`eesm_demo.py` 放在同一目录。在隔离的 NumPy 环境中运行 `OPENBLAS_NUM_THREADS=1 python3 bridge.py`。结果写入当前目录的 `bridge.csv` 和 `paired_db.csv`，重复运行会刷新这两份输出。本文的运行版本为 NumPy 2.3.5。

```python
import csv
import numpy as np
from tdl_resolution import taps
from eesm_demo import bler, snr

N = 32768
beta = 5.861236533591933
tau, power = np.asarray(taps).T
freq = (np.arange(192) - 96) * 30000.0
ref = 10 ** (10 / 10)
widths = (0, 1, 2, 4, 8, 16)


def experiment(rx, ds):
    rng = np.random.default_rng(386901)
    phase = np.exp(-2j*np.pi*np.outer(tau*ds*1e-9, freq))
    batches = []
    for _ in range(N//256):
        z = rng.standard_normal((256, rx, len(tau), 2))
        a = (z[..., 0] + 1j*z[..., 1]) * np.sqrt(power/2)
        g = ref * (np.abs(a @ phase)**2).mean(axis=1)
        cols = []
        for w in widths:
            x = g if w == 0 else g[:, 6*w::12*w]
            eff = -beta * np.log(np.exp(-x/beta).mean(axis=1))
            cols.append(10*np.log10(eff))
        batches.append(np.column_stack(cols))
    return np.concatenate(batches)


def summarize(db, rx, ds):
    p = np.vectorize(bler, otypes=[float])(db)
    yes = p <= .10
    for j, w in enumerate(widths):
        use = yes[:, j]
        extra = int((use & ~yes[:, 0]).sum())
        miss = int((~use & yes[:, 0]).sum())
        diff = np.abs(db[:, j] - db[:, 0])
        gain = 5760 * (1-p[:, 0])
        pair = np.arange(0, N, 2)
        best = pair + (db[1::2, 0] > db[::2, 0])
        pick = pair + (db[1::2, j] > db[::2, j])
        yield dict(rx=rx, ds_ns=ds, width_prb=w, n=N,
                   mae_db=diff.mean(), p95_db=np.quantile(diff, .95),
                   low=(db[:, j] < snr[0]).mean(), high=(db[:, j] >= snr[-1]).mean(),
                   accept=int(use.sum()), extra=extra, miss=miss,
                   flip=(extra+miss)/N, conditional_bler=p[use, 0].mean(),
                   wrong_user=(pick != best).mean(),
                   best_bits=gain[best].mean(), pick_bits=gain[pick].mean(),
                   loss_bits=(gain[best]-gain[pick]).mean())


if __name__ == "__main__":
    rows = []
    for rx in (1, 4):
        for ds in (30, 100, 300):
            db = experiment(rx, ds)
            rows.extend(summarize(db, rx, ds))
            if rx == 1 and ds == 100:
                with open("paired_db.csv", "w", newline="") as fp:
                    out = csv.writer(fp)
                    out.writerow(["drop", "dense", "w1", "w2", "w4", "w8", "w16"])
                    out.writerows([i, *row] for i, row in enumerate(db))
    with open("bridge.csv", "w", newline="") as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)
```

`width_prb=0` 是逐子载波基线，`flip` 是第一个决策的变化占比，`wrong_user` 指第二个决策相对参考改选的比例。前者的分母是 32,768 个单用户样本，后者的分母是 16,384 对。`loss_bits` 按每对一次发送的期望值计算。

这段程序没有调用 GPU3GPP 的粗粒度时延转换，也没有把两个人放进完整小区。它让所有算法在同一个已经生成的 CFR 上改变观察位置，所以能够隔离一个因素。下一步进入 SLS 时，信道生成方式、可见的 CSI 和调度历史都可能改变。我们需要逐个加回它们，才能知道哪一部分损失会保留下来。

<a id="scene"></a>

## 18　启动 SLS 并搭建 7 站 21 小区场景

### 从 Aerial SDK 源码安装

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

### CPU 和 GPU 分别能做什么

| 条件 | 建议配置 | 需要留意的限制 |
|---|---|---|
| 先确认安装、跑小场景 | CPU，`native`，UMa | 原生信道使用子载波级采样，大规模场景可能消耗大量内存 |
| 需要 GPU 加速的城区宏站场景 | CUDA，`gpu3gpp`，UMa | 可选择子载波、PRB 或 PRBG 采样 |
| 研究街道峡谷等微站环境 | CUDA，`gpu3gpp`，UMi | 原生后端没有 UMi 路径 |
| 希望同一脚本自动选择设备 | `RuntimeContext` 和后端使用默认值 | 正式对比时应记录实际选择，避免两台机器运行了不同模型 |

按[信道后端说明](https://docs.nvidia.com/aerial/sls/guide/channel)，GPU3GPP 路径需要兼容 CUDA 13 的驱动、支持 CUDA 的 PyTorch，以及 Ampere SM 8.0 或更新的 GPU。Linux 支持 x86_64 和 aarch64，要求 glibc 2.34 或更高。Linux 安装阶段会引入 GPU3GPP 依赖，即便最后仅使用 CPU，也要留意这一要求。

在 DGX Spark 或 GH200 上，aarch64 架构只是第一项检查。还要确认锁定版本的 Python、PyTorch 和 GPU3GPP 都能加载，再逐步扩大场景。后面的 SLS 性能表来自另一套参考服务器。

### 第一次运行，先检查小区和用户数量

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

### 布站、落点与实际接入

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

### 12 × 8 的面板为什么是 64 个端口

默认基站面板为 `bs_ant=(12, 8)`，子阵为 `bs_subarray=(3, 1)`。每三个物理行合并为一个 TXRU 行，再计入双极化，调度器和接收机看到的有效端口数为

$$
N_{\mathrm{TX}}=(12/3)\times(8/1)\times2=64.
$$

UE 端的 `ue_ant=(1, 2)` 则对应 4 个接收端口。这里有三个不同的量，分别是面板位置数、有效射频端口数和空间层数。64 个发射端口不会自动产生 64 层数据。当前公开 CSI 配置的单用户最大秩支持 1 或 2，多用户同频复用时，各用户的层数才会叠加。

换成小型阵列时，还要核对反馈码本、子阵划分、端口数和调度算法是否相容。只改 `bs_ant` 这个参数，无法复现某款 4T4R O-RU 的辐射方向图或射频特性。具体定义见[场景与天线面板](https://docs.nvidia.com/aerial/sls/guide/scene)。

<a id="cluster"></a>

## 19　多小区中的活动链路与信道粒度

### 一次落点与每个时隙分别计算什么

仿真器把 3GPP TR 38.901 信道生成过程拆成几个阶段。几何阶段提供站点和 UE 的位置。`gen_drop()` 对应步骤 2 至 9，生成传播损耗、阴影衰落和射线簇等状态。后续时隙按配置演化信道系数，引入多普勒等影响。

下面先回到 gpu3GPPChan 的独立环境检查链路，然后把相同的频域分组原则带回 SLS。

### 从部署场景开始

| 模型 | 典型场景 | 需要特别检查的条件 |
|---|---|---|
| UMa | 城市宏站 | 站间距、基站高度、室内用户比例、下倾 |
| UMi | 城市微站、街道峡谷 | 街道尺度、LOS 条件、终端相对位置 |
| RMa | 乡村宏站 | 较大站间距，建筑穿透配置仅支持关闭或低损耗 |
| SMa | 郊区宏站 | 地面通信，完整衰落 0.5–24 GHz，关闭小尺度衰落时路径损耗计算可到 37 GHz |

这四种系统级通信模型在库层面均提供 CPU 和 GPU 实现。SMa 默认站间距为 1,299 m，默认室内用户比例为 80%，住宅与商业建筑比例为 90% 和 10%。它不接受空中 UE 和 ISAC。当前实现也不支持近场效应和空间非平稳选项。模型允许输入某些超出适用范围的几何值。希望严格限制外推时，可设置 `allow_model_extrapolation: 0`。

如果实验目标是还原校园某栋建筑遮挡造成的具体盲区，仅把真实基站坐标填入 UMa 统计模型还不够。场景分布参数并不包含这栋建筑的墙面、材料和精确反射路径，需要另外引入场景几何、射线追踪或现场测量。

### 用 Python 检查三条选定链路

下面建立一个站点、三个扇区、三个 UE。只要求生成小区 0 到 UE 0、2，以及小区 1 到 UE 1 的信道。例子按 0.5 ms 的时间步推进，查看传播状态。

```python
import math
import gpu3gppchan as gc

radio = gc.SimConfig(center_freq_hz=3.5e9, bandwidth_hz=100e6, run_mode=0)
radio.internal_memory_mode = 1
layout = gc.SystemLevelConfig(scenario=gc.Scenario.UMa, n_site=1,
                              n_sector_per_site=3, n_ut=3)
layout.spatial_consistency_level = 2
channel = gc.StatisticalChannel(
    sim_config=radio, system_level_config=layout,
    link_level_config=gc.LinkLevelConfig(), external_config=gc.ExternalConfig(),
    rand_seed=42,
)
for slot in range(4):
    channel.run(ref_time=slot * 0.0005, continuous_fading=1,
                active_cell=[0, 1], active_ut=[[0, 2], [1]])
    links = channel.get_link_params_host()
    assert all(math.isfinite(x.pathloss) for x in links)
    print(slot, "site-UE records", len(links),
          "path loss (dB)", [round(x.pathloss, 2) for x in links])
```

这里有两套计数。`active_cell` 和 `active_ut` 按扇区与 UE 指定本轮需要生成的输出。`get_link_params_host()` 按站点与 UE 返回传播快照。本例碰巧都是 3 条。如果改为输出全部扇区到全部用户的信道，活动扇区链路变为 9 条，站点到 UE 的记录仍是 3 条。

`StatisticalChannel.run()` 将数据写入指定缓存，返回 `None`。需要读取内部缓存时，先显式提供 `active_ut`，再按输出类型调用 `get_cir()` 或 `get_cfr()`。与高层 `FadingChannel.run()` 直接返回接收数组的方式不同。要观察速度、位置和跨边界标记，可进一步调用 `channel.get_ut_mobility_snapshots()`。

### 选择输出时，先算一遍内存

[系统级配置](https://docs.nvidia.com/aerial/gpu3gppchan/user-guide/system-level-channel)的 `simulation.run_mode` 决定生成哪些信道响应。下面的编号适用于系统级配置，不能直接套用到其他封装的同名字段。

| `run_mode` | 输出 | 何时使用 |
|---:|---|---|
| 0 | CIR | 路径分析、时延统计、减少输出体积 |
| 1 | CIR 与 PRBG 级 CFR | 调度或粗粒度空间分析 |
| 2 | CIR 与占用子载波级 CFR | 逐子载波估计、均衡和精度对照 |
| 3 | CIR、PRBG 和子载波级 CFR | 在同一轮核查两种频域表示 |
| 4 | CIR 与全 FFT 频点的 CFR | 需要完整 FFT 网格时使用，仅 GPU 支持 |

`internal_memory_mode=0` 表示调用方提供 CIR 和 CFR 缓存。模式 1 由库保留 CIR，调用方提供 CFR 缓存。模式 2 将两者都交给库管理。读取内部 CFR 要使用模式 2。内部缓冲区增长时，新旧分配可能短暂同时存在，因此还要为临时分配预留显存。

对默认轴顺序 `optional_cfr_dim=0`，每个活动小区的 CFR 形状为 `[活动 UE 数, 快照数, UE 端口数, BS 端口数, 频率点数]`。假设 21 个小区都对 210 个 UE 输出，保存一个快照，64 个基站端口、4 个 UE 端口，数据类型为 `complex64`。只计算一份稠密 CFR 的数据量。

| 频率点数 | 对应示例 | 数据量 |
|---:|---|---:|
| 17 | 272 PRB，每 16 PRB 采样一次 | 0.143 GiB |
| 68 | 272 PRB，每 4 PRB 采样一次 | 0.572 GiB |
| 272 | 每个调度 PRB 一个样点 | 2.288 GiB |
| 3,264 | 272 个调度 PRB 的全部子载波 | 27.455 GiB |
| 3,276 | 273 PRB 完整载波网格 | 27.556 GiB |
| 4,096 | 全 FFT 网格 | 34.453 GiB |

这些数字只含输出张量。若一次保存 14 个快照，3,264 点一行就要约 384.37 GiB。反过来，如果只处理一批 UE 或只保留服务链路和部分干扰链路，内存会显著下降。裁减干扰链路可能改变结果，所以应该先用小场景验证保留范围，再扩展到大场景。

系统级原生配置还提供 `freq_convert_type`，可选组内首点、中心点、末点、平均以及去除相位斜率后的平均。它们不是同一个近似。对照第 04 节时，要核对实际选点和时延基准，并保留使用的配置文件。

正常运行时，SLS 逐批生成 UE 信道，接收机消费完一批再处理下一批。看到 `drop.H` 已释放时，不必马上判断信道生成失败。需要观察某个 UE 时，优先使用 `sim.plot_channel_slot(ue_id=0, slot=1)` 按需重建。只有明确需要整块数据时才考虑 `keep_channel=True`。

### 在 Aerial SLS 里分开设置调度与信道粒度

切回 SLS 的项目环境，可以把下面两个对象分别传给 `sls.Simulation` 的 `scheduler` 和 `channel`。这里把 16 PRB 的调度组保留下来，只把信道采样细化到每 4 PRB 一次。需要可用的 GPU3GPP 后端和 CUDA 设备。

```python
import aerial_sls as sls

scheduler = sls.Scheduler(algorithm="greedy", allocation_size_rbs=16)
channel = sls.Channel(backend="gpu3gpp", model="UMa",
                      freq_granularity="prbg", rbs_per_prbg=4)
```

这样一来，100 MHz、30 kHz 条件下仍有 17 个调度组，每个调度组却有 4 个信道样点，全带宽共 68 个。将 `rbs_per_prbg` 改成 16 即可建立较粗的对照组。若连 `allocation_size_rbs` 一起改变，调度器能分配的资源组合也会变化，性能差异就难以归因于信道分辨率。

<a id="motion"></a>

## 20　移动的终端和过期的 CSI

### 终端移动一小段，信道相位可以转过一整圈

设载频为 $f_c$，终端速度为 $v$，光速近似取 $3\times10^8$ m/s。单程传播的最大多普勒频移为 $f_{\mathrm D,max}=vf_c/c$。实际路径频移还取决于移动方向与入射方向的夹角。

在 3.5 GHz 下，波长约 8.57 cm。即使移动距离相对于整个小区很小，多径相位也可能已经大幅改变。

| 速度 | 3.5 GHz 最大多普勒 | 0.5 ms 内最大单径相位变化 | 7 GHz 最大多普勒 |
|---:|---:|---:|---:|
| 3 km/h | 9.72 Hz | 1.75° | 19.44 Hz |
| 30 km/h | 97.22 Hz | 17.50° | 194.44 Hz |
| 120 km/h | 388.89 Hz | 70.00° | 777.78 Hz |

以 30 km/h 为例，10 ms 内移动约 8.33 cm，接近 3.5 GHz 的一个波长。不同路径的入射角不同，相对相位会发生变化。调度器在十几毫秒前得到的一组波束方向，可能仍适用于一个低速用户，却不再适用于另一台快速移动的终端。单径最大相位变化不能直接当作整条 MIMO 信道的去相关程度，后者还受散射和角度分布影响。

### 保持连续衰落，还要处理空间一致性

| 设置 | 决定什么 | 实验中要避免的错误 |
|---|---|---|
| `ref_time` | 系统级参考时间，单位为秒 | 把毫秒直接填成秒，或回拨时间企图重放同一信道 |
| `continuous_fading=1` | 在连续调用间保留衰落状态 | 每个时隙都重建模型，实际得到独立信道 |
| `enable_per_tti_lsp` | 0 关闭周期性更新，1 更新损耗、穿透和阴影，2 更新全部大尺度参数 | 只更新快衰落，却用长轨迹分析大尺度覆盖变化 |
| `spatial_consistency_level` | 0 为逐链路随机值，1 使用楼层共享室内场，2 使用分楼层室内场 | 把同一楼内不同楼层都当成同一片随机场 |
| `reset()` | 生成新一轮随机场景 | 在准备比较相邻时隙时误触发新的随机落点 |

空间一致性与时间连续性解决不同问题。前者关注相邻位置看到的环境如何关联，后者关注同一条路径的状态如何随时间演化。若空间一致性设为 0，逐链路的随机量不会按位置连续演化。设为 2 时，各占用楼层分别保存室内随机场，较大地图和较多楼层会增加内存消耗。

库支持内置的 1、7、19 站点环绕布局。跨边界时，周期副本代表物理小区的等效几何位置，不应被再次计作一个独立的同频干扰源。跨接缝保留簇与射线属于连续性近似。如果研究对象正是小区交界处的波束切换，应该额外检查移动快照、路径和簇状态。

<a id="feedback"></a>

## 21　OLLA、反馈时刻和 HARQ

### 从 10% 的目标 BLER 推出 OLLA 步长

内环链路自适应（ILLA）使用调度时可见的 SINR 预测不同 MCS 对应的 BLER，再选出满足目标的最高 MCS。外环链路自适应（OLLA）利用实际初传结果纠正长期偏差。

[当前实现](https://docs.nvidia.com/aerial/sls/guide/la)按 UE 和同组用户数分别维护修正量。假设 NACK 下调 0.25 dB，目标误块率为 10%，为了让目标附近的平均修正接近零，ACK 的上调步长应为

$$
\Delta_{\mathrm{up}}=0.25\times\frac{0.1}{1-0.1}
\approx0.02778\ \mathrm{dB}.
$$

因此，在未触及最高 MCS 或修正边界时，9 次符合条件的初传 ACK 大致抵消 1 次初传 NACK。修正范围限制在 ±6 dB。当前时隙的调度已经完成，这次更新最早影响下一次决策。读取 `dl.scheduler.olla_offset` 时还要注意，内部保存的是线性乘数，换算到 dB 需使用 $10\log_{10}o$。

### 重传怎样改变频谱使用

| `Harq.mode` | 接收端的模型处理 | 适合观察的现象 |
|---|---|---|
| `off` | 关闭重传 | 隔离初传调度和链路自适应的影响 |
| `chase` | 对应位置的线性 SINR 跨次相加，保留原 MCS | 重复传输带来的合并收益和资源开销 |
| `ir` | 合并多轮样本，按降低后的有效频谱效率选择对应曲线 | 增量冗余在抽象模型下的效果 |

[HARQ 模型](https://docs.nvidia.com/aerial/sls/guide/harq)默认至少间隔 4 个完整时隙才允许同一传输块重试。以 `DDDSU` 为例，时隙 0 的初传若失败，时隙 4 虽然已满足最小间隔，但它是 U 时隙。下行最早要等到时隙 5 才有机会重传，还要看调度器能否分配资源。

该模型没有逐项模拟 K1、PUCCH 反馈资源和完整的 NR 时序过程。它适合研究重传对用户吞吐量和调度资源的影响。若要验证真实终端的 ACK/NACK 时序，需要另外采集协议与空口记录。

### TDD 时隙里的反馈时刻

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

<a id="tdd"></a>

## 22　搭建相同下行占比的 TDD 对照组

以下实验沿用 NVIDIA [高级教程](https://docs.nvidia.com/aerial/sls/tutorials/baseline_scheduler)的 CSI-RS、SRS、baseline 调度与 Chase HARQ 组合，调整了测量周期和试验长度。我们要检验的假设是，**即使下行时隙数量完全相同，连续发送长度和重传等待时间仍会影响交付结果。**

### 把两种帧结构对齐到同一个周期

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

### 运行配对实验并保存结果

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


def build(large, pattern, slots, seed, width=16):
    scene = sls.Scene(
        num_tiers=int(large), num_ues_cell=10 if large else 3,
        isd=500.0, carrier_frequency_ghz=3.5, ue_speed_kmh=3.0,
        bs_ant=(12, 8) if large else (2, 2),
        bs_subarray=(3, 1) if large else (1, 1),
        ue_ant=(1, 2) if large else (1, 1), wrap_around=True,
    )
    channel = (sls.Channel(model="UMa", backend="gpu3gpp",
                           freq_granularity="prbg", rbs_per_prbg=width)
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

### 把满缓存换成有到达时间的文件业务

继续保留原来的场景和帧结构，把 `traffic` 换成 `sls.Traffic(model="nfb", arrival_lambda=50.0, file_size_bytes=5120)`。此时每个 UE 按泊松过程到达文件，平均业务输入为 $50\times5120\times8=2.048$ Mbps。若一个小区实际关联了 10 个用户，平均输入为 20.48 Mbps。

这时应同时看已确认的有效载荷和完整文件完成情况。一个文件若只传完一半，已确认的部分会计入交付吞吐量，但这个文件还没有完成时延。只统计成功完成的文件，很容易在拥塞时忽略大量仍在队列中的慢用户。

[官方业务结果示例](https://docs.nvidia.com/aerial/sls/guide/results)给出了一个很直观的账目。在 100 ms 内，小区 0 到达 14.56 Mbit 数据，确认交付 3.01 Mbit，仍有 11.55 Mbit 未完成。此时仅报告 30.1 Mbps 的交付速率，会漏掉缓存持续增长这个更值得关注的现象。

<a id="network"></a>

## 23　固定调度宽度，扫描信道分辨率

### 将开篇的频率问题放回系统级调度器

前一节改的是帧结构。现在让它保持 `DDDDDDSUUU`，保留 16 PRB 的调度分配宽度，让传播模型每 16、8、4 或 2 PRB 输出一个样点。沿用 `tdd_compare.py` 的场景构造和结果检查，下面只写实验循环，保存为 `sweep_sls.py`。两个脚本放在同一目录。先用两个粒度、一个种子和较短的时长确认 GPU 后端、反馈时刻和显存，再酌情扩展。

```python
import argparse
import csv
from pathlib import Path
from tdd_compare import measure, build

if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--slots", type=int, default=40)
    cli.add_argument("--seeds", type=int, nargs="+", default=[7])
    cli.add_argument("--widths", type=int, nargs="+", default=[16, 4])
    opts = cli.parse_args()
    if opts.slots < 20 or opts.slots % 20:
        cli.error("use a positive multiple of 20 slots")
    if not set(opts.widths) <= {1, 2, 4, 8, 16}:
        cli.error("choose divisors of 16")
    if any(len(set(x)) != len(x) for x in (opts.seeds, opts.widths)):
        cli.error("duplicate seed or width")
    opts.out.mkdir(parents=True, exist_ok=False)
    with (opts.out / "summary.csv").open("w", newline="") as fp:
        out = csv.writer(fp)
        out.writerow(["seed", "width", "slots", "cell_mean_Mbps", "ue_p05_Mbps",
                      "ue_p50_Mbps", "ue_p95_Mbps", "jain", "dl_duty"])
        for seed in opts.seeds:
            for width in opts.widths:
                sim = build(True, "DDDDDDSUUU", opts.slots, seed, width=width)
                stats = measure(sim, opts.slots, opts.out / f"{seed}-w{width}")
                out.writerow([seed, width, opts.slots, *stats])
                fp.flush()
                del sim
```

```bash
uv run python sweep_sls.py --out freq-smoke --widths 16 4 --seeds 7
uv run python sweep_sls.py --out freq-study --slots 200 \
    --widths 16 8 4 2 --seeds 7 17 27 37 47
```

脚本只改变 `rbs_per_prbg`。它调用的仍是系统信道后端，所以除了代表频点，底层的频域转换和时延处理也可能改变。2 PRB 是本次扫描里相对精细的一端。需要更高精度时，可用较小拓扑或减少同时处理的 UE，单独运行逐 PRB 与逐子载波参照。若最精细两组仍有明显差异，就不能把 2 PRB 行标成已收敛的参考。

这里尤其不能把 7.53% 硬套给 21 个小区。单组实验固定了一种 MCS、一个传输块和两个始终有数据的用户。多小区有额外的自由度。某个 UE 遇到坏频段还能换资源、换 MCS、降低秩或等待下一次发送。另一方面，重传会挤掉原本能交付的新数据，甚至改变邻区后续的干扰。两种作用可能互相抵消，也可能互相放大。

### 为什么同一随机种子仍会走出两条历史

假设两个版本在时隙 0 给出了同一分配。粗粒度版本估计这次失败概率为 0.05，精细版本为 0.12。即便两者碰巧用到同一个均匀随机数 0.08，在通常的“小于失败概率就失败”规则下，前者 ACK，后者 NACK。仅此一次分歧，下一轮状态已经不同。

| 时刻 | 收到 ACK 的分支 | 收到 NACK 的分支 | 建议保留的共同索引 |
|---|---|---|---|
| 初传结算 | 将有效载荷计入成功交付 | 暂不计入成功交付 | 小区、用户、HARQ 进程、传输块序号 |
| 外环更新 | 按成功方向微调 | 按失败方向回退 | 更新前后偏置、配对人数 |
| 最早可重传时刻 | 可把资源交给新数据 | 存在待处理的重传 | 原始资源组、层数、MCS、最早合法时隙 |
| 后续多个时隙 | 业务缓存与比例公平历史沿成功路径演化 | 重传可能改变其他用户的机会 | 调度历史、成功比特和未完成业务 |

这是一条用于说明机制的例子，实际模型的随机流不保证每次调用都对齐。比较时可以做三轮逐步放开的试验。

**第一轮只换观察点。** 固定生成好的精细信道、干扰和分配，离线重算有效 SINR 与失败概率。开篇的两人试验就属于这一轮。现在可以增加邻区协方差，记录改变发生在哪些资源组。若某条已有系统结果没有保存接收机的内部样点，需要额外采集或在相同状态下重建。

**第二轮允许改选用户，冻结后续历史。** 取一份调度前的 CSI、业务与公平性历史，让两种输入各产生一次候选分配，随后都交给同一份精细信道评分。这样可以区分观察误差和优化算法本身。涉及多用户配对时，两套候选都需要重新计算对应的预编码和同频干扰，不能照搬旧分配的接收后 SINR。此轮需要专门的回放程序，常规 `Simulation.run()` 汇总表不包含完整反事实。

**第三轮允许闭环演化。** 让用户选择、ACK/NACK、外环和业务缓存各自更新。此时比较的是两个系统策略在整个观察期内的结果。除了第一次分歧附近的时隙，没必要要求每个时隙的用户都一一对应。上面的 `sweep_sls.py` 用于这一轮。

### 一个可以提前写进实验记录的判据

假设研究团队有策略 A 与 B，最终要决定哪个值得移植到基站。对每个独立落点 $s$ 和粒度 $w$ 分别计算同一统计量 $T$，例如观察窗口内的每小区平均有效吞吐量。先得到同一落点内的改善量，再看改善量是否依赖分辨率。

$$
\Delta_s(w)=T_{B,s}(w)-T_{A,s}(w),\qquad
I_s=\Delta_s(16)-\Delta_s(2).
$$

例如某一落点在每 16 PRB 采样时，A 和 B 分别是 620 与 645 Mbps。每 2 PRB 时变成 612 与 606 Mbps。粗粒度下 B 领先 25，较细时落后 6，差中之差为 31 Mbps。这组教学数字只演示计算。出现这种现象时，应该先定位是谁在什么频段改变了配对和 MCS，再决定能否把 B 的改动写成稳定增益。

正式评估对每个独立落点重复这套计算，保留同一个落点里四个结果之间的配对关系。若使用自助法估计区间，每次抽取整组落点，别把同一落点的数千个相关时隙打散当成独立样本。比较 UE P5 时还要预先确定是“每个落点先算 P5，再平均”，还是“合并所有用户后算一个 P5”。前者给落点相同权重，后者给用户相同权重，两种统计量即使每个落点用户数相同也可以不同。

最后把成本放进同一张表。每个方案至少保留运行时间、峰值显存、吞吐量改善的区间和边缘用户变化。若 4 PRB 与 2 PRB 的策略排名稳定，且差值小于课题事先关心的最小收益，就可以把大规模探索放在 4 PRB，再对候选方案做精细复核。这个决定应随着研究目标改变。用于公平性筛选的分辨率未必适合研究超窄带干扰。

<a id="throughput"></a>

## 24　如何解读官方的 671 Mbps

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

还应区分非下行时隙与下行零交付。`cell_tbs` 在非活动时隙用 `NaN` 表示不适用。活动时隙一个比特也没交付则为零。如果自行用 `nanmean` 求均值，就会跳过 U 和 S 时隙。需要完整时间口径时，要用累计成功比特除以全部时隙对应的时间。

<a id="calibration"></a>

## 25　用共享状态与统计分布验证信道

实际项目中常把“能生成数据”“实现结果与参考算法一致”“统计分布接近目标环境”合并成一个验收项。三种检查分别针对不同问题。

### 从相同的随机状态重建输出

NVIDIA 在参考 GH200 环境中导出配置、随机状态、CIR、CFR 及可用的信号缓存，再用 NumPy 实现重建相应输出。下面是[TDL 验证](https://docs.nvidia.com/aerial/gpu3gppchan/calibration/tdl)和[CDL 验证](https://docs.nvidia.com/aerial/gpu3gppchan/calibration/cdl)中记录的逐文件最大绝对误差汇总。

| 信道 | 精度 | HDF5 比较数量 | 记录到的最大绝对误差 | 对应检查限值 |
|---|---|---:|---:|---:|
| TDL | FP32 | 37 | 2.519890 × 10⁻⁶ | < 0.002 |
| TDL | FP16 | 18 | 2.953896 × 10⁻³ | < 0.015 |
| CDL | FP32 | 28 | 1.917929 × 10⁻⁶ | < 0.002 |
| CDL | FP16 | 18 | 2.612101 × 10⁻³ | < 0.015 |

这些数值汇总了所选测试中的绝对误差，不能换算成 dB 后与第 04 节的分组 NMSE 相比。复用相同随机状态能很好地检查实现细节，却无法独立证明随机数分布或整套场景模型的正确性。

### 比较多用户统计分布与参考曲线

[UMa 校准报告](https://docs.nvidia.com/aerial/gpu3gppchan/calibration/uma)使用 19 个站点、每站 3 个扇区、每轮 570 个 UE，运行种子 0 至 4，每项指标共 2,850 个 UE 样本。校准开启地理环绕，关闭空间一致性。它比较的是这些条件下的分布。

KS 统计量可以直观地理解为两条累积分布曲线之间最大的纵向差值。

$$
D=\sup_x |F_{\mathrm{sim}}(x)-F_{\mathrm{ref}}(x)|.
$$

| UMa 校准用例 | 指标 | KS 统计量 |
|---|---|---:|
| Phase 1，6 GHz，500 m，历史参数 | 耦合损耗 | 0.0192 |
| Phase 1，6 GHz，500 m，历史参数 | SINR | 0.0280 |
| Phase 1，7 GHz，500 m，Release 19 参数 | SINR | 0.0350 |
| Phase 2，6 GHz，Config1 | RMS 时延扩展 DS | 0.1062 |
| Phase 2，6 GHz，Config1 | 到达天顶角扩展 ZSA | 0.1968 |

最值得回头看的数据是 Phase 2 的时延扩展。仿真中位数为 188.63 ns，参考贡献者平均分位曲线的中位数为 230.93 ns，相差 42.30 ns。即使采样的 P5 至 P95 都落在贡献者的最小值与最大值之间，也不能据此认为两个分布相同。贡献者范围不是置信区间，表里的 KS 统计量也没有统一的合格线。

这与开篇的频率采样问题有关。如果目标是评估频域采样粒度，应该检查时延扩展和频域相关性。若目标是评估三维波束赋形，还应检查到达角、离开角和角扩展。仅凭耦合损耗很接近参考，无法确认另一项空间指标也同样准确。

其他场景也有覆盖限制。RMa 缺少匹配的大尺度独立 Phase 1 对照，SMa 尚未实现匹配 Phase 2 所需的手持终端定向天线模型。需要这些场景时，应查看[校准方法与覆盖范围](https://docs.nvidia.com/aerial/gpu3gppchan/calibration/methodology)。

<a id="compute"></a>

## 26　GH200 信道性能与整网显存预算

NVIDIA [性能测试方法](https://docs.nvidia.com/aerial/gpu3gppchan/performance/methodology)使用单站三扇区、UMa、Release 19 参数、6 GHz、100 MHz、30 kHz SCS、FP32 和每 UE 4 个物理阵元。全部扇区都对全部 UE 生成信道，基站不使用天线虚拟化。开启连续衰落与 2 级空间一致性，每时隙一个快照。

**测试只生成 CIR，`run_mode=0`。** 每种配置独立启动三个进程，每个进程先预热一次，再计时 10 个 TTI。下表是三个进程各自平均耗时的中位数，单位为 ms/TTI，来自 [GH200 性能结果](https://docs.nvidia.com/aerial/gpu3gppchan/performance/results)。

| UE 总数 | 活动扇区链路 | BS 4 阵元 | BS 16 阵元 | BS 64 阵元 | BS 128 阵元 |
|---:|---:|---:|---:|---:|---:|
| 10 | 30 | 6.41 | 6.41 | 6.35 | 6.45 |
| 100 | 300 | 7.25 | 7.35 | 7.51 | 10.81 |
| 1,000 | 3,000 | 18.41 | 18.84 | 43.48 | 63.50 |
| 10,000 | 30,000 | 187.83 | 186.85 | 421.64 | 603.25 |

在 10,000 个 UE、64 个 BS 物理阵元下，一轮涉及 $30{,}000\times64\times4=7{,}680{,}000$ 个收发阵元对。一次信道调用用时约 421.64 ms，测到的整卡显存峰值为 3,119 MiB。128 阵元的对应峰值为 4,534 MiB。

为什么显存明显低于前面多小区稠密 CFR 的估算？这里的输出是稀疏时延响应，测试没有要求保存每条活动链路在数千个频点上的完整复矩阵。系统级通信 CIR 每条链路最多存储 24 个抽头。ISAC 另有自己的容量规则。两份数据的输出量级完全不同。

再看时间。30 kHz 下一个无线时隙是 0.5 ms，表中的 ms/TTI 是离线计算一轮信道花掉的时间。30,000 条活动链路代表本次完成计算的规模，不能解释为 GH200 支持 10,000 个实时接入用户。显存读数还是 100 ms 周期采样的整卡使用量，可能漏掉短峰值，也包含上下文等其他开销。

若要在 DGX Spark 和 GH200 上做可比实验，至少固定以下条件。

- 固定站点、扇区、UE、落点种子、天线尺寸、虚拟化与空间一致性设置。
- 分开测 CIR、PRBG 级 CFR 和逐子载波 CFR，注明快照数与精度。
- 分别记录初始化、预热后模型调用、主机和设备复制、HDF5 写入以及整次任务耗时。
- 先在小规模用例验证输出形状、功率、时延分布和误差，再扩大用户数量。

### 把调度和接收也计入一次运行

下面换到完整 SLS 任务。传播库生成一批信道与系统仿真器推进一组时隙涉及不同的计算范围，先核对场景和输出，再比较各自的开销。

### 频域分辨率比想象中更重要

在 100 MHz、30 kHz SCS 下，载波网格可容纳 273 个 PRB。若调度器每 16 个 PRB 组成一个固定资源组，只保留 17 个完整组，共计 272 个调度 PRB，即 3,264 条子载波。与前面 LLS 中 3,276 条载波网格子载波相比，这里少了一个 PRB，原因是统计范围不同。

[官方扩展性测试](https://docs.nvidia.com/aerial/sls/performance/scaling)使用 21 小区、210 UE、64 个 BS 端口、4 个 UE 端口和 10 个 FDD 下行时隙。下表摘取同一组频域粒度扫描的测量值，每项使用三个独立进程运行结果的中位数。

| 信道频域采样 | 频率样点数 | 完整运行 | 每个活动时隙平均耗时 | 观测 GPU 显存峰值 |
|---|---:|---:|---:|---:|
| 子载波 | 3,264 | 30.33 s | 2.41 s | 72.25 GiB |
| PRB | 272 | 13.82 s | 0.82 s | 17.10 GiB |
| PRBG | 17 | 14.85 s | 0.93 s | 7.60 GiB |

这组测试中，子载波级采样的显存峰值约为 PRBG 的 9.5 倍。PRB 在这一组里反而比 PRBG 稍快，官方将其归因于该种子下后续调度和接收工作量的差异。性能测试还以 100 ms 周期采集显存，短时峰值有可能被漏掉。

[参考服务器](https://docs.nvidia.com/aerial/sls/performance/profiling)使用 96 GB 的 NVIDIA RTX PRO 6000 Blackwell Server Edition、双路 Xeon Gold 6336Y 和 540 GB 主机内存。该次性能测试的软件版本与当前安装要求也有差异。不能直接把上表的 7.60 GiB 当成其他平台的最低显存，更不能由此推断真实基站容量。

### 小区数量增加后，为什么不再按比例增长

同一份报告里还有一组独立的拓扑扫描，保持每小区初始 10 个 UE，使用 PRBG 信道粒度。

| 小区数 | UE 总量 | 完整运行时间 | 信道初始化时间 | GPU 显存峰值 |
|---:|---:|---:|---:|---:|
| 3 | 30 | 4.79 s | 1.50 s | 2.77 GiB |
| 21 | 210 | 14.88 s | 4.12 s | 7.60 GiB |
| 57 | 570 | 44.05 s | 16.06 s | 38.36 GiB |

从 21 个小区扩展到 57 个小区，用户数增加到约 2.71 倍，而小区与用户的候选链路组合从 $21\times210=4{,}410$ 增加到 $57\times570=32{,}490$，约为 7.37 倍。实际实现使用分批计算和干扰近似，显存不必严格按组合数增长，但这个计算能解释为何大场景比单纯增加小区数量昂贵得多。

另一个常见现象是 GPU 没有持续满载。调度时每加入一名用户都可能改变下一名候选人的收益，同一小区内部存在顺序依赖。多个小区则可以并行。自由线程 Python 有利于小区之间的调度并行，信道和接收机的张量计算更适合 GPU。遇到性能瓶颈，先分开测量初始化、调度、信道与接收阶段，再决定是否增加线程或改变采样精度。可参考 [CPU 与 GPU 分工](https://docs.nvidia.com/aerial/sls/performance/cpu-gpu)和[模型取舍](https://docs.nvidia.com/aerial/sls/performance/alternatives)。

<a id="archive"></a>

## 27　用 C++、MATLAB 和 Octave 留存信道

### C++ 示例导出 HDF5

有些问题在 Python 中很难从一张结果图判断。例如，移动 UE 经过地图边界后，信道突变是来自真实运动、随机状态重置，还是链路索引换了？这时要同时保存拓扑、活动链路映射、传播参数和信道系数。

下面使用组件的独立构建方式。假设已完成第 05 节的原生依赖配置，在 Aerial 容器中执行。

```bash
cd /opt/nvidia/cuBB/simulators/channels/gpu3GPPChan
bash tooling/build.sh --cuda-archs native
build_dir="$(realpath "${GPU3GPPCHAN_STANDALONE_BUILD_DIR:-build.$(uname -m)}")"
runner="$build_dir/examples/sls_chan/sls_chan_ex"
config="$PWD/config/statistic_channel_config.yaml"
"$runner" -h

output_dir="$(mktemp -d "$PWD/channel-trace.XXXXXX")"
(
    cd "$output_dir"
    "$runner" -d mobility "$config"
    ls -lh *.h5
)
printf 'Results saved in %s\n' "$output_dir"
```

[原生示例说明](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/channels/gpu3GPPChan/examples/sls_chan/README.md)要求在 `-d` 后明确提供文件名后缀，示例会在开始、中间和末尾的 TTI 输出 HDF5 快照。若使用 SDK 集成构建，二进制目录与上面的独立构建路径不同。

在同一 Shell 中，可用下面的小脚本把每个数据集的名称、形状和类型列出来。它不会一次性把整份高维 CFR 读入内存。

```bash
python - "$output_dir" <<'PY'
import sys
from pathlib import Path
import h5py

def show(name, item):
    if isinstance(item, h5py.Dataset):
        print(f"  {name:<50} {item.shape}  {item.dtype}")

files = sorted(Path(sys.argv[1]).glob("*.h5"))
if not files:
    raise FileNotFoundError("No HDF5 snapshots found")
for path in files:
    print(path.name)
    with h5py.File(path, "r") as f:
        f.visititems(show)
PY
```

先比较 `/topology` 下的 UE 坐标，再看 `/linkParams` 和 `/clusterParams`，最后对齐活动链路映射与 CIR/CFR。文件按字符串排序时，TTI 10 可能排在 TTI 2 前面。做时序分析前要依据真实 TTI 数值重新排序。

### MATLAB 和 Octave 用 MEX 获取 CIR

可以保留 MATLAB 中已有的接收机或感知算法，将信道生成部分替换成 MEX 网关。官方安装指南列出 MATLAB R2022b 或更高版本，或 GNU Octave 6.x 及更高版本，并要求相应的开发工具。Octave 需要 `mkoctfile`。这里还需要可用的原生 CUDA 构建环境和兼容 GPU。

在组件根目录构建并选用一种运行环境。

```bash
export GPU3GPPCHAN_STANDALONE_BUILD_DIR="$PWD/build.$(uname -m)"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
bash tooling/build.sh --matlab --cuda-archs native
export LD_LIBRARY_PATH="$GPU3GPPCHAN_STANDALONE_BUILD_DIR/src:$CUDA_HOME/lib64:/usr/local/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ls "$GPU3GPPCHAN_STANDALONE_BUILD_DIR"/matlab/mex_{sls,tdl,cdl}_chan.mex*

# 根据实际构建的 MEX 类型选择其中一条
# matlab/run_matlab.sh --interactive
# octave --path "$GPU3GPPCHAN_STANDALONE_BUILD_DIR/matlab"
```

将下列函数保存为 `inspect_tdl_cir.m`。用函数作用域的 `onCleanup` 管理句柄，即便中途检查失败，退出函数时也能释放通道对象。

```matlab
function [cir, info] = inspect_tdl_cir()
    root = getenv('GPU3GPPCHAN_STANDALONE_BUILD_DIR');
    assert(~isempty(root), 'Missing build directory');
    addpath(fullfile(root, 'matlab'));
    assert(exist('mex_tdl_chan', 'file') == 3, 'Missing MEX gateway');
    h = mex_tdl_chan('create', 1, 1, 4, 4, 'A', 30, 5, 30e3, 0);
    cleanup = onCleanup(@() mex_tdl_chan('destroy', h));
    [cir, info] = mex_tdl_chan('run', h, 0.0);
    assert(numel(cir) == info.cirSize);
    assert(all(isfinite(cir(:))));
    fprintf('Links=%d, BS=%d, UE=%d\n', info.nLink, info.nBsAnt, info.nUeAnt);
    disp(size(cir));
end
```

MEX 的 CIR 逻辑维度为 `[tap, bs_ant, ue_ant, batch, link]`。需要按指定信道响应再去处理信号。Python 的 `FadingChannel.run()` 已经接受了发送网格并返回接收网格，这两种输出不能直接逐元素比较。

MEX 句柄应在 MATLAB 或 Octave 主线程调用。NVIDIA 的[教程验证记录](https://docs.nvidia.com/aerial/gpu3gppchan/tutorials/matlab)使用了 Octave，MATLAB 运行时另需验证。若计划部署在 Linux ARM 平台，还应先确认 MATLAB 或 Octave 运行时、MEX 编译器和链接依赖在目标架构上的可用性。

<a id="vectors"></a>

## 28　把 LLS 的测试向量交给 cuPHY

信道库导出的 HDF5 主要回答传播状态是否正确。接收机回归还要给定发送载荷、接收网格、控制参数和预期输出。以下命令切回 LLS 项目环境。

前面自定义的 24 PRB 链路适合观察接收机。下面切换到官方目录用例 **PUSCH TC7202**，专门了解测试向量（Test Vector，TV）如何生成和使用。它有独立的配置和用例身份，不能把前面的 9,480 bit 或 3.25 dB 当作它的默认参数。

### 生成一个已有用例

TC7202 适合第一次尝试，因为它避开了 TC7201 所需的二进制采集文件。按[官方生成指南](https://docs.nvidia.com/aerial/lls/test-vectors/generation)，从已激活的 LLS 环境执行以下命令。

```bash
python -m aerial_lls.test.testCompGenTV_pusch 7202 \
  --mode genTV --output-root results/tc7202 --device cpu
```

该入口会在 `results/tc7202/GPU_test_input/` 下生成三份 HDF5。文件名中的 `s0` 代表时隙 0，`p0` 是这里的 PDU 序号。这个入口有意省略 `Cfg_7202.yaml`。

| 文件 | 主要内容 | 对照时先看什么 |
|---|---|---|
| `TVnr_7202_PUSCH_UE_CUPHY_s0p0.h5` | UE 发送参数、有效载荷和频域网格 | `x_payload_tb0`、`X_tf` |
| `TVnr_7202_PUSCH_gNB_CUPHY_s0p0.h5` | gNB 接收网格、信道估计、均衡与译码参考 | `DataRx`、`reference_H_est0`、`reference_X_est0` |
| `TVnr_7202_gNB_FAPI_s0.h5` | 小区、调度 PDU、预期接收指示等集成测试记录 | `Cell_Config`、`nPdu`、`PDU1`、`IND1` |

### 先检查存储格式，再读数值

下面的代码只读取元数据，不把所有数组载入内存。将其保存为 `inspect_tv.py`，运行 `python inspect_tv.py`。

```python
from pathlib import Path
import h5py

root = Path("results/tc7202/GPU_test_input")
files = sorted(root.glob("TVnr_7202_*.h5"))
if len(files) != 3:
    raise RuntimeError(f"Check output path and emitter inventory: {files}")


def show(key, item):
    if isinstance(item, h5py.Dataset):
        print(f"  {key}  shape={item.shape}  dtype={item.dtype}")


for file in files:
    print(file.name)
    with h5py.File(file, "r") as hf:
        hf.visititems(show)
```

第一次做数值比对时，建议按下面的顺序排查。

1. **发送真值。** 从 UE 文件拿到 `x_payload_tb0` 和 `X_tf`，确认载荷、资源映射和 PDU 身份。UE 文件中存放的是发送比特。
2. **接收输入。** 确认 `DataRx` 的复数存储格式、轴顺序和数值尺度。该示例使用结构化的半精度复数存储，不能直接按普通 `complex64` 数组解释。
3. **信道估计与均衡。** 先比较 `reference_H_est0`，再比较 `reference_X_est0`。前者是参考接收机估出来的信道。如果它被当成真实传播信道，测出来的只是新算法与参考算法之间的差异。
4. **软比特与译码。** 检查 `reference_eqOutLLRs0` 和 `reference_rmOutLLRs0` 的处理位置、符号约定和排列，最后再看 LDPC 迭代次数、误码状态及译码结果。
5. **接口语义。** FAPI 文件所记录的上行载荷取自接收机的实际译码输出。CRC 失败时，它完全可能与 UE 发出的比特不同。应把载荷和状态一起核对。

这五步可以缩小故障范围。假如两个实现的均衡符号已经一致，差异最早出现在软比特，那么优先检查 LLR 的正负约定、缩放和比特顺序，会比反复修改信道估计器更有效。具体字段见 [cuPHY TV](https://docs.nvidia.com/aerial/lls/test-vectors) 与 [FAPI TV](https://docs.nvidia.com/aerial/lls/test-vectors/fapi)。

### 独立检查发射端

具备 MATLAB R2026a、5G Toolbox 和相应许可证时，可以对 TC7202 单独执行发射端比较。按 [SDK 说明](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/simulators/lls)建立单独的 MATLAB Engine 环境，运行比较时仍保留 LLS 主环境。

```bash
tools/setup_matlab_engine_venv.sh
python -m aerial_lls.test.testCompGenTV_pusch 7202 \
  --mode testCompliance --compliance-backend matlab \
  --execution exact --noise-backend threefry --precision fp64 --device cpu \
  --output-root results/tc7202-matlab --output results/tc7202-matlab.log
```

这个 PUSCH 比较器使用相同的载荷和解析后的配置，比较两端的复数发送网格。按[当前判据](https://docs.nvidia.com/aerial/lls/test-vectors/compliance)，形状对齐后，各元素绝对误差之和需要满足

$$
\sum_i \left|X_i-X_{\mathrm{MATLAB},i}\right| < 10^{-4}.
$$

该阈值用于这一个数值比较器，与无线发射机的 3GPP EVM 指标含义不同。日志若显示跳过、许可证不可用或 Engine 启动失败，应将本轮标记为未完成比较。

<a id="ai"></a>

## 29　替换 AI 估计器，再检验原有抽象

接收机模型的改动可能改变估计误差、均衡噪声和软信息。先对同一份输入比较候选模型，再确认原来的曲线是否还适用。

假设研究目标是用一个 PyTorch 模型改进 PUSCH 信道估计。最容易解释结果的实验方式，是尽量保留相同的导频提取、均衡、软解调和译码过程，只替换信道估计环节。

Aerial LLS 提供了 `gen_ml_tv_pusch`。它在目录用例上调用自定义估计器，继续生成原有格式的 cuPHY 和 FAPI 文件。第一次调试可以先运行仓库自带的最近邻插值示例，确认维度、幅度和存储路径。该示例无需训练权重，使用 TC7201，需先获取 Git LFS 文件。

```bash
# 在 simulators/lls 下执行，子 Shell 返回后工作目录保持不变
(cd "$(git rev-parse --show-toplevel)" && git lfs pull)
python -m ml.chest.example.generate \
  --output-dir results/tc7201-interpolation --device cpu
```

### 最容易出错的是输入输出坐标

[自定义 ML 接口](https://docs.nvidia.com/aerial/lls/test-vectors/ml)要求回调签名为 `estimate(ls_pilots, *, config)`。接收机先对 DM-RS 解扰并完成正交覆盖码合并，然后把某一个 DM-RS 位置的复数 LS 估计交给模型。

| 项目 | 接口约定 | 用 24 PRB、1 层、4 接收天线、273 PRB 网格举例 |
|---|---|---|
| 输入 | `[6 × n_prb, n_layers, n_rx]` | `[144, 1, 4]` |
| 输出 | `[n_rx, n_layers, n_subcarriers]` | `[4, 1, 3276]` |
| 有效频域宽度 | `12 × n_prb` | 288 条子载波 |
| 分配外区域 | 复数零填充 | 其余 2,988 条子载波置零 |

上表最后一列仅做维度推算。TC7201 具体使用的尺寸要从传入的 `config` 和实际张量读取。若分配起点字段是 `start_prb_one_based`，则输出中的零基子载波起点为 `12 * (start_prb_one_based - 1)`。对第一个 PRB 开始的分配，错一位就会使整段信道估计偏移 12 条子载波。

返回值还要保留输入的设备和复数数据类型，保证所有元素有限，并恢复均衡器所需的物理幅度。神经网络若对输入做了幅度归一化，输出端必须明确如何恢复尺度。模型只输出分配内的 288 个估计值时，应在接口适配层完成全带宽填充。

### 设立内置基线，再比较候选模型

目前这条自定义路径限定为单 UE、无 HARQ、Type 1 且 maxLength 为 1 的 DM-RS，不启用变换预编码或逐 PRG 信道估计。若存在多个 DM-RS 位置，回调会逐位置执行。自定义回调走 prepared Python 接收路径，不能强制要求 CUDA Graph。常规时延估计与补偿也会被绕过，结果里报告的零时延不能解释为物理传播时延为零。

下面的函数可保存为 `compare_estimator.py`。模型加载和权重管理由调用方完成，将符合上述接口的函数或已加载模型的 `model.estimate` 传入即可。基线和候选结果使用不同目录，避免同名文件互相覆盖。

```python
from aerial_lls.regression.ml_tv_generators import gen_ml_tv_pusch


def emit_pair(estimator, device="cpu"):
    if not callable(estimator):
        raise TypeError("Expected estimate(ls_pilots, *, config)")
    for name, args in (("baseline", {}), ("candidate", {"channel_estimator": estimator})):
        tv = gen_ml_tv_pusch(7201, device=device,
                             output_dir=f"results/tc7201-{name}", **args)
        for path in tv.paths:
            print(name, path)
```

候选目录中的 `generation.json` 记录基础用例、变体和回调名称。模型权重版本、归一化参数和代码提交仍需自行保存。对于下行波束赋形，另有 `gen_ml_tv_bfw`，其输入按 PRG、天线、层排列，输出按天线、层、PRG 排列，还要满足功率归一化约束。

同一个 TC7201 多跑几遍依旧使用该用例规定的载荷和无线输入。做算法回归时，这正是我们所需要的可重复性。构建训练集时，则应另外设计独立的信道实现与数据划分，明确输入是 LS 观测还是接收 IQ，标签是真实信道还是教师算法的输出。相关时隙和同一组重传应放在同一个数据划分中，防止验证集出现训练阶段已经见过的信道。

回到 24 PRB 的链路，0.25 dB 在这组试验里改变了 31 个传输块的译码结果。若要验证一个新估计器能否带来类似收益，最值得保留的是那张按种子配对的转移表。把横纵轴从两个 SNR 点换成基线接收机和候选接收机，保持接收输入一致，就能同时数出新算法救回了多少块，又让多少原本能通过的块失败。

假如两种算法的平均 BLER 恰好一样，但失败的块并不相同，曲线会重叠，转移表却会告诉你下一步该检查哪些样本。沿着这些样本回到 DM-RS、均衡符号和 LLR，再用独立数据和目标硬件检验结论，这就是链路级仿真对接收机研发最有用的地方。

### 把接收机收益传递给调度器前，再做一次盲测

将保留的落点按速度、时延扩展和接收功率分组。在每组内分开记录基线与候选的实测失败数，并用冻结的原抽象逐块预测。对一组 $n$ 个块，把预测概率相加得到预计失败数 $E$，用实际失败数 $O$ 与它比较。若两种接收机的 $O-E$ 长期偏向不同方向，应为候选方案单独检查曲线和校准参数。若只有高速组明显偏离，应先检查时间选择性及反馈假设。

让 SLS 在同一套旧表上跑两次，却只改了线下 LLS 的 Python 回调，系统仿真器不会获知接收机变化。特别是上行估计器的收益，需要在方向匹配的系统路径或真实上行链路中验证。将它直接写成下行 PDSCH 的固定 dB 增益，会跳过这一步。

<a id="isac"></a>

## 30　切换到通感一体化时要保留什么

### 把空中通信终端和感知目标分开

无人机携带 5G 模组接入基站时，它是通信 UE。基站发射信号、接收无人机反射并尝试估计距离和速度时，它是感知目标。两者可以出现在同一个物理场景，软件中的配置对象却不同。

目前 [ISAC 用户指南](https://docs.nvidia.com/aerial/gpu3gppchan/user-guide/integrated-sensing-and-communications)支持一座收发同址的感知小区、UAV 目标以及背景回波，执行路径为 **CPU**。双站感知、其他感知目标类型、单站感知中的天线虚拟化和 GPU 感知执行均未开放。

以 [Phase 2 目标配置文件](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/channels/gpu3GPPChan/config/statistic_channel_config_isac_phase2.yaml)为起点，可以分别构建目标、背景和混合三种实验。下表列出需要修改的字段，其他拓扑与阵列设置保留原完整 YAML。

| 实验 | `isac_type` | `isac_disable_background` | `isac_disable_target` | `simulation.cpu_only_mode` |
|---|---:|---:|---:|---:|
| 只看目标 | 1 | 1 | 0 | 1 |
| 只看背景 | 1 | 0 | 1 | 1 |
| 目标与背景共同存在 | 1 | 0 | 0 | 1 |

前三个字段位于 `system_level`。目标数量由 `n_st` 指定，`st_target_type=0` 选择 UAV。目标路径包含从发射机到无人机再返回接收机的传播，以及雷达散射截面（RCS）的影响。背景路径来自周围环境。上述 Phase 2 目标配置采用 6 GHz、目标高度 200 m、水平速度为零，适合先核查目标通道。要研究运动目标，还需另设速度和足够长的观测时间。

对单站、窄带、径向运动的理想目标，往返时延与多普勒频移幅值近似为

$$
\tau=\frac{2R}{c},\qquad |f_D|=\frac{2|v_r|}{\lambda}.
$$

例如斜距 300 m，往返时延约 2 μs。在 6 GHz、径向速度 10 m/s 下，多普勒频移幅值约为 400 Hz。这是一个独立的物理量级检查。目标的安装高度不能直接当作斜距，水平速度也不能直接当作径向速度。

继续做距离–多普勒处理时，应该先用单独的目标通道验证距离轴和速度轴，再用纯背景统计虚警，最后在混合场景中测检测概率。还要保留跨时隙相位，不能把每个时隙的独立新信道直接拼成相干观测。库负责提供传播响应，检测、杂波抑制和轨迹跟踪需要由感知应用实现。

### 为什么通信抽象不能直接交给感知处理

把 192 个频点压成一个有效 SINR 后，既不能恢复频率相位斜率，也不能从连续符号估计多普勒。若计划同时研究通信与感知，应在形成抽象量之前保留所需的复数观测、时间戳、频率坐标和发射参考。通信分支继续统计交付与重传，感知分支在相同观测窗内报告检测概率、虚警和参数误差。只有两条分支都写清资源占用，才有条件讨论分配更多探测资源的通信代价。

<a id="lab"></a>

## 31　从算法实验到 4T4R 基站

如果目标是评估一项新的调度算法或波束选择策略，建议把第一次实验拆成下面四组，每组只改变一类条件。

| 实验 | 固定项 | 改变量 | 重点观察 |
|---|---|---|---|
| 调度公平性 | 同一批落点、相同 CSI 和 HARQ | `greedy` 的 `pf_exponent` 取 0、0.5、1 | 小区平均吞吐量、UE P5、Jain 指数 |
| 反馈老化 | 同一帧结构、速度和阵列 | 选择与帧结构相容的 CSI-RS 或 SRS 更新周期 | 反馈历史、初传结果、重传资源和交付量 |
| 帧结构 | 下行占比、SRS 偏移和业务量 | `DDDSU` 与 `DDDDDDSUUU` | 重传等待、低速用户和文件完成时延 |
| 数值精度 | 射频与业务配置、调度算法 | PRBG、PRB、子载波采样 | 算法排名是否改变、内存和耗时 |

如果最后要把新算法用在 DGX Spark 或 GH200 搭配 WNC R1220 的实验平台上，可以围绕四个连续的问题安排验证。下表是建议的实验方案。

| 阶段 | 操作 | 进入下一阶段前应能回答的问题 |
|---|---|---|
| 链路级仿真 | 从 AWGN 单层四接收开始，再扩展到受支持的 TDL 用例 | 哪类信道、哪段 SNR、哪些 MCS 上的 BLER 改变了？ |
| 离线数值比对 | 固定用例、输入和接收机设置，对照 cuPHY 中间结果 | 首个显著偏差出现在信道估计、均衡、软比特还是译码？ |
| 目标平台计时 | 通过 `genPerfPattern` 等工具准备时隙负载，在实际平台运行接入了候选实现的 cuPHY | 加入模型后，高负载时的处理时延和超时次数是否满足系统要求？ |
| 射频与空口验证 | 固定 UE 能力、频宽、TDD 配比和尽可能一致的调度条件，分别记录射频线缆与 OTA 表现 | 初传 BLER、HARQ 重传率、有效吞吐量和稳定性是否同步改善？ |

把 `RadioUnit` 写进仿真配置后，仍需在真实平台上单独验证 O-RAN 7.2x 前传、eCPRI 收发、PTP/SyncE、射频增益和收发窗口。生成带有自定义信道估计结果的 HDF5，也不会自动把 Python 模型安装到实时 cuPHY 中。部署阶段还要落实模型推理、数据布局、内存管理和时隙调度。

在实际测量中，尤其要区分调度器自适应和接收机改进。同一台 UE 在信道改善后可能被分配更高 MCS，此时 BLER 变化不大，吞吐量却提高了。比较两次实验时，可以先锁定或按 MCS、PRB 数和层数分组查看初传 BLER，再观察开启自适应调度后的有效吞吐量。这两组数据分别说明接收机本身和整个系统发生了什么变化。

### 对齐功率与实时约束

从仿真走向真实 4T4R O-RU 时，有三件事值得提前核对。

**先标定发射功率。** `Phy.tx_power_dbm` 表示天线增益之前、跨所有端口和可用子载波的整小区传导功率。假设某台设备的规格明确写着每路 24 dBm，四路等功率同时发射，功率和约为 $24+10\log_{10}4=30.02$ dBm。若规格写的是整机合计 24 dBm，就不能再加 6.02 dB。实际还要确认测量带宽、占空比与增益口径。

**再对齐可观测指标。** 对 DGX Spark 或 GH200 搭配 WNC R1220 的实验，可以按相同 MCS、PRB 数、层数和时间窗整理实测数据，先看初传 BLER、重传比例和有效载荷，再比较用户速率分布。不要拿系统级模型中的几何 SINR 直接替代 UE 报告的 CQI 或均衡后 SINR。跨层比较还需扣清协议开销，避免把应用层测速与物理层有效载荷混在一起。

**最后验证实时性。** 如果学习型策略依赖全网即时信道矩阵，需要先确认真实基站能否在调度截止时间之前获得这些信息。只使用现场可获得的 CSI、队列和调度历史再跑一次，对比两次收益，就能看出多少优势依赖理想观测。随后在目标平台测量推理、数据搬运和时隙处理延迟。O-RAN 前传接入、时钟同步和实时策略部署仍需在真实基站平台上单独完成。

现场对照有个容易忽略的困难。真实基站给出的通常是带噪声、经过插值或平滑的信道估计 $\widehat H$。若直接拿它与仿真里无噪声的 $H$ 比较，可能把接收机本身的平滑效果误判成传播环境更平坦。更稳妥的做法是将模拟信道投影到同样的参考信号位置，加入可比的噪声和估计处理，再比较统计分布。公共定时偏移、残余频偏和不同频率坐标也要一并对齐。

<a id="debug"></a>

## 32　用 SRS、调度和 CRC 记录追查异常

### 让仿真与 4T4R 现场数据能对上

设想一次 n78 走测。终端从基站正前方沿走廊走到拐角，进入另一个房间，业务速率突然下降。现场能拿到调度、CRC、SRS 信道估计和按秒统计的吞吐量。工程师想知道，应优先调整波束、替换接收机，还是改变反馈周期？

先把时间轴接起来。若采集采用常见的 10 bit 系统帧号和 30 kHz SCS，每帧 20 个时隙，单用 `SFN × 20 + slot` 大约 10.24 秒就会重复。一个两分钟路测里会出现多次重复值。建议附加连续时间戳和回绕次数，排序后再关联。接收侧处理完成时刻还要与它所对应的无线发送时隙分开。若一条记录跨了回绕边界，不加区分就会算出负延迟。

| 采集对象 | 建议保存的最小字段 | 可以对照的位置 |
|---|---|---|
| 射频及同步 | 时钟参考、失锁或跳变、端口映射、增益、功率、前传丢包和迟到计数 | 判断是否有仿真未建模的硬件异常 |
| 信道观测 | 小区、终端匿名标识、天线端口、参考信号、频点坐标、时间、复系数、噪声估计 | gpu3GPPChan 经过相同采样与估计处理后的统计量 |
| 每次传输 | 方向、帧、时隙、PRB 起点和数量、层数、MCS 表与索引、TBS、RV、HARQ 身份、CRC | LLS 同类分配、码块长度和接收机表现 |
| 反馈与调度 | CSI 或 SRS 测量时间、报告可用时间、调度生效时间、同组用户、资源分配 | SLS 的报告年龄、分配与干扰历史 |
| 业务 | 时间窗、到达量、确认的唯一载荷、排队量、完成文件数 | SLS 的成功交付和业务缓存 |

这些是建议在各观测点整理的字段，不同版本的导出接口覆盖范围不同。某些硬件只提供汇总的信道质量，无法恢复所有复数系数。缺少的观测应标记为缺失，不要用后验估算值冒充调度器当时已经知道的量。

### 从现场估计反推频率相关性

对同一端口和一段近似平稳的测量，在有效导频位置上按真实频率间隔配对。记每对观测为 $x_i=\widehat H(f_i)$、$y_i=\widehat H(f_i+\Delta f)$。使用归一化互相关估计

$$
\widehat\rho(\Delta f)=
\frac{\sum_i x_i^*y_i}
{\sqrt{\sum_i |x_i|^2\,\sum_i |y_i|^2}}.
$$

若 SRS 是梳状采样，序列下标差 1 对应的是相邻已观测导频的距离。以梳齿间隔 2、30 kHz SCS 为例，数组中相隔 6 个观测点已经跨过 360 kHz。若把索引直接乘以 30 kHz，整条相关曲线的频率轴会缩短一半。跨跳频、跨不连续 PRB 或跨端口时，必须按绝对频率重新配对。

先同时绘制相关幅值和相位，再分别查看不同接收功率区间。残余公共时延会造成相位随频率旋转。独立估计噪声常常抬高分母，平滑插值又可能增强相邻频点的表观相关性。只看其中一条曲线，很可能把接收处理误认为多径变化。可以在仿真中依次计算无噪声信道、稀疏导频、加噪 LS、经过同类平滑的估计四个版本，找出最早与实测趋势分开的步骤。

这里还有一道方向边界。用基站的上行 SRS 与下行结果做对照，首先要确认 TDD、收发链校准、端口映射、时间间隔和阵列方向。即使传播介质近似互易，射频链误差和调度时延仍会改变可用的下行预编码信息。设备若只能提供上行 PUSCH CRC，就把结论限定在上行接收，另行收集下行的 ACK/NACK 与业务交付。

### 沿着第一个异常向下排查

| 观察到的矛盾 | 最先进行的对照 | 对照通过后再看 |
|---|---|---|
| 同一位置的 CFR 相位斜率不同，模值很接近 | 用单径和已知延迟核对频率起点、符号约定、公共定时偏移 | 参考信号处理、残余频偏和多径 |
| 信道 NMSE 改善，CRC 却没有改善 | 按相同分配重放同一份 IQ，查看数据 RE 上的 EVM 与 LLR | 软信息尺度、译码工作点、错误集中位置 |
| 24 PRB 上行曲线比 16 PRB 系统表提前多个 dB | 区分每支路输入 SNR 和合并后 SINR，核对数据预算和曲线键 | 阵列增益、估计误差与上下行代理适用性 |
| 平均接收质量相同，调度吞吐量明显不同 | 检查组内 SINR 起伏、有效 SINR 和资源覆盖 | 报告老化、配对、重传与队列 |
| 初传 BLER 基本不变，速率提高 | 比较按 MCS 和层数分组后的分配次数与 TBS | 外环是否把接收增益转化成更高码率 |
| 总交付量相近，低速用户恶化 | 列出在两组中失去调度机会的相同 UE | 公平性历史、资源连续性、深衰落与反馈缺失 |
| 纯仿真正常，接 O-RU 后突然大量 CRC 失败 | 先对齐无线时隙与迟到、丢包、同步、射频饱和计数 | 排除基础设施问题后再拟合信道模型 |
| 离线 GPU 平均耗时良好，在线偶发超时 | 在真实负载下分开记录入队、搬运、执行和等待 | 高分位尾延迟、资源争用、前传窗口与调度截止时间 |

回到走廊拐角的例子，若实测功率突降，相关性变化很小，先补足遮挡和链路预算。若功率尚可，频率相关性快速下降，而导频插值后的 EVM 明显恶化，优先在 LLS 重放相应的多径与估计条件。若接收端质量仍然好，但报告年龄增大、调度反复选中过时的配对，则在 SLS 单独修改反馈周期。每项修改都对应一条可以被数据否定的假设。

<a id="end"></a>

## 33　最后，这组资源该分给谁

开篇那 16 个 PRB，按当时的规则应当分给 A。知道全部频点时，A 的预计成功率接近 96%，B 只有约 21%。但如果把问题改成长期比例公平，让 B 已经很久没有获得服务，或者把这两个用户置于不同的业务期限下，正确选择可能再次改变。这次改变来自优化目标，与最初那次漏看频率起伏应该分别解释。

一套可复查的 Aerial 实验，最终应该能从某个用户的业务结果反向追到一次资源分配，从那次分配追到调度器当时能看见的 CSI，再追到接收后的 SINR、所查的码块曲线和产生它的传播条件。如果其中某一级无法回放，就从那里开始补记录。

工程上最值得留下的往往是三类样本。第一类是 3.25 dB 下只错一个比特却没通过 CRC 的块。第二类是平均 SINR 都为 9.1 dB、误块概率却分开几十个百分点的频段。第三类是样本 2752 与 2753 这样能让更密的采样偶尔做出更差选择的用户对。它们分别提醒我们检查译码边界、关注频率结构、用足够多的配对样本衡量最终收益。

<a id="refs"></a>

## 34　复现入口、源码和数据版本

### 信道建模与校准

- [gpu3GPPChan 概览](https://docs.nvidia.com/aerial/gpu3gppchan/overview.html) · [架构及 Aerial 集成](https://docs.nvidia.com/aerial/gpu3gppchan/architecture) · [功能与限制](https://docs.nvidia.com/aerial/gpu3gppchan/capabilities)
- [Python 示例](https://docs.nvidia.com/aerial/gpu3gppchan/tutorials/python) · [高层 API](https://docs.nvidia.com/aerial/gpu3gppchan/api-reference/python/wrappers) · [OFDM、衰落和噪声](https://docs.nvidia.com/aerial/gpu3gppchan/user-guide/signal-processing)
- [链路级信道](https://docs.nvidia.com/aerial/gpu3gppchan/user-guide/link-level-channels) · [系统级信道](https://docs.nvidia.com/aerial/gpu3gppchan/user-guide/system-level-channel) · [ISAC 校准](https://docs.nvidia.com/aerial/gpu3gppchan/calibration/isac)
- [配置样例目录](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/simulators/channels/gpu3GPPChan/config) · [频域处理实现](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/channels/gpu3GPPChan/python/src/gpu3gppchan/fading_channel.py) · [系统级 Python 封装](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/channels/gpu3GPPChan/python/src/gpu3gppchan/statistical_channel.py)
- [Aerial LLS](https://docs.nvidia.com/aerial/lls/overview.html) · [Aerial SLS](https://docs.nvidia.com/aerial/sls/overview.html) · [3GPP TR 38.901 V19.4.0（ETSI PDF）](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/19.04.00_60/tr_138901v190400p.pdf)

### 链路验证与测试向量

- [NVIDIA Aerial LLS 概览](https://docs.nvidia.com/aerial/lls/overview.html) · [功能支持范围](https://docs.nvidia.com/aerial/lls/capabilities) · [SDK 源码目录](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/simulators/lls)
- [安装指南](https://docs.nvidia.com/aerial/lls/installation) · [Python API](https://docs.nvidia.com/aerial/lls/experiment-api) · [命令行参考](https://docs.nvidia.com/aerial/lls/reference/commands)
- [PUSCH 接收链](https://docs.nvidia.com/aerial/lls/pusch/receive) · [单次仿真与星座图](https://docs.nvidia.com/aerial/lls/tutorials/simulation) · [BLER 曲线与原始数据下载](https://docs.nvidia.com/aerial/lls/bler)
- [MATLAB 一致性比较](https://docs.nvidia.com/aerial/lls/test-vectors/compliance) · [各测试组性能数据](https://docs.nvidia.com/aerial/lls/test-vectors/performance) · [生成测试向量](https://docs.nvidia.com/aerial/lls/test-vectors/generation) · [自定义信道估计与波束赋形](https://docs.nvidia.com/aerial/lls/test-vectors/ml)

**数据版本说明**　本文复算使用的公开 JSON 记录时间为 2026 年 11 月 26 日（UTC），其中的源代码修订标识为 `25fcf3252fba210f71d10e57a006e43564678e78`。这是公开试验保留的版本信息。使用新版 SDK 复现时，建议一并记录本地 Git 提交、依赖锁文件、场景 YAML、执行设备与每个种子的输出。

### 物理层抽象与系统仿真

- [LLS 原生 UMa 与统计检验](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/lls/docs/UMa.md) · [曲线生成与 β 校准](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/lls/docs/phy_abstraction_workflow.md) · [SLS 物理层表目录](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/simulators/sls/src/aerial_sls/phy/tables)
- [NVIDIA Aerial SLS 概览](https://docs.nvidia.com/aerial/sls/overview.html) · [源码目录](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/simulators/sls) · [快速安装](https://docs.nvidia.com/aerial/sls/quickstart)
- [参数与默认值](https://docs.nvidia.com/aerial/sls/parameters) · [Python 公共 API](https://docs.nvidia.com/aerial/sls/reference/public) · [结果字段定义](https://docs.nvidia.com/aerial/sls/reference/results)
- [多小区 FDD 教程](https://docs.nvidia.com/aerial/sls/tutorials/walkthrough) · [TDD、CSI-RS 与 SRS 教程](https://docs.nvidia.com/aerial/sls/tutorials/baseline_scheduler) · [业务到达与缓存](https://docs.nvidia.com/aerial/sls/guide/traffic)
- [物理层抽象原理](https://docs.nvidia.com/aerial/sls/guide/phy) · [EESM 实现](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/sls/src/aerial_sls/phy/eesm.py) · [曲线重建](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/sls/src/aerial_sls/phy/awgn_curves.py) · [传输块与码块计算](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/sls/src/aerial_sls/phy/segmentation.py)
- [GPU 与 CPU 性能分解](https://docs.nvidia.com/aerial/sls/performance/profiling) · [多种规模的性能测试](https://docs.nvidia.com/aerial/sls/performance/scaling) · [仿真结果与绘图](https://docs.nvidia.com/aerial/sls/guide/results)

### 复现实验前的版本检查

本文采用 26-3 官方说明作为产品背景，文中指向 `main` 的源码链接会随开发变化，未将所有主分支接口视为 26-3 固定标签的组成部分。复现实验应记录 SDK 提交、各项目的锁文件、信道组件版本与实际加载的表。离线计算使用 Python 3.12 和 NumPy 2.3.5。逐块试验采用公开记录复算，未在本环境重新运行 NVIDIA 的完整 PHY 和网络仿真。
