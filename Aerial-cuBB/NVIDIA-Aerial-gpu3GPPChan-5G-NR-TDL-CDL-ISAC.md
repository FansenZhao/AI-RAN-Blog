# 16 个 PRB 共用一个信道样点，误差有多大？深入 NVIDIA Aerial gpu3GPPChan

**从 TDL-A 的 23 条路径出发，理解 5G NR 信道生成、多天线阵列、移动性与通感一体化仿真**

2026 年 12 月 23 日 · NVIDIA Aerial CUDA-Accelerated RAN 26-3 · 3GPP TR 38.901 · CUDA / Python / MATLAB

在上一篇 Aerial SLS 实验中，100 MHz、30 kHz 子载波间隔的下行网络，按 16 个 PRB 一组调度。若每组只保留一个信道样点，272 个调度 PRB 就只需 17 个频域样点。若细化到每条子载波，同样一段频谱需要 3,264 个样点。

两者的样点数相差 **192 倍**。省下的显存很好算，丢掉了多少传播细节却很难从吞吐量报表中看出来。

先给出一个可以独立复算的例子。采用完整 TDL-A 功率时延谱，RMS 时延扩展设为 100 ns。用每组中间偏高的一条子载波上的复信道系数代表整组，组宽从 1 个 PRB 增至 16 个 PRB，理论归一化均方误差从 **−21.16 dB 上升到 −2.21 dB**。同样使用 16 个 PRB，把时延扩展缩短到 30 ns，误差又变成了 −8.36 dB。

这三个数字描述的是一种明确的频域近似误差。它们不能直接换算成吞吐量损失，也不能当成 NVIDIA 库的数值误差。要理解区别，需要看清信道库到底生成了什么，以及接收机和调度器怎样消费这些数据。

本文从这个问题出发，沿着 [gpu3GPPChan 官方文档](https://docs.nvidia.com/aerial/gpu3gppchan/overview.html) 和 [Aerial SDK 源码](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/simulators/channels/gpu3GPPChan)，完成三件事。

1. 从功率时延谱推导频域相关性，用 32,768 组随机信道验证分组误差。
2. 通过 Python、C++ 与 MATLAB/Octave 接口，说明怎样生成和检查 TDL、CDL 和多小区信道。
3. 结合 NVIDIA 的 GH200 测量与分布校准结果，判断哪些近似适合当前实验，哪些需要重新验证。

> **复现范围**　文中的解析计算和 NumPy 随机实验已经实际运行。GPU、MEX 和 Aerial 多小区示例依据公开接口编写，本文环境未运行这些原生程序。后文引用的 GH200 耗时和校准数据均来自 NVIDIA，分别标注了对应条件。

## 一、Aerial 的三个仿真组件分别解决什么问题

如果把一段 UE 上行数据送入基站接收机，可以在三个地方观察它。先看无线传播怎样改变信号，再看接收机能否恢复原始比特，最后看多个用户争用资源时谁获得了服务。

| 组件 | 它负责的计算 | 比较有用的观测量 |
|---|---|---|
| **gpu3GPPChan** | 建立传播状态，生成随时间变化的多径信道，也可对输入信号施加衰落和噪声 | 路径损耗、时延、CIR、CFR、经过信道的 IQ |
| **Aerial LLS** | 对具体链路执行物理层处理和验证 | 信道估计误差、均衡符号、错误比特、BLER、测试向量 |
| **Aerial SLS** | 在多小区中组合信道、反馈、调度、业务、接收与重传 | 每个 UE 和小区的吞吐量、调度历史、公平性、缓存 |

三者之间有明确的接口，也保留了各自的实现路径。按[官方架构说明](https://docs.nvidia.com/aerial/gpu3gppchan/architecture)，LLS 的常规 UMa 采样以及 TDL/CDL 基础计算使用原生 PyTorch。它在 UMa 对照验证、物理层抽象校准等选定流程中调用 `gpu3gppchan.StatisticalChannel`。看到 LLS 在 GPU 上运行，不能据此判断所有信道都由这个 CUDA 库生成。

SLS 则把 `gpu3gpp` 作为可选的信道后端。在当前公开的 [SLS 信道接口](https://docs.nvidia.com/aerial/sls/guide/channel)中，UMa 可以选择原生 PyTorch 或 GPU3GPP，UMi 需要 GPU3GPP。底层信道库还实现了 RMa 和 SMa，能否从上层直接选择，要看对应仿真器公开的参数。

```mermaid
flowchart TD
    A["链路配置与发送信号"] --> B["TDL / CDL"]
    C["站点、终端、阵列与移动轨迹"] --> D["UMa / UMi / RMa / SMa"]
    B --> E["CIR、CFR 或经过衰落的信号"]
    D --> F["传播状态与选定链路的 CIR / CFR"]
    E --> G["cuPHY 接收机与链路测试"]
    F --> H["SLS 或 cuMAC 调度实验"]
    F --> I["LLS 的 UMa 验证与校准"]
    C --> J["单站 UAV 目标与背景信道"]
    J --> K["应用侧的感知处理"]
```

做真实基站研发时，源码里有两组值得看的调用点。`cuPHY/examples/gen_pusch_bler_curve` 等例子把衰落、OFDM 和噪声放在接收机前面。`cuMAC/examples/network.cu` 及多小区 MU-MIMO 调度例子则用信道信息研究资源分配。信道库不会替这两类应用决定哪一个传输块译码成功，或者哪个用户取得了更高吞吐量。

## 二、先读懂 CIR 和 CFR，再选择接收机输入

### 2.1 同一组多径的两种表达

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

这里的 100 ns 是两条等功率路径的**相对时延**，对应 RMS 时延扩展为 50 ns。下节的 100 ns 则是整个 TDL-A 功率时延谱的 RMS 时延扩展。二者不能直接互换。

### 2.2 放到 100 MHz NR 载波上

| 参数 | 本文使用的配置 | 对信道处理的影响 |
|---|---:|---|
| 子载波间隔 | 30 kHz | 正常 CP 下每时隙 0.5 ms |
| FFT 长度 | 4,096 | 对应 122.88 MS/s 的采样率 |
| 采样间隔 | 约 8.138 ns | 决定整采样点时延的量化粒度 |
| 载波资源网格 | 273 PRB，3,276 条子载波 | 占用带宽 98.28 MHz |
| 每组 16 PRB 且只保留完整组 | 17 组，272 PRB | 对应 SLS 例子中的 3,264 条调度子载波 |
| 每时隙 OFDM 符号数 | 14 | 可比较逐符号与逐时隙更新的差别 |

MIMO 场景还要保留天线维度。对一个频点，$\mathbf H$ 的行对应接收端口，列对应发射端口。若有效发射端口数为 64、接收端口数为 4，则每个频点有 256 个复数系数。把端口和空间层混为一谈，后续计算预编码矩阵时就会出错。

### 2.3 频域乘法什么时候不够用

当循环前缀足够、符号内信道变化可以忽略等条件成立时，单个频点可以近似写成

$$
\mathbf y_k=\mathbf H_k\mathbf x_k+\mathbf n_k.
$$

用它比较信道估计器、均衡器或多天线处理，计算很高效。若研究高速移动造成的符号内变化、载波间干扰（ICI）或跨符号泄漏（ISI），则要检查时域波形与信道处理链能否表示目标效应。[链路级指南](https://docs.nvidia.com/aerial/gpu3gppchan/user-guide/link-level-channels)明确指出，频域处理不建模 ICI 和 ISI。逐 OFDM 符号刷新 CFR 也无法自动补回符号内部的变化。

## 三、TDL 和 CDL 怎么选

### 3.1 同一个 A、B、C、D、E 字母，信息量并不相同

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

### 3.2 K 因子决定直射与散射怎样分配功率

这里的 K 因子定义为全信道 LOS 功率与全部漫散射功率之比。若总功率归一化，线性值 $K=10^{K_{\mathrm{dB}}/10}$，则

$$
P_{\mathrm{LOS}}=\frac{K}{1+K},\qquad
P_{\mathrm{diffuse}}=\frac{1}{1+K}.
$$

当 K 为 10 dB 时，直射分量约占总功率的 90.91%。若只计算第一条路径中直射与散射功率的比值，得到的是另一种口径。库在覆盖完整 D/E 的 K 因子时还会调节时延，以保持指定的 RMS 时延扩展。很大的正 K 可能增加时延缓存需求。

### 3.3 23 条路径为什么可能只看到 15 个时延位置

完整 TDL-A 的前几条归一化时延为 0、0.3819、0.4025、0.5868。按 30 ns 缩放，第二和第三条分别位于 11.457 ns 和 12.075 ns。两者相差 0.618 ns，远小于 122.88 MS/s 对应的 8.138 ns 采样间隔。

把全部 23 条路径四舍五入到最近的整采样点后，本例只留下 **15 个不同的采样位置**。这与[官方快速入门](https://docs.nvidia.com/aerial/gpu3gppchan/tutorials/quickstart)里单天线 TDL-A 的 MEX 示例给出的 CIR 元素数相符。看到 15 时，先检查路径量化和合并，不能据此断定自己误用了简化 A30。

若启用 `fractional_delays=True`，落在相同整数采样点附近的路径仍保留各自的连续时延。CFR 直接使用连续时延计算，相应的时域处理使用 33 点 Lanczos 插值和边界补零。复核 HDF5 数据时要读取 `firDelaySamples`，只拿四舍五入后的 `firNzIdx` 重建会丢掉相位信息。

## 四、计算 16 个 PRB 共用一份 CFR 的代价

### 4.1 先定义什么叫误差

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

### 4.2 用 Python 标准库计算 15 组配置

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

### 4.3 计算结果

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

### 4.4 用 32,768 组独立随机信道交叉验证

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

## 五、安装 gpu3GPPChan 并运行第一条链路

### 5.1 分清 SDK、源码和预编译包版本

这三个版本号的作用不同。本文对应 Aerial 26-3 的文档背景。撰写时，[PyPI 的发布文件](https://pypi.org/project/gpu3gppchan/0.1.7/)提供 `gpu3gppchan 0.1.7`，[SDK 主分支的 Python 构建文件](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/channels/gpu3GPPChan/python/setup.py)已经标为 `0.1.8`。看到源码中有新参数时，先检查已安装版本是否提供该接口。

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

### 5.2 用全 1 输入检查 TDL-A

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

一个时隙里的 14 个符号通常高度相关。就算得到 14 × 3,264 个复数，也没有获得同样数量的独立信道实现。若要对照第四节的理论均值，建议在多个独立种子上分别累计误差能量与信道能量，最后求两者之比，再转 dB。直接平均每次输出的 dB 值，会引入不同的统计权重。

### 5.3 接口返回值最容易混淆的三个地方

| 对象 | 高层接口的维度顺序 | 数据位置 |
|---|---|---|
| `freq_in` | 小区、UE、发射天线、OFDM 符号、子载波 | NumPy 或 CuPy |
| `FadingChannel.run()` 的结果 | 小区、UE、接收天线、OFDM 符号、子载波 | 与输入数组类型一致 |
| `get_channel_frequency_response()` | 小区、UE、符号、UE 天线、BS 天线、频率样点 | 主机端 NumPy `complex64` |

NumPy 输入会被复制到 GPU 处理，随后将结果传回主机。它不会把 TDL/CDL 切换为 CPU 实现。做大量模型训练或接收机仿真时，若每个时隙都将全量 CFR 读回主机，主机与设备间的传输可能成为主要成本。性能测试需把诊断数据导出与信道生成分开计时。

另一个细节是时间单位。`delay_spread` 使用纳秒，额外传播时延 `delay` 使用秒，`max_doppler_shift` 与 `cfo_hz` 使用 Hz。`tti_idx` 是非负时隙索引。高层封装依据 CP 和时隙位置计算有效 OFDM 符号的起始时间。`enable_swap_tx_rx=True` 可交换发射和接收角色，使用时要同时检查输入天线维度和信道矩阵约定。

## 六、为什么 4 × 4 MIMO 不一定能传四层数据

### 6.1 先理解阵列尺寸

高层 CDL 的 `bs_ant_size` 和 `ue_ant_size` 接受五维形式 $(M_g,N_g,M,N,P)$。前两项描述面板排列，接着是单面板行列数，最后是极化数。五项相乘得到对应的物理天线数量。

| 阵列配置 | 天线数量 | 用途示例 |
|---|---:|---|
| `(1, 1, 1, 1, 1)` | 1 | 单天线链路检查 |
| `(1, 1, 1, 2, 2)` | 4 | 双极化小阵列 |
| `(1, 1, 8, 4, 2)` | 64 | 多天线空间信道 |
| `(1, 1, 8, 8, 2)` | 128 | 更大规模面板的计算与内存研究 |

CDL 的每个簇使用 20 条射线。阵元间距按波长给出，极化角按度给出。运动方向 `v_direction=(90, 0)` 对应天顶角 90°、方位角 0°，即水平沿 +x 运动。速度所对应的最大多普勒由另一个字段控制。

### 6.2 用奇异值观察 4 × 4 空间信道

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

### 6.3 用天线虚拟化把 64 个物理阵元合成为 8 个端口

SDK 的 [天线虚拟化配置](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/channels/gpu3GPPChan/config/statistic_channel_config_antVirtual.yaml)提供了一个具体例子。基站物理阵列为 `[1,1,8,4,2]`，虚拟阵列为 `[1,1,2,2,2]`。按行列分组，每个虚拟端口对应 $4\times2=8$ 个物理阵元，两种极化分别保留。

把物理信道写成 $\mathbf H_{\mathrm{phys}}$，基站侧合成权重为 $\mathbf W_{\mathrm{BS}}$。只在基站端进行合成时，下行等效信道为 $\mathbf H_{\mathrm{port}}=\mathbf H_{\mathrm{phys}}\mathbf W_{\mathrm{BS}}$。若 UE 端也有合成，还要在左边乘接收合成矩阵的共轭转置。

示例配置使用 12° 局部电下倾、0° 方位角，`antenna_virtual_coe: -1` 表示按指向产生归一化权重。机械下倾决定面板安装方向，电下倾通过权重实现。同一角度如果在两个位置都施加一次，最终波束方向就可能偏离预期。

当前通信模型要求参与虚拟化的物理面板满足 $M_g=N_g=1$，每个虚拟端口最多合成 64 个物理阵元。单站 ISAC 暂不支持这条虚拟化路径。

## 七、怎样生成随时间变化的多小区信道

### 7.1 从部署场景开始

| 模型 | 典型场景 | 需要特别检查的条件 |
|---|---|---|
| UMa | 城市宏站 | 站间距、基站高度、室内用户比例、下倾 |
| UMi | 城市微站、街道峡谷 | 街道尺度、LOS 条件、终端相对位置 |
| RMa | 乡村宏站 | 较大站间距，建筑穿透配置仅支持关闭或低损耗 |
| SMa | 郊区宏站 | 地面通信，完整衰落 0.5–24 GHz，关闭小尺度衰落时路径损耗计算可到 37 GHz |

这四种系统级通信模型在库层面均提供 CPU 和 GPU 实现。SMa 默认站间距为 1,299 m，默认室内用户比例为 80%，住宅与商业建筑比例为 90% 和 10%。它不接受空中 UE 和 ISAC。当前实现也不支持近场效应和空间非平稳选项。模型允许输入某些超出适用范围的几何值。希望严格限制外推时，可设置 `allow_model_extrapolation: 0`。

如果实验目标是还原校园某栋建筑遮挡造成的具体盲区，仅把真实基站坐标填入 UMa 统计模型还不够。场景分布参数并不包含这栋建筑的墙面、材料和精确反射路径，需要另外引入场景几何、射线追踪或现场测量。

### 7.2 用 Python 检查三条选定链路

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

### 7.3 选择输出时，先算一遍内存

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

系统级原生配置还提供 `freq_convert_type`，可选组内首点、中心点、末点、平均以及去除相位斜率后的平均。它们不是同一个近似。对照第四节时，要核对实际选点和时延基准，并保留使用的配置文件。

### 7.4 在 Aerial SLS 里分开设置调度与信道粒度

在上一篇 SLS 的项目环境中，可以把下面两个对象分别传给 `sls.Simulation` 的 `scheduler` 和 `channel`。这里把 16 PRB 的调度组保留下来，只把信道采样细化到每 4 PRB 一次。需要可用的 GPU3GPP 后端和 CUDA 设备。

```python
import aerial_sls as sls

scheduler = sls.Scheduler(algorithm="greedy", allocation_size_rbs=16)
channel = sls.Channel(backend="gpu3gpp", model="UMa",
                      freq_granularity="prbg", rbs_per_prbg=4)
```

这样一来，100 MHz、30 kHz 条件下仍有 17 个调度组，每个调度组却有 4 个信道样点，全带宽共 68 个。将 `rbs_per_prbg` 改成 16 即可建立较粗的对照组。若连 `allocation_size_rbs` 一起改变，调度器能分配的资源组合也会变化，性能差异就难以归因于信道分辨率。

## 八、移动信道与 ISAC 如何保持时间连续性

### 8.1 终端移动一小段，信道相位可以转过一整圈

设载频为 $f_c$，终端速度为 $v$，光速近似取 $3\times10^8$ m/s。单程传播的最大多普勒频移为 $f_{\mathrm D,max}=vf_c/c$。实际路径频移还取决于移动方向与入射方向的夹角。

在 3.5 GHz 下，波长约 8.57 cm。即使移动距离相对于整个小区很小，多径相位也可能已经大幅改变。

| 速度 | 3.5 GHz 最大多普勒 | 0.5 ms 内最大单径相位变化 | 7 GHz 最大多普勒 |
|---:|---:|---:|---:|
| 3 km/h | 9.72 Hz | 1.75° | 19.44 Hz |
| 30 km/h | 97.22 Hz | 17.50° | 194.44 Hz |
| 120 km/h | 388.89 Hz | 70.00° | 777.78 Hz |

以 30 km/h 为例，10 ms 内移动约 8.33 cm，接近 3.5 GHz 的一个波长。不同路径的入射角不同，相对相位会发生变化。调度器在十几毫秒前得到的一组波束方向，可能仍适用于一个低速用户，却不再适用于另一台快速移动的终端。单径最大相位变化不能直接当作整条 MIMO 信道的去相关程度，后者还受散射和角度分布影响。

### 8.2 保持连续衰落，还要处理空间一致性

| 设置 | 决定什么 | 实验中要避免的错误 |
|---|---|---|
| `ref_time` | 系统级参考时间，单位为秒 | 把毫秒直接填成秒，或回拨时间企图重放同一信道 |
| `continuous_fading=1` | 在连续调用间保留衰落状态 | 每个时隙都重建模型，实际得到独立信道 |
| `enable_per_tti_lsp` | 0 关闭周期性更新，1 更新损耗、穿透和阴影，2 更新全部大尺度参数 | 只更新快衰落，却用长轨迹分析大尺度覆盖变化 |
| `spatial_consistency_level` | 0 为逐链路随机值，1 使用楼层共享室内场，2 使用分楼层室内场 | 把同一楼内不同楼层都当成同一片随机场 |
| `reset()` | 生成新一轮随机场景 | 在准备比较相邻时隙时误触发新的随机落点 |

空间一致性与时间连续性解决不同问题。前者关注相邻位置看到的环境如何关联，后者关注同一条路径的状态如何随时间演化。若空间一致性设为 0，逐链路的随机量不会按位置连续演化。设为 2 时，各占用楼层分别保存室内随机场，较大地图和较多楼层会增加内存消耗。

库支持内置的 1、7、19 站点环绕布局。跨边界时，周期副本代表物理小区的等效几何位置，不应被再次计作一个独立的同频干扰源。跨接缝保留簇与射线属于连续性近似。如果研究对象正是小区交界处的波束切换，应该额外检查移动快照、路径和簇状态。

### 8.3 把空中通信终端和感知目标分开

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

## 九、用原生工具和 MATLAB 保存、检查信道数据

### 9.1 C++ 示例导出 HDF5

有些问题在 Python 中很难从一张结果图判断。例如，移动 UE 经过地图边界后，信道突变是来自真实运动、随机状态重置，还是链路索引换了？这时要同时保存拓扑、活动链路映射、传播参数和信道系数。

下面使用组件的独立构建方式。假设已完成第五节的原生依赖配置，在 Aerial 容器中执行。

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

### 9.2 MATLAB 和 Octave 用 MEX 获取 CIR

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

## 十、怎样判断一套信道模型是否可信

实际项目中常把“能生成数据”“实现结果与参考算法一致”“统计分布接近目标环境”合并成一个验收项。三种检查分别针对不同问题。

### 10.1 从相同的随机状态重建输出

NVIDIA 在参考 GH200 环境中导出配置、随机状态、CIR、CFR 及可用的信号缓存，再用 NumPy 实现重建相应输出。下面是[TDL 验证](https://docs.nvidia.com/aerial/gpu3gppchan/calibration/tdl)和[CDL 验证](https://docs.nvidia.com/aerial/gpu3gppchan/calibration/cdl)中记录的逐文件最大绝对误差汇总。

| 信道 | 精度 | HDF5 比较数量 | 记录到的最大绝对误差 | 对应检查限值 |
|---|---|---:|---:|---:|
| TDL | FP32 | 37 | 2.519890 × 10⁻⁶ | < 0.002 |
| TDL | FP16 | 18 | 2.953896 × 10⁻³ | < 0.015 |
| CDL | FP32 | 28 | 1.917929 × 10⁻⁶ | < 0.002 |
| CDL | FP16 | 18 | 2.612101 × 10⁻³ | < 0.015 |

这些数值汇总了所选测试中的绝对误差，不能换算成 dB 后与第四节的分组 NMSE 相比。复用相同随机状态能很好地检查实现细节，却无法独立证明随机数分布或整套场景模型的正确性。

### 10.2 比较多用户统计分布与参考曲线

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

这与开头的研究问题有关。如果目标是评估频域采样粒度，应该检查时延扩展和频域相关性。若目标是评估三维波束赋形，还应检查到达角、离开角和角扩展。仅凭耦合损耗很接近参考，无法确认另一项空间指标也同样准确。

其他场景也有覆盖限制。RMa 缺少匹配的大尺度独立 Phase 1 对照，SMa 尚未实现匹配 Phase 2 所需的手持终端定向天线模型。需要这些场景时，应查看[校准方法与覆盖范围](https://docs.nvidia.com/aerial/gpu3gppchan/calibration/methodology)。

## 十一、GH200 能同时生成多少条信道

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

## 十二、给 AI-RAN 实验室的一套验证顺序

假设实验室已有 DGX Spark 或 GH200、4T4R O-RU，工作频段为 n78、100 MHz、30 kHz SCS，目标是判断新的信道估计或波束选择算法能否改善边缘用户体验。下面这套顺序可以把传播、接收机和系统调度的影响逐步分开。

| 步骤 | 做什么 | 要保存的结果 |
|---|---|---|
| 1. 单链路对照 | 完整 TDL-A 扫描时延扩展，保留连续时延和整点时延两条路径 | 时延谱、逐子载波 CFR、分组误差 |
| 2. 空间信道 | 用 CDL 配置目标阵列，检查极化、角度、端口映射和总发射功率 | 每频点奇异值、空间相关性、有效秩 |
| 3. 接收机验证 | 在可用的 LLS 或 cuPHY 测试路径上固定输入，比较基线与候选算法 | 信道估计 NMSE、EVM、初传 BLER 和吞吐量曲线 |
| 4. 多小区验证 | 在 SLS 中固定 UE 落点，先比较频域精度，再比较调度策略。接收机改变时重新校准抽象模型 | 小区均值、UE P5、重传与调度记录 |
| 5. 真实 O-RU 对照 | 对齐天线端口、参考信号、功率和采样时间，分场景采集 SRS 或 DM-RS 估计 | 实测频域相关性、时变特性、初传 BLER 和业务速率 |

最后一步有个容易忽略的困难。真实基站给出的通常是带噪声、经过插值或平滑的信道估计 $\widehat H$。若直接拿它与仿真里无噪声的 $H$ 比较，可能把接收机本身的平滑效果误判成传播环境更平坦。更稳妥的做法是将模拟信道投影到同样的参考信号位置，加入可比的噪声和估计处理，再比较统计分布。公共定时偏移、残余频偏和不同频率坐标也要一并对齐。

对于通感一体化项目，另开一组目标和背景实验，记录相干观测时长、目标运动和距离–多普勒处理结果。通信信道复现、目标检测性能以及 O-RAN 7.2x 前传实时性，各自都需要相应的验证数据。

## 结语

16 个 PRB 能不能共用一个信道样点？在决定之前，先问自己要保留的究竟是什么。研究长期平均负载，可以先试较粗的频域表示。研究频率选择性调度、相干预编码或信道估计，应该先量化组内变化。研究距离和速度时，还必须保留正确的时延与跨时隙相位。

最有用的一次实验，是在同一组落点、同一批信道和同一套接收机上逐步降低频域分辨率，同时记录**复信道重建误差、目标算法的性能差异和计算成本**。当精度变化已经足以调换两个候选算法的排名，就值得回到更细的信道表示，找出让结论改变的那一组用户和频段。

---

## 参考资料与源码入口

- [gpu3GPPChan 概览](https://docs.nvidia.com/aerial/gpu3gppchan/overview.html) · [架构及 Aerial 集成](https://docs.nvidia.com/aerial/gpu3gppchan/architecture) · [功能与限制](https://docs.nvidia.com/aerial/gpu3gppchan/capabilities)
- [Python 示例](https://docs.nvidia.com/aerial/gpu3gppchan/tutorials/python) · [高层 API](https://docs.nvidia.com/aerial/gpu3gppchan/api-reference/python/wrappers) · [OFDM、衰落和噪声](https://docs.nvidia.com/aerial/gpu3gppchan/user-guide/signal-processing)
- [链路级信道](https://docs.nvidia.com/aerial/gpu3gppchan/user-guide/link-level-channels) · [系统级信道](https://docs.nvidia.com/aerial/gpu3gppchan/user-guide/system-level-channel) · [ISAC 校准](https://docs.nvidia.com/aerial/gpu3gppchan/calibration/isac)
- [配置样例目录](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/simulators/channels/gpu3GPPChan/config) · [频域处理实现](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/channels/gpu3GPPChan/python/src/gpu3gppchan/fading_channel.py) · [系统级 Python 封装](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/channels/gpu3GPPChan/python/src/gpu3gppchan/statistical_channel.py)
-- [Aerial LLS](https://docs.nvidia.com/aerial/lls/overview.html) · [Aerial SLS](https://docs.nvidia.com/aerial/sls/overview.html) · [3GPP TR 38.901 V19.4.0（ETSI PDF）](https://www.etsi.org/deliver/etsi_tr/138900_138999/138901/19.04.00_60/tr_138901v190400p.pdf)
