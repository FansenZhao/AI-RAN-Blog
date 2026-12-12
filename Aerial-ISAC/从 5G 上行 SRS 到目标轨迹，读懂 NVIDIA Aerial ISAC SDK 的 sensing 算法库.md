# 从 5G 上行 SRS 到目标轨迹，读懂 NVIDIA Aerial ISAC SDK 的 sensing 算法库

给基站送入两条回波。一条来自静止反射面，传播路径长 30 m。另一条来自运动目标，传播路径长 75 m，多普勒频移为 +25 Hz。静态回波的功率比运动回波高 20 dB。

在原始距离–多普勒（R–D）图上找最亮的点，得到 **30.50 m**。去掉一个主导杂波分量后，最亮的点移到了 **74.41 m**。再利用峰顶附近的采样值做插值，结果变成 **74.99 m**，同时得到 **−2.00 m/s** 的路径变化率。

这三个读数来自同一份合成数据。本文用 NVIDIA [Aerial ISAC SDK 的 sensing 目录](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/src/aerial_isac/sensing)复现这个过程，看看每一步究竟改变了什么，再把单条链路的测量扩展到多基地定位和跟踪。

> 本文对应 Aerial ISAC SDK 1.1.0。文中的数值实验使用 CPU 和 NumPy 运行，数据由解析信道模型生成。最后的 约 1 cm 的差值只描述这次合成实验，不能当作实际系统的测距精度。

## 1. 在 SDK 里，sensing 负责哪一层？

读过 NVIDIA 的 ISAC Notebook 或运行过实时 dApp，可能会遇到同一组问题。拿到 SRS I/Q 后，怎样恢复信道？距离–多普勒图里的亮点怎样变成观测？几个 UE 看到的回波怎样对应到同一个人？

这些问题涉及两个 Python 包。`aerial_isac.sensing` 提供可以直接作用于数组的算法。`aerial_isac.pipeline` 定义观测和轨迹的数据结构，组织检测、关联和跟踪流程，负责读写实测采集与 Sionna RT 仿真结果。依赖方向是 `pipeline` 调用 `sensing`。如果已经有自己的 CSI 采集程序，可以直接从中间某一步接入。

```mermaid
flowchart TD
    A["SRS 频域 I/Q"] --> B["导频解扩"]
    B --> C["多天线复数 CSI"]
    D["外部信道估计"] --> C
    C --> E["定时、频偏与跨时隙相位校正"]
    E --> F["杂波抑制与距离–多普勒变换"]
    E --> G["功率时延谱与首径分析"]
    F --> H["功率合并、CFAR 与峰值细化"]
    F --> I["保留阵元相位，做阵列测角"]
    H --> J["多链路定位与速度估计"]
    J --> K["观测关联与轨迹更新"]
```

*图 1　按数据用途整理的处理流程。测角分支需要复数阵列数据。完整的多目标轨迹管理由上层 pipeline 组织。*

读源码时，先确认手里的数据处于哪一步，比记住所有函数名更有用。

| 手里的数据 | 建议入口 | 最先核对的内容 |
|---|---|---|
| 交织的 FP16 I/Q 字节流 | `srs_pilot.unpack_srs_iq_fp16` | 数据是否已经是频域资源网格，排列顺序是否一致 |
| 单次 SRS 资源网格 | `srs_pilot.despread_srs_grid` | 导频序列、符号索引、梳齿位置、循环移位 |
| 连续多天线 CSI | `corrections`、`preproc`、`rangedoppler` | 采样时间、天线顺序、频点顺序 |
| 距离–多普勒功率图 | `peak.ca_cfar` 或 `peak.os_cfar` | 功率单位、合并通道数、保护区和训练区 |
| 多条链路的目标观测 | `geometry`、`localization`、`association` | 路径定义、速度正负号、坐标系和时间戳 |

如果输入来自 USRP 的连续时域 I/Q，需要先完成同步、去循环前缀、OFDM 解调和 SRS 资源提取。`unpack_srs_iq_fp16` 只负责按指定布局还原复数网格，无法替代这些接收机处理步骤。

## 2. 跑通第一个实验，从导频网格恢复两条路径

### 2.1 只安装算法库

[项目配置](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/pyproject.toml)要求 Python 3.11 或更高版本，基础依赖为 NumPy、SciPy、tqdm 和 array-api-compat。`sensing` 按需加载子模块，下面的实验无需安装 PyTorch、Sionna RT，也无需连接基站。以下命令将源码固定到本文核对的提交。

```bash
git clone https://github.com/NVIDIA/aerial-isac-sdk.git
cd aerial-isac-sdk
git checkout c8c4f2ceadddccd744165030de7ed379a9ad0db8
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

下文三段 Python 代码按顺序在同一解释器中运行即可。

### 2.2 先把 273 个 PRB 和 1,632 个导频点分清

载波资源网格有 273 × 12 = 3,276 个子载波。示例里的 `config_idx=61` 对应 272 个 PRB 的 SRS 带宽，采用 Comb-2，每隔一个子载波放置一个导频，因此有效导频数为 272 × 12 ÷ 2 = **1,632**。子载波间隔是 30 kHz，相邻 SRS 导频的频率间隔则是 **60 kHz**。

接收机知道每个导频上的发射符号 $X[m]$。这里导频的模为 1，接收值 $Y[m]$ 乘以导频共轭即可得到最小二乘信道估计

$$
\widehat H[m]=Y[m]X^*[m].
$$

[导频生成代码](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/sensing/srs_pilot.py)实现了无组跳频、无序列跳频的长序列构造，使用 $b_{\mathrm{SRS}}=0$ 的带宽表，不支持少于 36 个导频点的短序列表。接实测数据前，先确认 UE 的 SRS 配置在这段实现的支持范围内。

### 2.3 构造一个强静态回波和一个弱运动回波

对一条传播路径，频率方向的相位斜率由时延决定，时间方向的相位斜率由多普勒频移决定。用 $L$ 表示传播总路径长度，$c$ 表示光速，$f_D$ 表示多普勒频移，可以写出一个短时间内的窄带多普勒模型

$$
H(t,f)=a\exp\left[j2\pi\left(f_D t-fL/c\right)\right].
$$

实验把两条路径相加，再加入固定随机种子的复高斯噪声。静态路径的幅度设为 10，运动路径的幅度设为 1。每 2.5 ms 获取一次 SRS，共 128 次，观测时长为 0.32 s。代码先用 `modulate` 合成接收端频域网格，再用 `despread_srs_grid` 解扩，最后比较两种杂波处理的结果。

```python
import numpy as np
from aerial_isac import sensing as s
from aerial_isac.sensing import peak, rangedoppler as rd

c, fc, fs = s.SPEED_OF_LIGHT, 3.75e9, 400.0
nt, nr, nd = 128, 4096, 256
x, sc = s.build_srs_sequence(
    config_idx=61, sequence_id=40, comb_size=2,
    comb_offset=0, cyclic_shift=0, band_start_sc=0,
)
f = sc * 30e3
t = np.arange(nt)[:, None] / fs
rng = np.random.default_rng(42)

def path(length, fd):
    return np.exp(2j * np.pi * (fd * t - f * length / c))

h = 10 * path(30, 0) + path(75, 25)
h += 0.1 * (rng.normal(size=h.shape) + 1j * rng.normal(size=h.shape))

# 在单个 OFDM 符号中放入导频，再按接收端的方式解扩
rows = []
for row in h:
    grid = s.modulate(row[None, :], x, sc, n_sym=1, sym_idx=0)
    est, _ = s.despread_srs_grid(grid, x.conj(), sc, sym=0)
    rows.append(est[0])
csi = np.stack(rows)
print(csi.shape, np.max(np.abs(csi - h)))

axes = rd.compute_srs_rd_axes(
    nr, nd, 30e3, 2, fs, c / fc,
    range_mode="bistatic", velocity_mode="range_rate",
    num_tones=x.size, num_slots=nt, slow_time_window="hann",
)
# 本例频点按 sc 递增，抵消 compute_rd 内部的 fftshift
buf = np.fft.ifftshift(csi, axes=-1)
for mode in ("none", "gram"):
    amp = s.compute_rd(buf, nr, nd, clutter=mode,
                       svd_num_clutter=1, slow_time_window="hann")
    i, j = np.unravel_index(amp.argmax(), amp.shape)
    print(mode, i, j, round(float(axes["range_bins"][j]), 2),
          round(float(axes["velocity_bins"][i]), 2))
```

本文在 CPU 上运行得到的 CSI 形状为 `(128, 1632)`，解扩结果与注入的含噪信道之间，最大复数绝对差约为 $1.99\times10^{-6}$。这验证了导频映射和解扩可以还原输入，噪声仍然保留在 CSI 中。

| 杂波模式 | 峰值行、列索引 | 双基地路径长度 | 路径变化率 |
|---|---|---:|---:|
| `none` | (128, 25) | 30.50 m | 0.00 m/s |
| `gram`，去掉 1 个分量 | (144, 61) | 74.41 m | −2.00 m/s |

这里有一个值得单独检查的实现细节。当前版本的 NumPy `compute_rd` 在时延 IFFT 前会沿频率轴执行 `fftshift`。本例的导频按物理子载波索引递增排列，先做一次 `ifftshift`，可以让实际进入 IFFT 的频点保持原顺序。本文去掉这行预处理做了对照，运动峰从 74.41 m 变为 73.19 m。

如果已有数据采用另一种排列，需要按它的频率定义决定是否移位。SDK 的 [PyTorch 检测流程](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/detection.py)处理这类梳状 CSI 时显式传入 `freq_centered=False`，可以直接跳过内部移位。移植两种实现时，应把这项设置一起对齐。

## 3. 最强峰为什么从 30 米移到了 75 米？

把单天线 CSI 排成矩阵 $H$，行是慢时间，列是导频。静止反射面的响应在各行之间几乎不变。这个例子中静态回波又占了大部分能量，因此矩阵最强的奇异分量主要对应静态路径。移除该分量后，原本被遮住的运动峰就成了全图最大值。

`gram` 和 `svd` 在这里求解的是同一个主子空间。设 $U_k$ 包含前 $k$ 个左奇异向量，则残差为

$$
H_{\mathrm{clean}}=H-U_k(U_k^H H).
$$

`gram` 从 $HH^H$ 的特征向量得到 $U_k$。本例中，原始矩阵大小为 128 × 1,632，Gram 矩阵只有 128 × 128。对同一份数据分别运行两种方法，输出幅度图的最大绝对差约为 $2.45\times10^{-6}$。这个对照验证了当前输入下的数值一致性，没有测量 GPU 加速比。

| `compute_rd` 模式 | 处理方式 | 适合用来检查什么 |
|---|---|---|
| `none` | 保留原始回波 | 建立基线，检查直达径和静态峰 |
| `subspace_projection` | 用时间均值构造参考信道，投影去除与它平行的分量 | 静态信道结构较稳定时的抑制效果 |
| `svd` / `gram` | 去除指定数量的主导奇异分量 | 强背景是否可以用少量分量描述 |
| `mti` | 对慢时间序列做差分高通 | 近零多普勒成分的衰减程度 |
| `mti_svd` | 先差分，再去除主导奇异分量 | 差分后仍有较强结构化残差的情况 |

**能量最大并不保证它来自背景。** 目标靠近接收机，或者在一个观测窗口内运动很慢时，目标也可能进入被删除的子空间。调整 `svd_num_clutter` 时，最好用已知有目标的片段同时观察目标峰和背景。只看整张图是否变干净，很容易把漏检当成改进。

## 4. 怎样读懂 74.41 m、74.99 m 和 −2.00 m/s？

### 从越过门限的单元中找峰

`compute_rd` 返回的是幅度。下面先将幅度平方得到功率，再用 [peak.py](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/sensing/peak.py) 的单元平均恒虚警率检测器（CA-CFAR）估计局部门限。为了看清插值的作用，这里只保留通过门限的最强点，并用它和相邻点进行抛物线拟合。

```python
power = amp.astype(np.float64) ** 2
guard, train = (4, 3), (8, 10)
factor = peak.ca_cfar_threshold_factor(guard, train, pfa=1e-6)
mask, noise = peak.ca_cfar(power, guard, train, wrap=(True, False),
                           threshold_factor=factor)
if mask.any():
    idx = np.unravel_index(np.where(mask, power, -np.inf).argmax(), power.shape)
    refined, _ = peak.parabolic_refine(power, np.array(idx))
    length = refined[1] * axes["range_bin_spacing"]
    rate = (nd // 2 - refined[0]) * axes["velocity_bin_spacing"]
    print(f"{length:.2f} m, {rate:.2f} m/s")
```

得到 **74.99 m，−2.00 m/s**。同一张图上实际有 246 个单元通过了门限。一个回波的主瓣、旁瓣都可能占据多个单元，所以这个数字不能直接当作目标数。完整检测流程还会做局部极大值筛选或连通域分组。若训练区里混进了其他强反射，可以进一步比较使用有序统计量估计背景的 OS-CFAR。

这里的 `pfa=1e-6` 用于按噪声模型计算单元门限。加窗、补零和杂波抑制都会影响相邻单元的相关性，现场虚警水平仍需用数据验证。多天线功率相加时，还要按独立功率样本数设置 `n_integrated`，本例单天线使用默认值 1。

### 网格间隔、分辨率和峰位误差是三个量

把本例的 `axes` 字典展开，能看到两组容易混用的数值。

| 物理轴 | 补零后的网格间隔 | SDK 计算的分辨单元 |
|---|---:|---:|
| 双基地路径长度 | 1.220 m | 3.062 m |
| 路径变化率 | 0.125 m/s | 0.410 m/s |

距离轴使用 4,096 点 IFFT，但独立导频只有 1,632 个。多普勒轴使用 256 点 FFT，实际慢时间样本只有 128 个，Hann 窗还会展宽主瓣。补零让频谱采样更密，峰顶插值可以进一步细化单个孤立峰的位置。要分开两个靠得很近的目标，仍受有效带宽、相干观测时间和窗函数影响。

调用 `compute_srs_rd_axes` 时，记得传入实际的 `num_tones`、`num_slots` 和窗函数。省略样本数时，函数会使用 FFT 长度代替实际样本数，补零后的分辨率读数就容易过于乐观。

### 正多普勒为什么对应负速度？

本例明确选择了 `range_mode="bistatic"` 和 `velocity_mode="range_rate"`。横轴为发射端到目标、目标到接收端的路径长度之和，纵轴为这个总长度的变化率。按代码的符号约定，

$$
L=c\tau,\qquad \dot L=-\lambda f_D.
$$

在 3.75 GHz 下，波长约为 8 cm。+25 Hz 对应路径每秒缩短约 2 m，因此输出为 −2.00 m/s。这一个读数还不足以求出目标的地面速度。

如果沿用函数默认的两个 `monostatic` 选项，在默认双基地角为零时，同一个理想峰会显示为约 **37.5 m、+1.0 m/s**。把图上的值交给定位算法之前，需要先约定好这两个物理量的含义。

## 5. 把四条路径变成一个目标位置

上面的实验只处理一条链路。已知总路径长度时，目标可能位于以发射端、接收端为焦点的椭球面上。再加入其他位置的发射端，就能用多组约束共同估计目标位置。

下面借用 NVIDIA [停车场示例](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/simulation/parking-lot/network.json)的四个 UE 和一个基站坐标，单独检查几何模型。先由一个已知目标位置算出四条路径，再把路径长度交给定位器。这个小实验不使用上一节的单链路回波，也没有加入测量噪声。

```python
tx = np.array([[8, 12, 1.4], [30, 12, 1.4],
               [8, -2, 1.4], [30, -2, 1.4]])
rx = np.array([38.5, 5, 1.2])
p = np.array([7.0, 1.5, 0.875])
L = s.compute_bistatic_range(tx, rx, p)
fit = s.solve_target_position(tx, rx, L, x0=np.array([9., 2., 1.]),
                              range_mode="bistatic")
print(L.round(2), fit.position.round(3))
```

运行得到四条路径长度约为 42.26、56.98、35.37 和 54.97 m。以 (9, 2, 1) m 为初值，最小二乘求解器返回 **(7.000, 1.500, 0.875) m**，与输入一致。

这几行代码也是很好的接口检查。`compute_bistatic_range` 输出完整路径长度，`solve_target_position` 的默认距离模式却是 `monostatic`，所以这里显式选择了 `bistatic`。若实测定位出现成倍的系统偏差，先核对距离模式，再调整求解器参数。

现场还要解决两个问题。第一，每条链路可能有多个峰，需要判断哪些峰来自同一个目标。第二，多条链路即使都能检测到目标，几何布局也未必足以测准高度。沿着这两个问题，可以读懂剩余模块如何分工。

| 模块 | 回答的问题 | 代表接口 |
|---|---|---|
| `geometry.py` | 给定位置和速度，每条链路理论上应测到什么？ | `compute_bistatic_range_and_rate` |
| `localization.py` | 能否从多条观测反解位置和速度，或直接融合整张图？ | `solve_target_position_robust`、`solve_target_velocity`、`fuse_rd_maps_to_position` |
| `multilateration.py` | 哪些候选位置能同时解释多条链路的观测？ | `range_consensus_scores`、`least_squares_position` |
| `crb.py` 与 `localization.py` | 哪个坐标方向最容易放大测量误差？ | `position_fisher_information`、`position_gdop` |
| `association.py` | 已有轨迹应当选择哪个观测峰？ | `gated_innovation_costs`、`gated_assignment` |
| `tracking.py` | 怎样预测下一帧、平滑单峰或求解连续状态？ | `KalmanPeak1D`、`constant_velocity_transition` |
| `trajectory.py` 与 `evaluation.py` | 如何生成参考轨迹，同时评价定位偏差、漏检和虚警？ | `interpolate_trajectory`、`gospa` |

举例来说，一条行人轨迹能预测下一帧在 UE 0 上的路径长度和变化率。如果某个强峰比预测路径长了十几米，而另一个较弱峰同时符合路径和速度预测，关联算法可以排除前者。轨迹何时建立、何时确认、连续漏检多久后终止，则由 [pipeline/tracking.py](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/tracking.py) 组织。想研究这些决策，单看 `sensing/tracking.py` 中的一维卡尔曼滤波器还不够。

## 6. 从合成 CSI 换到真实 O-RU，先检查哪几项？

合成实验中，采样间隔完全一致，收发两端没有额外时钟偏差，阵元也无需校准。把输入换成真实基站采集的数据后，最有价值的第一步是找一段场景静止的记录，观察直达径和背景在慢时间上是否稳定。

| 观察到的现象 | 优先检查 | 相关实现 |
|---|---|---|
| 多个峰同时沿距离轴平移或跳变 | 定时基准、TA 变化、直达径首达位置 | `corrections.apply_ta_correction`、`delay.first_arrival_range` |
| 静止场景的强峰偏离零多普勒 | 残余载波频偏、跨时隙相位跳变 | `apply_cfo_correction`、`correct_phase` |
| 已知运动速度与图上读数按固定比例偏离 | 实际 SRS 周期、缺失记录、速度轴定义 | `preproc.grid_misfit`、`compute_srs_rd_axes` |
| 单通道图正常，相干合并或测角后不稳定 | 阵元通道顺序、通道校准、各天线是否用了不同相位补偿 | `band_xcorr_phase_common`、`ula.py` |

尤其要区分 NR 时隙速率和实际 SRS 采样率。30 kHz 子载波间隔下，一个普通 NR 时隙长 0.5 ms。若同一 UE 每 5 个时隙才发送一次 SRS，慢时间采样率就是 400 Hz。把它填成 2,000 Hz，同一个峰的多普勒和路径变化率就会被放大 5 倍。

若下一步要测角，推荐让各接收通道共享同一组跨时隙相位修正量。`band_xcorr_phase_common` 汇总天线和频点上的相关信息，为每个时刻估计一个公共相位，保留阵元间相对相位。`ula.py` 提供均匀线阵的 Bartlett、MVDR、LCMV 空间谱和互耦校准。若使用 2×2 面阵，应按实际阵元坐标建立导向矢量，可以参考 [DOA 与 MUSIC 示例](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/bistatic_doa_music.ipynb)。

### 在 DGX Spark 或 GH200 上迁移到 GPU

先用 NumPy 确认单条链路结果，再从仓库根目录运行 `python -m pip install -e ".[torch]"` 安装可选依赖。对批量距离–多普勒处理，重点对齐下表中的输入输出约定。

| 接口 | 输入形状 | 输出与用途 |
|---|---|---|
| `corrections.band_xcorr_phase_common` | `[时间, 天线, 导频]` | 每个时刻的公共相位估计 |
| `rangedoppler.compute_rd` | `[时间, 导频]` | 单通道二维幅度图 |
| `torch_ops.range_doppler_pipeline_torch` | `[批次, 时间, 导频]` | 默认返回幅度，设 `return_complex=True` 可保留复数结果 |

把天线当批次处理时，需要先把时间和天线两维互换。此时仍应保留各通道的复数结果，等确定只做功率检测时再计算 $\sum_a |Z_a|^2$。否则，哪怕把合成后的功率图保留到很高精度，也无法从中恢复阵元间相位。

还有一些函数通过 `_backend.py` 同时支持 NumPy 数组与 PyTorch 张量。调用这些函数时，同一次调用里的数组应保持同一种后端，由调用者显式安排设备迁移。CPU 与 GPU 的对照可以从仓库的 [距离–多普勒一致性测试](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/tests/unit/test_range_doppler_numpy_vs_torch.py) 开始。

## 7. 当行人越走越慢，杂波抑制会留下什么？

最后回到开头的 75 m 运动回波。保持静态路径、噪声种子和观测时间不变，把 `path(75, 25)` 中的多普勒频移依次降到 5、1 和 0.5 Hz。对每种频移，用 `i = nd // 2 + int(np.rint(fd * nd / fs))` 定位离真实多普勒最近的一行，取 `amp[i, 60:64].max()`，比较相同距离区域内的响应。下表采用 $20\log_{10}(A_{\mathrm{out}}/A_{\mathrm{in}})$，没有对各张图分别归一化。

| 注入多普勒 | 对应路径变化率 | Gram 去掉 1 个分量 | 二阶 MTI |
|---:|---:|---:|---:|
| +25 Hz | −2.00 m/s | 约 0.0 dB | −16.5 dB |
| +5 Hz | −0.40 m/s | +0.5 dB | −44.2 dB |
| +1 Hz | −0.08 m/s | −12.3 dB | −73.1 dB |
| +0.5 Hz | −0.04 m/s | −32.2 dB | −84.4 dB |

这些数字描述的是指定网格处的**幅度变化**。噪声和静态路径的旁瓣也会参与叠加，因此出现 +0.5 dB 并不意味着目标本身变强。0.5 Hz 的最近网格已经落在零多普勒行。二阶 MTI 还会缩短两个慢时间样本，并改变噪声谱，不能仅凭上表判断哪种方法的检测概率更高。

在 0.32 s 窗口内，25 Hz 的回波转过 8 圈相位，0.5 Hz 的回波只转过 0.16 圈。后者在短窗口内看起来更像背景。这也说明了为什么同一套参数用在快速小车上很有效，换成缓慢走动的行人就可能漏检。实际选参数时，可以同时保留一段空场记录和一段已知低速运动记录，固定虚警水平，再比较不同窗口和杂波模式下能检出多少次目标。

---

### 源码与延伸阅读

- [sensing 目录说明与公开接口](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/sensing/README.md)
- [NumPy 距离–多普勒实现](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/sensing/rangedoppler.py) · [PyTorch 批处理实现](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/sensing/torch_ops.py) · [时频与相位校正](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/sensing/corrections.py)
- [检测流程 Notebook](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/detection_intro.ipynb) · [多基地定位与跟踪 Notebook](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/multistatic_detection_tracking.ipynb)
- [Gram 与 SVD 对照测试](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/tests/unit/test_gram_clutter_suppression.py) · [导频循环移位测试](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/tests/unit/test_srs_pilot.py)
