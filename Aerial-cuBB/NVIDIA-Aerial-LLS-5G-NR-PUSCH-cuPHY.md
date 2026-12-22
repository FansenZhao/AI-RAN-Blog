# 0.25 dB 能改变多少个传输块？用 NVIDIA Aerial LLS 做 5G NR 上行链路仿真

**从一条 PUSCH 的接收网格，到 600 次译码统计，再到 cuPHY 与 FAPI 的 HDF5 测试向量**

2026 年 12 月 23 日 · NVIDIA Aerial CUDA-Accelerated RAN 26-3 · 5G NR / AI-RAN / PyTorch

在 NVIDIA 公布的一组 PUSCH 仿真中，信噪比从 3.00 dB 提高到 3.25 dB，50 个传输块里，CRC 失败的数量从 39 个降到了 8 个。再提高 0.25 dB，50 个块全部译码成功。

有意思的是，把这 50 组试验按随机种子一一对齐，能看到曲线上的每个点是怎么来的。以种子 8 为例，三个信噪比下的错误比特数依次为 **28、1、0**。在中间那个点，9,480 个有效载荷比特只错了一个，接收机仍然判定整块失败。

如果你正在改进一个上行信道估计器，这样的样本值得单独拿出来看。究竟是哪一步把误差留到了译码器？换一个估计器，能否救回这些只差一两个比特的块？最终又怎样让 cuPHY 对同一份接收数据做一次可核对的计算？

本文用 [NVIDIA Aerial LLS](https://docs.nvidia.com/aerial/lls/overview.html) 回答这些问题。文中单次接收指标取自 NVIDIA 教程，误块统计和配对分析由官方公开的逐次数据重新计算。文末的算法对比与上机验证步骤供复现实验使用，文中没有把它们写成硬件实测结果。

## 一、链路级仿真到底能验证什么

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

## 二、用 CPU 建立第一条可重复的链路

### 1. 从 SDK 源码安装

26-3 已加入 Wheel 支持，但截至本文撰写时，[PyPI 上的 aerial-lls](https://pypi.org/project/aerial-lls/) 仍仅有 `0.0.0a0` 占位包。[官方安装页](https://docs.nvidia.com/aerial/lls/installation)推荐从 SDK 源码安装。核对过的 [pyproject.toml](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/main/simulators/lls/pyproject.toml) 声明组件版本为 `0.1.0`，要求 Python 3.12，并固定了 Torch 2.11.0、NumPy 2.2.6 和 h5py 3.16.0。SDK 发布号与 Python 包版本号要分别记录。

以下以 Linux 和 Bash 为例，先安装 Git、Git LFS 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。已经有 SDK 源码的读者直接进入仓库根目录，跳过克隆步骤。

```bash
git clone --recurse-submodules https://github.com/NVIDIA/aerial-cuda-accelerated-ran.git
cd aerial-cuda-accelerated-ran
```

默认分支会更新。复现已有项目时应使用项目记录的提交。以下命令从 SDK 根目录运行，后续所有实验均以 `simulators/lls` 为工作目录。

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

### 2. 搭建单层、四接收天线的 PUSCH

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

## 三、从接收网格追到 CRC

### 1. 为什么只有 24 个 PRB，接收张量却有 3,276 行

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

### 2. 信道估计与均衡在哪一步起作用

用 $k$ 表示子载波，$l$ 表示 OFDM 符号，$r$ 表示接收天线。这个单层例子可以写成

$$
y_r[k,l] = h_r[k,l] x[k,l] + n_r[k,l].
$$

DM-RS 位置上的发送符号已知。以最简单的单端口观测为例，接收机可以用 $y_r/x_{\mathrm{DMRS}}$ 获得带噪的信道估计，再利用邻近导频的信息得到数据位置上的估计。多端口时还需要先完成相应的端口分离。[信道估计手册](https://docs.nvidia.com/aerial/lls/processing/channel-estimation)解释了导频观测与统计估计的关系。

本例的 `result.receiver.channel_estimate.estimate` 形状是 `(4, 1, 3276)`，轴顺序为接收天线、层、子载波。均衡器把四路观测合成一层，`result.receiver.equalizer.symbols` 的形状变为 `(3276, 13, 1)`。要计算有效数据上的误差，应截取分配内的 288 条子载波，并让发送网格跳过符号 2。直接把两块完整张量相减，连比较的坐标都没有对齐。

### 3. 20 dB 和 2 dB 的差异

下表取自 NVIDIA [单次链路实验](https://docs.nvidia.com/aerial/lls/tutorials/simulation)，两次运行都使用种子 0，保持有效载荷、发送网格与信道矩阵相同。

| 输入 SNR | 信道估计 NMSE | 天线 0 原始 EVM | 均衡后第 0 层 EVM | 错误比特 | CRC |
|---:|---:|---:|---:|---:|---|
| 20 dB | −32.10 dB | 9.95% | 5.12% | 0 | 通过 |
| 2 dB | −14.15 dB | 79.05% | 39.39% | 662 | 失败 |

这张表可以做两次交叉检查。

第一，输入 SNR 降低 18 dB，噪声幅度应放大 $10^{18/20}\approx7.94$ 倍。天线 0 的原始 EVM 从 9.95% 变成 79.05%，两者之比约为 7.94。这里的 EVM 以该天线的无噪声接收信号为参考，符合控制变量的预期。

第二，20 dB 时均衡后的 EVM 约为单天线原始 EVM 的一半。若四根天线上的信号等幅、噪声独立且信道完全已知，理想相干合并能带来 $10\log_{10}4\approx6.02$ dB 的信噪比收益，误差幅度约减半。这个数量级有助于理解结果。实际均衡后 EVM 用发送星座作参考，包含信道估计等误差，不能直接将两列 EVM 的比值当成实测的阵列增益。

还要注意，仿真器的输入 SNR、导频上的信噪比、均衡后 SINR 和基站日志中的测量值可能采用不同的参考位置与归一化方式。[功率与噪声](https://docs.nvidia.com/aerial/lls/processing/power-noise)和[均衡](https://docs.nvidia.com/aerial/lls/processing/equalization)两节给出了相应的定义。

## 四、重算 600 次试验，找出译码的转折区

一次成功或失败只能说明一个传输块的命运。要描述接收机在某个 SNR 上的表现，需要累计相同配置下的试验。这里以传输块 CRC 为判据，同时保留错误比特数。

$$
\widehat{\mathrm{BLER}}=\frac{N_{\mathrm{CRC\ fail}}}{N_{\mathrm{TB}}},\qquad
\widehat{\mathrm{BER}}=\frac{\sum_i e_i}{\sum_i K_i}.
$$

其中 $e_i$ 是第 $i$ 个块的错误有效载荷比特数，$K_i$ 是该块的有效载荷长度。实际接收机能读到 CRC，仿真还知道当初发了哪些比特，因此可以直接计算 BER。

### 1. 先读取官方原始数据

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

### 2. 对齐种子，比只看两条曲线多走一步

把 3.00 dB 和 3.25 dB 的结果按种子配对，可以得到下面的转移表。

| 3.00 dB 的结果 | 3.25 dB 通过 | 3.25 dB 失败 | 合计 |
|---|---:|---:|---:|
| 通过 | 11 | 0 | 11 |
| 失败 | 31 | 8 | 39 |
| 合计 | 42 | 8 | 50 |

**有 31 个块被更高的 SNR 救回。** 仍然失败的种子是 `1、2、8、18、28、35、43、47`，其中种子 8、18、35、43 各只错了 1 bit。可以先用这四组样本定位译码临界点，再用另一批未参与调参的种子评价新算法。只挑这四个块来报告性能会高估收益。

### 3. 用一个脚本复算公开记录，或重新运行链路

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

### 4. 50 次零失败意味着什么

在 3.50 dB 的 50 次试验里，观测到的 BLER 为 0，双侧 95% Wilson 区间的上端仍约为 7.1%。这组数据能帮我们定位转折区域，却不足以证明该点满足 1% 的误块率要求。

如果预先选定一个 SNR 点，假设块之间独立、失败概率恒定，且沿用这个双侧 Wilson 区间，那么零次失败时的上端为 $z^2/(n+z^2)$，其中 $z\approx1.96$。要让上端低于 1%，至少需要 **381 次零失败试验**。这个数字只适用于上述统计口径。连续衰落、多次查看结果后再决定停止、从多个 SNR 点里挑最好的点，都会影响证据的解释。

实际操作时，可以先对 3.25 至 3.50 dB 之间加密采样，再用一批独立种子验证选定的工作点。多个 SNR 点共享种子也意味着它们之间存在配对关系，不能将五个不同 SNR 上的零失败合并成某一个点的 250 次试验。

## 五、换到多径信道，MMSE、DFT 和 RKHS 谁更合适

前面的实验故意把信道做得简单。进入多径环境后，接收机还要判断频域起伏有多少来自真实传播、有多少来自噪声。估计器对这个问题的处理方式，会直接影响均衡。

- **MMSE** 利用信道和噪声的统计信息分配观测权重。统计假设与实际信道的匹配程度会影响结果。
- **DFT** 类方法可以把频域导频观测变换到时延域，按有效信道抽头的位置做筛选，再重建频域响应。选择过窄的时延范围容易丢掉实际路径。
- **RKHS** 指再生核希尔伯特空间。直观地说，核函数描述不同位置的信道取值如何关联，估计器利用这种关联从带噪的导频重建信道。
- **已知信道** 作为诊断对照。它帮助研究者观察去掉信道估计误差后还能改善多少，实际接收机并不拥有这个输入。

### 1. 用具体用例读懂“所需 SNR”

[官方接收机性能报告](https://docs.nvidia.com/aerial/lls/test-vectors/performance)中，Group 3 对四接收链 PUSCH 进行测试。下面只取两个单层用例的 MCS 24 列，比较满足该报告传输块错误率（TBER）判据时的输入 SNR。数值越低，表示达到这一判据所需的输入信噪比越低。

| 用例 | 信道 | MMSE | DFT | RKHS | 已知信道 |
|---|---|---:|---:|---:|---:|
| TC7913 | TDLB100-400-Low | 26.25 dB | 26.50 dB | 26.50 dB | 20.50 dB |
| TC7914 | TDLC300-100-Low | 20.75 dB | 18.75 dB | 20.00 dB | 18.50 dB |

在 TC7914 上，DFT 比 MMSE 少需要 2.00 dB，距离已知信道的结果仅有 0.25 dB。换到 TC7913，三种实际估计器只差 0.25 dB，最好的一个与已知信道仍相差 5.75 dB。前一个用例适合检查算法切换能否带来收益，后一个用例更值得深入检查信道跟踪、导频时间间隔和估计误差。仅凭这张表还不能断定哪一种原因占主导。

这里的判据也与上一节的 BLER 扫描不同。报告在所列 SNR 和低 0.25 dB 的位置各运行 5 帧，要求前者 TBER 小于 0.3，后者大于或等于 0.3。0.25 dB 正好是一次搜索步长。因此不应把一个步长的差异直接宣传为稳定增益，更不应拿 MCS 24 的结果去解释上面 MCS 10 的绝对门限。

### 2. 选对接收机性能测试组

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

### 3. GPU 加速该测什么

CUDA Graph 可以减少重复提交相似计算时的开销。对于固定配置、多次执行的仿真任务，可以先预热，再统计单位时间内完成的有效传输块数。若要比较 CPU 与 GPU，至少要写清是否计入首次建图、主机与设备之间的数据拷贝、文件写入和结果同步。

还需固定数值策略。直接从 CPU 的 FP64、Threefry 切到 GPU 的 FP32、Torch 噪声，设备、精度和随机数来源都变了。此时适合比较统计表现，逐个种子出现不同结果并不意外。若目标是评估 DGX Spark 或 GH200 上的实时 cuPHY 处理能力，则要在目标平台准备时隙负载，测量实际执行时间和超时情况。LLS 在一秒里完成了多少次离线试验，无法直接换算成基站能承载多少个小区。

## 六、把结果交给 cuPHY，先弄清三份 HDF5 各自存了什么

前面自定义的 24 PRB 链路适合观察接收机。下面切换到官方目录用例 **PUSCH TC7202**，专门了解测试向量（Test Vector，TV）如何生成和使用。它有独立的配置和用例身份，不能把前面的 9,480 bit 或 3.25 dB 当作它的默认参数。

### 1. 生成一个已有用例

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

### 2. 先检查存储格式，再读数值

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

### 3. 独立检查发射端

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

## 七、接入自己的 AI 信道估计器

假设研究目标是用一个 PyTorch 模型改进 PUSCH 信道估计。最容易解释结果的实验方式，是尽量保留相同的导频提取、均衡、软解调和译码过程，只替换信道估计环节。

Aerial LLS 提供了 `gen_ml_tv_pusch`。它在目录用例上调用自定义估计器，继续生成原有格式的 cuPHY 和 FAPI 文件。第一次调试可以先运行仓库自带的最近邻插值示例，确认维度、幅度和存储路径。该示例无需训练权重，使用 TC7201，需先获取 Git LFS 文件。

```bash
# 在 simulators/lls 下执行，子 Shell 返回后工作目录保持不变
(cd "$(git rev-parse --show-toplevel)" && git lfs pull)
python -m ml.chest.example.generate \
  --output-dir results/tc7201-interpolation --device cpu
```

### 1. 最容易出错的是输入输出坐标

[自定义 ML 接口](https://docs.nvidia.com/aerial/lls/test-vectors/ml)要求回调签名为 `estimate(ls_pilots, *, config)`。接收机先对 DM-RS 解扰并完成正交覆盖码合并，然后把某一个 DM-RS 位置的复数 LS 估计交给模型。

| 项目 | 接口约定 | 用 24 PRB、1 层、4 接收天线、273 PRB 网格举例 |
|---|---|---|
| 输入 | `[6 × n_prb, n_layers, n_rx]` | `[144, 1, 4]` |
| 输出 | `[n_rx, n_layers, n_subcarriers]` | `[4, 1, 3276]` |
| 有效频域宽度 | `12 × n_prb` | 288 条子载波 |
| 分配外区域 | 复数零填充 | 其余 2,988 条子载波置零 |

上表最后一列仅做维度推算。TC7201 具体使用的尺寸要从传入的 `config` 和实际张量读取。若分配起点字段是 `start_prb_one_based`，则输出中的零基子载波起点为 `12 * (start_prb_one_based - 1)`。对第一个 PRB 开始的分配，错一位就会使整段信道估计偏移 12 条子载波。

返回值还要保留输入的设备和复数数据类型，保证所有元素有限，并恢复均衡器所需的物理幅度。神经网络若对输入做了幅度归一化，输出端必须明确如何恢复尺度。模型只输出分配内的 288 个估计值时，应在接口适配层完成全带宽填充。

### 2. 设立内置基线，再比较候选模型

目前这条自定义路径限定为单 UE、无 HARQ、Type 1 且 maxLength 为 1 的 DM-RS，不启用变换预编码或逐 PRG 信道估计。若存在多个 DM-RS 位置，回调会逐位置执行。自定义回调走 prepared Python 接收路径，不能强制要求 CUDA Graph；常规时延估计与补偿也会被绕过，结果里报告的零时延不能解释为物理传播时延为零。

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

## 八、从 LLS 走到真实 4T4R 基站

如果最后要把新算法用在 DGX Spark 或 GH200 搭配 WNC R1220 的实验平台上，可以围绕四个连续的问题安排验证。下表是建议的实验方案。

| 阶段 | 操作 | 进入下一阶段前应能回答的问题 |
|---|---|---|
| 链路级仿真 | 从 AWGN 单层四接收开始，再扩展到受支持的 TDL 用例 | 哪类信道、哪段 SNR、哪些 MCS 上的 BLER 改变了？ |
| 离线数值比对 | 固定用例、输入和接收机设置，对照 cuPHY 中间结果 | 首个显著偏差出现在信道估计、均衡、软比特还是译码？ |
| 目标平台计时 | 通过 `genPerfPattern` 等工具准备时隙负载，在实际平台运行接入了候选实现的 cuPHY | 加入模型后，高负载时的处理时延和超时次数是否满足系统要求？ |
| 射频与空口验证 | 固定 UE 能力、频宽、TDD 配比和尽可能一致的调度条件，分别记录射频线缆与 OTA 表现 | 初传 BLER、HARQ 重传率、有效吞吐量和稳定性是否同步改善？ |

把 `RadioUnit` 写进仿真配置后，仍需在真实平台上单独验证 O-RAN 7.2x 前传、eCPRI 收发、PTP/SyncE、射频增益和收发窗口。生成带有自定义信道估计结果的 HDF5，也不会自动把 Python 模型安装到实时 cuPHY 中。部署阶段还要落实模型推理、数据布局、内存管理和时隙调度。

在实际测量中，尤其要区分调度器自适应和接收机改进。同一台 UE 在信道改善后可能被分配更高 MCS，此时 BLER 变化不大，吞吐量却提高了。比较两次实验时，可以先锁定或按 MCS、PRB 数和层数分组查看初传 BLER，再观察开启自适应调度后的有效吞吐量。这两组数据分别说明接收机本身和整个系统发生了什么变化。

## 结语

回到开头，0.25 dB 在这组试验里改变了 31 个传输块的译码结果。若要验证一个新估计器能否带来类似收益，最值得保留的是那张按种子配对的转移表。把横纵轴从两个 SNR 点换成基线接收机和候选接收机，保持接收输入一致，就能同时数出新算法救回了多少块，又让多少原本能通过的块失败。

假如两种算法的平均 BLER 恰好一样，但失败的块并不相同，曲线会重叠，转移表却会告诉你下一步该检查哪些样本。沿着这些样本回到 DM-RS、均衡符号和 LLR，再用独立数据和目标硬件检验结论，这就是链路级仿真对接收机研发最有用的地方。

---

## 资料与复现入口

- [NVIDIA Aerial LLS 概览](https://docs.nvidia.com/aerial/lls/overview.html) · [功能支持范围](https://docs.nvidia.com/aerial/lls/capabilities) · [SDK 源码目录](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/simulators/lls)
- [安装指南](https://docs.nvidia.com/aerial/lls/installation) · [Python API](https://docs.nvidia.com/aerial/lls/experiment-api) · [命令行参考](https://docs.nvidia.com/aerial/lls/reference/commands)
- [PUSCH 接收链](https://docs.nvidia.com/aerial/lls/pusch/receive) · [单次仿真与星座图](https://docs.nvidia.com/aerial/lls/tutorials/simulation) · [BLER 曲线与原始数据下载](https://docs.nvidia.com/aerial/lls/bler)
- [MATLAB 一致性比较](https://docs.nvidia.com/aerial/lls/test-vectors/compliance) · [各测试组性能数据](https://docs.nvidia.com/aerial/lls/test-vectors/performance) · [生成测试向量](https://docs.nvidia.com/aerial/lls/test-vectors/generation) · [自定义信道估计与波束赋形](https://docs.nvidia.com/aerial/lls/test-vectors/ml)

**数据版本说明**　本文复算使用的公开 JSON 记录时间为 2026 年 11 月 26 日（UTC），其中的源代码修订标识为 `25fcf3252fba210f71d10e57a006e43564678e78`。这是公开试验保留的版本信息。使用新版 SDK 复现时，建议一并记录本地 Git 提交、依赖锁文件、场景 YAML、执行设备与每个种子的输出。
