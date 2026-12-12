# 从东京街区的多径信道到 5G 吞吐量：深入 NVIDIA Aerial asim-ran

把同一台基站从 4T4R 换成 64T64R，街角那部手机一定能下载得更快吗？

看覆盖图，我们能判断哪条街的接收功率更高。打开射线追踪结果，还能知道信号绕过了哪栋楼、经过几次反射。但要解释手机最后收到了多少有效数据，还得回答另一组问题。它接入了哪一个小区？调度器给了它多少频域资源？这些资源用了几层空间流？传输块是否一次就通过了 CRC？

[NVIDIA Aerial Sample Apps 中的 asim-ran](https://github.com/NVIDIA/aerial-sample-apps/tree/main/asim-ran) 把这些问题放进同一次仿真。Aerial Omniverse Digital Twin（AODT）计算无线传播，asim-ran 在 GPU 上重建频域信道，驱动小区关联、L2 调度、链路自适应、HARQ 和 L1 物理层仿真。最后，每一次传输尝试都可以回到结果表中检查。

本文沿着官方东京街区示例，先追踪一个时隙里发生的事情，再搭建两个可复现的对照实验。读完后，可以用同一套方法判断吞吐量下降究竟是因为信道变差、调度资源减少，还是拿到了资源却没能成功解码。

> **版本与验证范围**　本文对应 asim-ran 1.0.0，源码固定在 [0f3d1f31](https://github.com/NVIDIA/aerial-sample-apps/tree/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran)。[发行说明](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/CHANGELOG.md)列出的验证组合是 AODT 1.6.0 与 Aerial CUDA-Accelerated RAN 26-1.1。文中的双径算例使用仓库函数的 NumPy 路径计算。部署步骤依据源码和官方说明整理，未在本文环境中完成 GPU 全链路运行。吞吐量示例为计算演示，未作为平台实测值。

## 1. AODT 1.6.0 把 RAN 仿真移到了哪里？

如果已经跑通 AODT 的 `example_client.py`，你可能看到过服务连接成功、传输模式为 `LOCAL_IPC`、场景加载成功等信息。下一步打开结果，却找不到每个 UE 的 MCS、PRB 分配和 CRC。原因在于 AODT 1.6.0 对软件职责做了调整。

根据 [AODT 1.6.0 发行说明](https://docs.nvidia.com/aerial/aodt/release-notes)，RAN 仿真迁到了独立的 asim-ran 示例。AODT 场景保留 RU、UE、天线、位置和传播参数。DU 归属、调度及链路自适应由应用侧处理。旧配置中的部分 RAN 字段也随之移出 AODT。

### 1.1 哪些组件需要单独构建？

| 已有组件或程序 | 它负责的工作 | 运行 asim-ran 时怎么处理 |
| --- | --- | --- |
| AODT 服务栈 | 加载场景、执行电磁射线追踪、生成信道冲激响应 | 已有兼容的 1.6.0 服务且能访问所需资源时，可以复用 |
| AODT 示例客户端 | 验证连接、场景配置与数据传输 | 可用于前置检查。运行 asim-ran 前先结束占用服务的客户端 |
| `asim-ran-devel` | 提供 CUDA、编译工具、CuPy、PyArrow 等环境 | 按官方流程单独构建，已有 AODT 客户端镜像不能直接替代 |
| `_ran` | 将 C++/CUDA 控制器和 cuPHY、cuMAC 能力暴露给 Python | 在 asim-ran 容器内编译，构建产物保存在宿主机目录 |
| [asim-mc](https://github.com/NVIDIA/aerial-sample-apps/tree/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc) | 求解线天线阵列互耦，计算有源单元方向图 | 三个基础 RAN 示例均可直接使用预设天线模型，无需先运行它 |

对已部署 AODT 的实验室，最短路径是保留现有服务，补上 asim-ran 镜像和对应原生模块。官方离线示例使用虚拟 RU 与 UE，运行时不要求连接实体 O-RU、PTP 主时钟、前传交换机或商用终端，也无需另外启动 OAI 核心网。

### 1.2 一次运行涉及两套容器和两条数据通路

```mermaid
flowchart TD
    S["scenario.py"] --> M["main.py 与 AODT 客户端"]
    J["config_ran.json"] --> B["原生 RAN 控制器 BECtrl"]
    M -->|"gRPC 50051，启动场景并请求信道"| E["AODT 电磁求解器"]
    O["本地 S3 中的地图和材料"] --> E
    E -->|"CUDA IPC，共享 CIR 缓冲区"| C["CuPy 重建频域信道"]
    C --> B
    B --> L["本地 Parquet、日志与配置快照"]
    E -->|"按场景选择导出"| D["S3 上的传播结果与 Iceberg 表"]
```

*图 1　同一主机、同一块 GPU 上的典型部署。AODT 服务可持续运行，asim-ran 容器默认随一次仿真创建和退出。*

**gRPC 管理请求，CUDA IPC 交付大块信道数据。** 客户端通过 `localhost:50051` 启动场景、获取状态、指定批次和时隙。满足同机同卡条件时，客户端可以直接映射服务端的 GPU 缓冲区，读取路径增益和时延。

这里的“零拷贝”有明确范围。它描述 CIR 缓冲区如何跨进程共享。后续 DFT 计算仍要分配中间数组，调度器也可能保留单独的 CFR 副本。即使日志显示 `LOCAL_IPC`，大规模阵列仿真依然可能耗尽显存。

[main.py](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/main.py) 还会检查协商结果。若没有得到 `LOCAL_IPC`，当前入口会退出。AODT 客户端支持远程传输，并不意味着默认示例会自动切换到较慢的远程路径。

## 2. 先读三个示例，避免做出不公平的比较

仓库 [README](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/README.md) 列出的三组基础示例都使用东京地图 `test_data/maps/tokyo`，载频 3.6 GHz，RU 辐射功率 43 dBm，UE 辐射功率 26 dBm，RU 高度 2.5 米，移动性随机种子为 42。三个目录的 `config_ran.json` 在本文版本中完全一致，关键区别集中在 `scenario.py`。

| 示例 | RU 与 UE | 每个时隙的信道采样数 | 总时隙 | 模拟时间 | 适合检查 |
| --- | --- | ---: | ---: | ---: | --- |
| [basic_1ru_1ue](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/examples/basic_1ru_1ue/scenario.py) | 1 个 4T4R RU，1 个 UE | 1 | 1 | 0.5 ms | 环境、连接、信道重建、最小输出 |
| [basic_1ru_1ue_64t64r](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/examples/basic_1ru_1ue_64t64r/scenario.py) | 1 个 64T64R RU，1 个 UE | 1 | 20 | 10 ms | 大阵列、预编码和显存预算 |
| [basic_2ru_4ue](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/examples/basic_2ru_4ue/scenario.py) | 2 个 4T4R RU，4 个 UE | 14 | 20 | 10 ms | 小区关联、多用户调度与时隙内信道变化 |

在 30 kHz 子载波间隔下，一个 NR 时隙为 0.5 ms，20 个时隙才是一个 10 ms 无线帧。表中的时间是无线系统经历的模拟时间。AODT 为不同位置和天线组合求解传播路径，再执行物理层处理，实际运行耗时取决于场景和计算量。

这三个示例最值得先记住两个差别。

**第一，4T4R 的最小示例只跑一个时隙。** 默认时隙序列从下行开始。即使这个时隙产生有效数据，也无法由此评价上行表现、重传历史或长期调度公平性。拿它和 64T64R 的 20 个时隙直接比较，时间窗口已经不同。

**第二，采样数为 1 仍然模拟一个完整 NR 时隙。** [原生控制器](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src_ran_ctrl/be_ctrl/src/be_ctrl.cu)把这种处理称为 hold，即用一个信道样本覆盖时隙内的 14 个符号。采样数为 14 时，控制器消费逐符号信道，可以保留时隙内的变化。它影响信道的时间粒度，不会把 NR 时隙缩短到原来的十四分之一。

还有一个会影响计时的细节。最小示例主动登记了 `DBTable.CIRS`，并启用服务端 Parquet 导出。64T64R 示例配置了导出目标，但没有主动登记同一张表。双 RU 示例也没有启用这项导出。若比较运行速度，应先统一这些 I/O 选项。

## 3. 从两条传播路径开始，理解 GPU 上的 CIR → CFR

### 3.1 为什么接收功率相近，某些频段却更难解码？

假设手机同时收到一条直达径和一条建筑反射径。两条路径的传播距离不同，同一频率上的信号可以相互加强，也可以相互抵消。频率变化后，两条路径的相对相位也随之变化。这就是频率选择性衰落的一种来源。

AODT 给出的是信道冲激响应（CIR），包括各条路径的复增益和时延。调度与 OFDM 物理层需要知道不同频点、不同天线对上的复信道，因而客户端要先重建信道频率响应（CFR）。

[reconstruct_cfr_dft()](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/channel_client.py) 使用下式。设 $N$ 为 FFT 长度，$\Delta f$ 为子载波间隔，第 $p$ 条路径的复增益和时延分别为 $a_p$ 和 $\tau_p$。

$$
f_n=(n-N/2)\Delta f,\qquad
H[n]=\frac{1}{\sqrt{N}}\sum_{p=1}^{P}a_p
\exp(-j2\pi f_n\tau_p)
$$

这里的 $f_n$ 是以中心频率为原点的频偏。源码对无效路径先做过滤，剔除时延不小于 1 秒的占位项以及零增益项。计算相位及求和时使用更高精度，最后把 CFR 转成 `complex64`。

FFT 长度 4096 和有效子载波数 3276 也要分开看。273 PRB × 12 子载波 × 30 kHz 对应 98.28 MHz 的资源网格宽度。4096 × 30 kHz 则为 122.88 MHz 的 FFT 频率跨度。配置中的 100 MHz 是标称信道带宽。

### 3.2 一个可以单独执行的双径实验

令第一条路径的增益为 1，第二条为 0.5，两者时延差约 166.67 ns。每经过 6 MHz，两条路径的相对相位就多转一圈。因而在中心频率附近同相叠加，在偏离中心 3 MHz 的位置反相叠加。

在 `asim-ran/` 目录、具备 NumPy 的 Python 环境中，可以直接调用示例源码的数学函数。这个小实验不需要启动 AODT。

```python
import numpy as np
from src.channel_client import reconstruct_cfr_dft

h = reconstruct_cfr_dft(
    gains=[1.0, 0.5],
    delays=[0.0, 1 / 6_000_000],
    fft_size=4096,
    scs_hz=30_000,
    xp=np,
)

for n in (2048, 2148, 2248):
    offset_mhz = (n - 2048) * 0.03
    relative_db = 20 * np.log10(abs(h[n]) / abs(h[2048]))
    print(f"{offset_mhz:4.1f} MHz  {abs(h[n]):.7f}  {relative_db:6.2f} dB")
```

| 相对中心的频偏 | FFT 索引 | 归一化后的信道幅度 | 相对中心的幅度变化 |
| ---: | ---: | ---: | ---: |
| 0 MHz | 2048 | 0.0234375 | 0.00 dB |
| 3 MHz | 2148 | 0.0078125 | −9.54 dB |
| 6 MHz | 2248 | 0.0234375 | 0.00 dB |

只用两条路径，就能在相隔 3 MHz 的位置制造出约 9.54 dB 的差别。换成多用户场景，不同 UE 的深衰落频点还可能错开。调度器可以利用这种差异，把某组 PRB 交给当前更适合使用它的用户。要验证调度器是否真的这样做，还需要查看实际分配记录。

### 3.3 信道张量有多大？

在 [ChannelClient._reconstruct()](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/channel_client.py) 中，每个 RU 分别生成一个五维复数数组。五个维度依次是本次请求的 UE 数、时隙内信道样本数、FFT 点数、UE 天线数和 gNB 天线数。

以一个 RU、一个 UE、4096 点 FFT、UE 侧 4 根天线为例，`complex64` 每个元素占 8 字节。单份 CFR 的存储量可直接计算。

| gNB 天线数 | 每时隙样本数 | 复数元素个数 | 单份 CFR 大小 |
| ---: | ---: | ---: | ---: |
| 4 | 1 | 65,536 | 0.5 MiB |
| 4 | 14 | 917,504 | 7 MiB |
| 64 | 1 | 1,048,576 | 8 MiB |
| 64 | 14 | 14,680,064 | 112 MiB |

把 4T4R 单采样改为 64T64R 逐符号采样，单份 CFR 就扩大了 **224 倍**。若一个 64T64R RU 同时请求 4 个 UE 的逐符号信道，仅该 RU 的这一份输出就有 448 MiB。实际峰值还要加上路径数据、临时相位矩阵、调度副本、cuPHY 工作区和 AODT 求解器的内存。

64T64R 示例专门设置了 `vram_budget_bytes=25_000_000_000`，约为 23.28 GiB。这是给 **AODT 电磁求解器**的预算，给共享 GPU 上的 RAN 留出空间。它既不表示整个应用只消耗 25 GB，也不能作为 GPU 的最低容量要求。


## 4. 跟着源码走完一个时隙

### 4.1 一次会话怎样开始？

入口 `main.py` 先动态加载 `scenario.py`，调用其中的 `build()`，拿到 YAML 字符串。这个字符串有两个消费者。AODT 服务端接收完整 YAML，创建电磁场景。本地的 [scenario_yaml.py](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/config/scenario_yaml.py) 从同一份 YAML 读取节点、发射功率、频率、阵列和时间轴，构造 RAN 参数。

把两端共用的信息只写一遍，可以减少场景和控制器之间的配置分歧。仍需注意三处转换。

- 场景使用 MHz、kHz 和 dBm，控制器接口需要 Hz 和 W。示例的 43 dBm 约为 19.95 W，26 dBm 约为 0.398 W。不要把转换后的瓦数重新填回 `radiated_power_dbm`。
- AODT 的水平与垂直阵元位置先相乘，再计入极化数。64T64R 示例的 8 × 4 个位置采用双极化，得到 64 个端口。
- 当前适配层把所有 RU 分配给同一个 DU，并为每个 UE 设置默认 BLER 目标 0.1。若研究不同 UE 的 BLER 目标，需要改动这一层的映射，仅在场景 YAML 中添加旧版字段不能实现。

场景启动后，[RanOrchestrator](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/orchestrator.py) 查询服务端实际加载的 RU、UE、批次数和每批时隙数，以服务端返回的循环边界驱动仿真。对于自动生成的 UE，若生成点与建筑物冲突，实际加载数量可能变少。做批量实验时，首先记录启动日志中的 `rus`、`ues`、`batches` 和 `slots/batch`。

### 4.2 初始关联和周期更新

每个批次的第一个时隙都要执行边界清理和初始关联。此时调度器还不知道谁属于哪一个小区，程序会检查所有 RU–UE 组合，先取双方第一处天线位置对应的极化通道，用首个符号的 CFR 建立关联。后续传输仿真才按请求使用完整阵列。

[asim.hpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src_ran_ctrl/asim_lib/asim.hpp) 中的周期关联更新根据各小区的信道功率、总接收功率与噪声构造质量指标。当前实现中，最优候选的指标低于 −12 dB 时可以解除关联。已经接入的 UE 则会比较最佳候选与原服务小区的质量，提升超过 0.5 dB 才触发相应的切换判断。

这些数值属于当前算法实现。它们不能直接当作商用网络的 A3 事件参数，也不能由一次 `cell_id` 变化推导出完整的 RRC 切换时延。

在双 RU 场景里还有一个细节。某个 UE 由 RU 1 服务，也可能受到 RU 2 的干扰。控制器会汇集参与传输的 UE，让多个 RU 的信道都覆盖这些用户。因此仿真的计算量还取决于需要评估多少条潜在干扰链路。

### 4.3 MAC 使用 CFR 与使用 SRS，时序有什么区别？

这里是 [RanEngine._run_slot_pipeline()](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/ran_engine.py) 最值得读的一段。`MAC CSI` 改变了调度决策可以看到什么，以及程序何时请求完整信道。

```mermaid
flowchart TD
    A["选出候选 UE"] --> B{"MAC 使用哪种 CSI？"}
    B -->|"CFR"| C["取得候选 UE 当前时隙的信道"]
    C --> D["对调度副本做时延补偿"]
    D --> E["依据当前 CFR 调度"]
    B -->|"SRS"| F["依据已有 SRS 估计调度"]
    F --> G["取得已调度 UE 的当前信道"]
    E --> H["对传输仿真使用的 CFR 做时延补偿"]
    G --> H
    H --> I["运行 PHY 和信道仿真"]
    I --> J["记录 CRC、SINR 和资源分配"]
```

*图 2　两种 MAC CSI 模式下的数据时隙处理。图中省略批次初始化、关联更新和独立的 SRS 时隙处理。*

**CFR 模式先看当前信道，再调度。** 调度器可以利用当前仿真信道提供的信息。这是一组有用的参考条件，适合观察在较充分的 CSI 下，资源分配和链路自适应能做到什么程度。

**SRS 模式先利用已有估计调度，再获取本次传输的信道。** 估计来自此前可用的 SRS 观测。用户一旦移动，估计时刻和实际发送时刻之间的差值就会产生影响。应用仍然需要当前信道来模拟数据传输，因此选择 SRS 不会关闭 AODT 射线追踪。

还要把 `MAC CSI` 和 `Beamformers CSI` 分开。前者给调度器使用，后者决定生成波束权重时参考哪类信道。研究 CSI 老化时，先只改变其中一个字段，才能判断变化发生在哪个环节。使用 SRS 时还要确认时隙图案里有 SRS 机会，并留出初始估计建立的时间。

### 4.4 一次 CRC 失败会改变后续哪些决策？

调度器确定用户、频域资源、传输层数和 MCS 后，控制器调用 PHY 和信道仿真，得到接收质量及传输块校验结果。此时可以沿着两个时间尺度观察错误的影响。

**对当前传输块，HARQ 决定是否重传。** 1.0.0 最多允许一次初传和三次重传，采用非自适应重传。重传沿用原来的 PRB 分配、层数和 MCS。原生代码中的冗余版本顺序为 `0 → 2 → 3 → 1`，所以 `rv=2` 通常对应第一次重传，不能按“第二次重传”解读。

**对后续新传输，链路自适应继续选择 MCS。** 示例采用 OLLA。阅读结果时要把初传误块率、每次发送的失败比例和重传后最终丢块率分开。默认 BLER 目标 0.1 是配置值，短短 20 个时隙不会自动得到 10% 的观测误块率。

## 5. 两份配置文件，分别应该改什么？

### 5.1 scenario.py 控制传播场景

示例通过 AODT 的 Python 配置构建器创建场景。复制示例时建议连同 `assets.yml` 一起复制，它给出了 RU、UE、材料、散射体、植被和面板等资源在对象存储中的路径。

| 想研究的问题 | 对应设置 | 控制变量时的注意事项 |
| --- | --- | --- |
| 更换街区或建筑场景 | `SCENE`、`assets.yml` | 核对地理坐标、笛卡尔坐标和场景原点 |
| 更换天线阵列 | `set_default_panel_ru()` | 同时记录极化、间距、倾角和功率约定 |
| 移动 RU 或 UE | `set_position()`、`add_waypoint()` | 仿真时长要足以让终端走完关心的路段 |
| 观察时隙内变化 | `realizations_per_slot` | 当前仅支持 1 或 14 |
| 控制射线追踪复杂度 | `set_ray_tracing_model()` | 交互次数、发射射线数与最大路径数分别影响计算量和传播细节 |
| 固定移动性 | `set_seed()` | 相同移动性种子不能保证所有 GPU 运算逐位一致 |
| 限制求解器设备内存 | `set_em_solver_footprint()` | 为信道重建与 RAN 原生模块预留余量 |
| 导出额外传播数据 | `add_tables_to_db()` 等 | 批量跑性能实验时记录是否开启导出 |

东京示例启用了宽带模式，采用方向性漫散射模型，`interactions=5`、`max_num_paths_per_ant_pair=1024`、`emitted_rays_in_thousands=500`。最后一个量的单位是千条射线，对应 50 万条。1024 是每对天线允许的路径上限，实际有效路径数由传播环境决定。

### 5.2 config_ran.json 控制无线资源和链路策略

以下内容来自官方 [双 RU 示例配置](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/examples/basic_2ru_4ue/config_ran.json)。不要只看字段名还原系统行为，部分参数受阵列模式或编译选项约束。

| 字段 | 默认值 | 实际作用 |
| --- | --- | --- |
| `Simulation pattern` | 1 | 选取 `TDD patterns` 中键为 `"1"` 的序列 |
| `Scheduler Mode` | `PF` | 比例公平调度。4T4R 还可对照 `RR` 轮询 |
| `Max scheduled UEs per TTI - dl/ul` | 分别为 6 | 上下行各自的配置上限，实际调度数由关联和资源决定 |
| `DL HARQ enabled`、`UL HARQ enabled` | 均为 1 | 两个方向分别控制重传 |
| `MAC CSI`、`Beamformers CSI` | 均为 `CFR` | 分别决定调度和波束计算的 CSI 来源 |
| `Beamforming Grp Level` | `PRBG` | 以 PRB 组为粒度配置波束处理，实际启用与阵列模式有关 |
| `pusch channel estimation`、`srs channel estimation` | 均为 `MMSE` | 分别配置上行数据信道与探测信号的估计方法 |
| `MCS selection mode` | `OLLA` | 外环链路自适应 |
| `Fixed UE layers - dl/ul` | 开关均为 0，备选值为 2 | 固定层数功能关闭，不能因此认定用户一直使用双层 |
| `RX FT filename` | 空字符串 | 默认不保存接收端频率–时间网格 |

### 5.3 DDDSUUDDDD 里有多少个数据时隙？

默认图案有 10 个字符，周期为 5 ms。按程序的用途拆开，便于理解一个 20 时隙示例究竟观察了多少次上行传输机会。

| 周期内时隙编号 | 类型 | 示例用途 |
| --- | --- | --- |
| 0、1、2 | D | 下行数据 |
| 3 | S | SRS 专用 |
| 4、5 | U | 上行数据 |
| 6、7、8、9 | D | 下行数据 |

一个周期是 7 个 D、1 个 S、2 个 U。20 个时隙正好两个周期，即 **14 个下行、2 个 SRS、4 个上行数据时隙**。这里的 S 按应用的 SRS 专用语义解释，不能直接套用某份现网 TDD 特殊时隙中的下行、保护和上行符号配比。

这也解释了为什么 `telemetry.parquet` 不一定有 20 行。数据表按实际传输记录写入，同一时隙可能有多个用户，SRS 和没有数据传输的时隙则不产生对应的数据传输行。

### 5.4 首版支持范围

| 项目 | asim-ran 1.0.0 的边界 |
| --- | --- |
| NR 参数 | 100 MHz、273 PRB、30 kHz SCS、4096 点 FFT。适配层直接使用 100 MHz |
| 阵列 | UE 为 4T4R。RU 为 4T4R 或 64T64R，同一侧共享面板配置 |
| 共享参数 | 所有 RU 的频率、辐射功率、FFT 与 SCS 需一致，所有 UE 的辐射功率需一致 |
| 4T4R | SU-MIMO，不施加该示例的波束赋形。可比较 PF 与 RR |
| 64T64R | 正则化 ZF 波束赋形，当前控制器只接受 PF 调度 |
| 接收、导频及资源 | MMSE-IRC 接收，DMRS 固定在符号 2、3、10、11，按每组 4 个 PRB 调度 |
| SRS | 4 天线 RU 可使用最多 14 个符号，64 天线 RU 可使用最多 4 个符号 |
| 机器学习选项 | 缺少配套模型时，Python 预检查拒绝 PUSCH/SRS 的 `ML` 和 MCS 的 `DRL` |
| 小区规模 | PDSCH 编译常量为 12。配置更多 RU 可能通过启动检查，但同一时隙超过 12 个有用户被调度的小区时会失败 |
| 链路自适应 | 层数选择仍有优化空间，SINR 到 MCS 的查找表按单层 AWGN 构建，多层场景可能产生偏差 |

这些约束直接影响实验解释。比如，切换到 64T64R 时，阵列规模和波束处理都会改变。由此观察到的吞吐变化，是当前系统配置共同作用的结果，不能单独归因于天线数量。另一个例子是 12 小区上限，它反映样例内部的编译尺寸，不能据此推断某台 GPU 能够实时承载 12 个商用小区。


## 6. 从已有 AODT 环境启动 asim-ran

下面使用 Linux、单机单卡、默认本地 S3 的部署方式。命令按同一个 Bash 终端连续执行。示例使用宿主机 GPU 0，若 AODT 在其他 GPU 上运行，请同步修改客户端设备编号。

### 6.1 先判断哪些步骤可以跳过

如果之前已经在 DGX Spark 或 GH200 上跑通 AODT 1.6.0，可以先看四项信息。

```bash
nvidia-smi --query-gpu=index,name,uuid,compute_cap --format=csv
docker compose version
docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Ports}}'
docker image ls --format '{{.Repository}}:{{.Tag}}' | grep -E 'aodt|asim-ran'
```

检查服务端是否已发布 50051 端口、哪个 GPU 正在执行仿真、当前使用的镜像标签，以及宿主机有没有 `asim-ran-devel`。如果 AODT 已经正常提供服务，**跳过第 6.4 节启动新服务的命令**，避免第二套容器争用已有端口和 GPU。

此前端到端跑通 `example_client.py`，说明该客户端可以访问 AODT。asim-ran 还要单独完成 CUDA 工具链、cuPHY、cuMAC 和 `_ran` 的构建与运行验证。仓库 Dockerfile 为 CMake 下载区分了 `x86_64` 和 `aarch64`，这只能证明构建脚本考虑了两种主机架构。本文核对的版本说明没有给出 DGX Spark 上这三组 RAN 示例的完整性能或容量数据。

### 6.2 取源码并锁定子模块

新建工作目录时可以只初始化 asim-ran 所需的子模块，不必同时下载 OCUDU 工程。系统应已安装 Git LFS、Docker、NVIDIA Container Toolkit 和 Docker Compose v2。

```bash
git lfs install
git clone https://github.com/NVIDIA/aerial-sample-apps.git
cd aerial-sample-apps
git checkout 0f3d1f3144de53cc039e7bed20d54202592ec096
git submodule update --init --recursive -- asim-ran/external
cd asim-ran

AODT="$PWD/external/aerial-omniverse-digital-twin"
git -C "$AODT" lfs pull
git submodule status --recursive
```

如果已经有完整仓库，可以从现有的 `aerial-sample-apps/asim-ran` 目录开始，先核对当前提交和子模块版本。本文选择固定提交，以免后续默认配置或字段发生变化。

四个直接依赖各有用途。`MatX` 提供 CUDA 张量计算，`hdf5` 支持网格数据读写，`aerial-cuda-accelerated-ran` 提供 cuPHY、cuMAC 等原生依赖，`aerial-omniverse-digital-twin` 提供匹配的 AODT 客户端源码和服务端部署文件。

### 6.3 单独构建 asim-ran 镜像

```bash
scripts/build_image.sh
docker image inspect asim-ran-devel --format '{{.Id}}'
```

[scripts/build_image.sh](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/scripts/build_image.sh) 先从 CUDA-Accelerated RAN 子模块复制 `fmtlog.patch`，再调用 Docker 构建。直接进入 `container/` 执行裸 `docker build` 可能缺少这一步。

[Dockerfile](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/container/Dockerfile) 以 `nvcr.io/nvidia/cuda:12.9.1-devel-ubuntu24.04` 为基础，安装 GCC 12、CMake、TensorRT 开发依赖、MathDx、CuPy、PyArrow 与 pybind11 等。这里的 CUDA 版本属于 asim-ran 容器，和服务端镜像中的工具链需要分别核对。

若宿主机需要代理，可以只对这一条构建命令传入 Docker 预定义的代理参数。下面命令等价于先准备官方补丁，再用同一构建上下文生成镜像。请把示例地址换成构建网络实际可达的代理。

```bash
cp external/aerial-cuda-accelerated-ran/cuPHY-CP/container/patches/fmtlog.patch \
  container/fmtlog.patch

docker build \
  --build-arg HTTP_PROXY=http://proxy.example.com:7890 \
  --build-arg HTTPS_PROXY=http://proxy.example.com:7890 \
  --build-arg ALL_PROXY=http://proxy.example.com:7890 \
  -t asim-ran-devel container/
```

正常联网时只执行官方构建脚本即可。代理参数只作用于这次镜像构建。根目录 [CMakeLists.txt](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/CMakeLists.txt) 还通过 `FetchContent` 获取 `nlohmann/json` v3.7.3，获取时机位于首次原生配置阶段。规划离线环境时，应在联网环境中把首次编译也走完，并保留匹配的源码和构建目录。仅有 `docker save` 导出的镜像，不能证明首次运行已经不再需要下载。

### 6.4 仅在没有运行中的 AODT 服务时执行

```bash
AODT="$PWD/external/aerial-omniverse-digital-twin"
TAG="$(id -un)"
AODT_VERSION_TAG="$TAG" "$AODT/deploy/build.sh"
GPU=0 AODT_VERSION_TAG="$TAG" "$AODT/deploy/up.sh"
AODT_VERSION_TAG="$TAG" "$AODT/deploy/ps.sh"
```

构建和启动使用同一标签。AODT 本地栈包括仿真服务、GIS 服务和配套基础设施。默认本地部署会使用 VersityGW 提供 S3 兼容存储。东京示例依赖 `test_data/maps/tokyo` 和 `test_data/assets`，第一次在新卷启动时需要准备好地图和资产包。

若出现 `NoSuchKey`，先检查 AODT 子模块的 `resource/demo_tokyo_map.zip` 和 `resource/assets.zip` 是否通过 Git LFS 下载完整，再检查对象存储中的目录层级。已有数据卷不会因为代码更新就自动补齐缺失对象。确认目标存储和已有对象后，可按 [AODT 部署说明](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/main/deploy/README.md) 的 `seed_demo_map.sh` 流程补充资源。

这里有两个地址服务于不同的访问者。`localhost:50051` 是 asim-ran 客户端访问宿主机映射的 gRPC 端口。`http://local-s3:9000` 则由 AODT 服务端在 Compose 网络中解析。客户端能连到 50051，仍然可能遇到服务端无法读取 S3 地图的问题。

### 6.5 运行最小示例

在 `asim-ran/` 下执行。给本轮实验单独建立目录，避免新旧数据混在一起。

```bash
RUN_ROOT="runs/$(date +%Y%m%d_%H%M%S)"
mkdir -p "$RUN_ROOT"
git rev-parse HEAD > "$RUN_ROOT/revision.txt"
git submodule status --recursive > "$RUN_ROOT/submodules.txt"
docker image inspect asim-ran-devel --format '{{.Id}}' > "$RUN_ROOT/image-id.txt"

GPU=0 scripts/run.sh \
  --scenario examples/basic_1ru_1ue/scenario.py \
  --config_ran examples/basic_1ru_1ue/config_ran.json \
  --server_address localhost:50051 \
  --output_dir "$RUN_ROOT/smoke"
```

第一次执行时，`scripts/run.sh` 会在容器里调用 [scripts/build.sh](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/scripts/build.sh)。它先编译原生 `_ran` 模块，再构建 `aodt_client`，然后生成 `build/env.sh`。镜像已经构建完成，第一次运行仍可能花较长时间编译 CUDA 代码。可在另一个终端进入同一目录查看进度。

```bash
tail -F build/logs/ran_build.log build/logs/aodt_client_build.log
```

建议按下面的顺序检查最小实验。表中列的是源码提供的检查点，并非本机运行日志。

| 检查点 | 应当确认什么 |
| --- | --- |
| 原生构建 | `_ran` 与 `aodt_client` 均完成安装，`build/env.sh` 已生成 |
| 会话启动 | 日志中的 RU、UE、批次和每批时隙数量与最小示例一致 |
| 信道传输 | 首次申请 CIR 后，检查 `CIR transport mode: LOCAL_IPC` |
| 正常结束 | 进程退出码为 0，终端出现 `run complete: 1 slots` |
| 结果可读 | 查看 `provenance_manifest.json` 的行数，再检查对应文件 |

如果服务端已有其他客户端占用，应先协调释放会话。`--force` 会接管已有连接，可能打断同一服务上的其他实验。

### 6.6 启动双 RU 和 64T64R 场景

最小实验通过后，按顺序运行下面两条命令。双 RU 先验证多链路，64T64R 再验证阵列规模和显存压力。

```bash
GPU=0 scripts/run.sh \
  --scenario examples/basic_2ru_4ue/scenario.py \
  --config_ran examples/basic_2ru_4ue/config_ran.json \
  --server_address localhost:50051 \
  --output_dir "$RUN_ROOT/multi"

GPU=0 scripts/run.sh \
  --scenario examples/basic_1ru_1ue_64t64r/scenario.py \
  --config_ran examples/basic_1ru_1ue_64t64r/config_ran.json \
  --server_address localhost:50051 \
  --output_dir "$RUN_ROOT/array64"
```

运行脚本把宿主机当前项目挂到容器的 `/asim-ran`，把 AODT 源码挂到 `/aodt`。容器退出后，挂载目录中的编译缓存和结果仍然存在。自定义路径时，输出目录用项目内的相对路径最方便，未挂载的容器路径可能随容器退出而消失。

### 6.7 复用本地源码与调试容器

若已有单独的 AODT 1.6.0 源码树，例如 `$HOME/aodt_1.6.0`，可以用 `AODT_DIR` 指定。这个变量控制挂载、编译哪一份客户端源码，服务端地址仍由 `--server_address` 指定。

```bash
GPU=0 AODT_DIR="$HOME/aodt_1.6.0" BUILD_DIR=build_aodt160 \
  scripts/run.sh \
  --scenario examples/basic_1ru_1ue/scenario.py \
  --config_ran examples/basic_1ru_1ue/config_ran.json \
  --server_address localhost:50051 \
  --output_dir "$RUN_ROOT/local_client"
```

这里刻意使用新的 `BUILD_DIR`。构建脚本发现旧的 `aodt_client/pysite/aodt_client` 已存在时，会跳过客户端编译。只换 `AODT_DIR` 而继续复用旧缓存，可能仍调用上一版客户端。更换 GPU 架构时也可用不同的构建目录隔离 CMake 缓存。

| 变量 | 默认值或要求 | 使用场景 |
| --- | --- | --- |
| `GPU` | 必填 | 宿主机物理 GPU 编号，和服务端保持一致 |
| `IMAGE` | `asim-ran-devel` | 构建镜像时指定标签 |
| `DEVEL_IMAGE` | `asim-ran-devel` | 运行时指定之前构建的镜像 |
| `KEEP_CONTAINER` | `0` | 设为 1 可复用常驻开发容器 |
| `CONTAINER` | `asim-ran-dev` | 选择开发容器名称，多人实验可分别设置 |
| `NETWORK` | `host` | 改网络模式后需重新核对服务端路由 |
| `AODT_HOST_IP` | 从宿主机路由推断 | 多网卡场景下，核对其是否与服务端识别的主机地址一致 |
| `CUDA_ARCH` | 通过 `nvidia-smi` 推断 | 指定首次配置时使用的 CUDA 架构 |
| `BUILD_DIR` | `build` | 隔离不同源码、GPU 架构或工具链的构建结果 |

需要调试 Python 或原生绑定时，可执行 `GPU=0 scripts/shell.sh` 进入开发容器。首次在容器里运行 `scripts/build.sh`，再执行 `source build/env.sh`。此后可以单独调用 `python3 main.py --help`，或者直接检查 `import _ran` 与 `import aodt_client` 是否成功。


## 7. 仿真结束后，怎样看懂结果？

### 7.1 两类 Parquet 分别保存什么？

很多人在第一次运行后会打开 Nessie 查找 MCS、PRB 和 HARQ 记录。默认情况下，最先应该查看的是宿主机上的 `--output_dir`。AODT 服务端导出的传播结果与 asim-ran 的本地 RAN 结果属于两套输出。

| 相对输出目录的路径 | 内容与用途 |
| --- | --- |
| `logs/events.jsonl` | 开始、结束等会话事件，运行中追加 |
| `logs/dt_server.log` | 从服务端拉取的日志，用于定位场景加载、地图和求解器问题 |
| `inputs_snapshot/scenario.py` | 实际执行的场景脚本 |
| `inputs_snapshot/start.yaml` | 实际交给 AODT 服务端的 YAML，可以核对最终生成的参数 |
| `inputs_snapshot/config_ran.json` | 本次运行的控制器输入，核对 PF、RR、HARQ 等实验条件 |
| `ran_config.parquet` | 控制器导出的一行运行配置，包含 TDD 图案、CSI、HARQ、波束相关信息 |
| `telemetry.parquet` | 下行与上行传输记录，用于按 UE、小区和时隙分析 |
| `csi_report.parquet` | 产生报告行时才写入，可包含 CQI 和 RI |
| `provenance_manifest.json` | 运行标识、各表行数、输入文件 SHA-256 和写出时间 |

[TelemetrySink](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/telemetry.py) 先把数据行缓存在进程内。控制器会在每 20 个时隙或每批末尾把数据交给它，正常收尾时才把这些表写入磁盘。没有数据行的表会跳过写入。因此，运行过程中还看不到 Parquet 很正常，应先看日志。

也要反过来检查。应用在部分异常退出路径上仍会清理资源并写出已经收集的行。**目录里出现 manifest 不能单独证明整次仿真成功。** 请同时确认进程退出码、`run complete` 中的已完成时隙数和清单中的行数。重复使用同一目录，还可能把上一轮文件误当成本轮结果。

服务端的另一类结果由 `main.py` 在仿真成功后选择性导出。它检查场景是否同时配置了 `parquet_export` 与非空 `opt_in_tables`。如果只打开 Parquet 设置却未选任何表，服务端导出会被跳过，本地 RAN 结果仍可正常生成。

若要保存接收端频域网格，可设置 `"RX FT filename": "runs/rx_grid.h5"` 并事先创建目标目录。此字段由原生控制器解析，普通开发容器中的相对路径以进程工作目录为基准。它不会自动跟随每次调用传入的 `--output_dir`，多轮实验要避免重用同一文件名。

### 7.2 一条遥测记录能告诉我们什么？

依据 [trace_logging.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src_ran_ctrl/asim_lib/trace_logging.cpp) 与 [shared_types.hpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src_ran_ctrl/support/shared_headers/api/shared_types.hpp)，传输记录里最常用的字段如下。

| 字段 | 含义 | 分析时的注意事项 |
| --- | --- | --- |
| `batch_id`、`slot_id` | 批次与批内时隙编号 | 跨批次排序要同时使用两列 |
| `link` | `DL` 或 `UL` | 双向分开统计，避免上下行资源比例掩盖差异 |
| `cell_id`、`ue_id` | 场景映射后的小区与 UE 编号 | 同一个 UE 可在不同时刻由不同小区服务 |
| `startPrb`、`nPrb` | 起始 PRB、分配数量 | 多用户空间复用时，不同用户可能共享时频资源 |
| `mcs`、`layers` | MCS 索引、传输层数 | 结合资源分配和重传分析，不能只比较 MCS 均值 |
| `tb_size` | 传输块大小，单位为字节 | 换算 bit/s 要乘 8 |
| `rv` | 冗余版本 | 结合版本序列判断初传与重传，不能当成重传次数 |
| `outcome` | 1 表示传输成功，0 表示失败 | 该字段由 CRC 状态取反得到 |
| `preEqSinr`、`postEqSinr` | 均衡前后 SINR | 比较时保留原始值和所用实现的单位约定 |

**一个容易影响实验结论的字段。** 当前 [BECtrl::getRanConfigDb()](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src_ran_ctrl/be_ctrl/src/be_ctrl.cu) 给 `ran_config_db.scheduler_mode` 赋值时，使用了 `mcs_mode_to_string(be_config.MCS_MODE)`。所以看到这一列显示 OLLA 时，不要据此判定 PF 或 RR 有没有生效。应回到 `inputs_snapshot/config_ran.json` 中的 `Scheduler Mode`，并对照控制器启动日志。这里是当前版本的导出映射问题。

### 7.3 从传输记录算出可解释的速率

定义一个便于比较的指标，叫作“按完整仿真时间折算的成功传输块速率”。在同一个统计窗口内，把指定方向上通过 CRC 的传输块字节数求和，再除以完整模拟时长。

$$
R_{\mathrm{TB}}=\frac{8\sum_i B_i\,\mathbf{1}(o_i=1)}{T_{\mathrm{sim}}}
$$

其中，$B_i$ 是 `tb_size`，$o_i$ 是 `outcome`。假设某 UE 在 20 个时隙内成功收到的下行传输块共 250,000 字节，则折算速率为 $250000\times 8/0.01=200$ Mbit/s。这里分母包含上行、SRS 和未获调度的时隙，反映整段时间里该 UE 获得的服务。若改用实际占用的下行时隙时长，指标含义也会随之变化。

这个速率没有扣除上层协议开销，也没有经过 IP 层计数。不能把它直接当作 iperf 或应用层下载速率。若要精确计算最终丢块率，还需要能够可靠识别同一个 TB 的多次传输。这套表没有为每一行提供完整的 HARQ 进程标识和 NDI，不能在任意场景下仅凭 `rv` 把所有重传都无歧义地配回初传。

### 7.4 在已有镜像里运行分析代码

下面直接复用 `asim-ran-devel` 中的 PyArrow。示例针对第 6.6 节完整跑完的双 RU 场景，第二个参数 `20` 是已完成的总时隙数。若更改实验时长，请同步修改。脚本以只读方式挂载本轮输出目录，不需要 GPU。

```bash
docker run --rm -i --network none \
  -v "$PWD/$RUN_ROOT/multi:/results:ro" \
  --entrypoint python3 asim-ran-devel - /results 20 <<'PY'
import json
import sys
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq

root = Path(sys.argv[1])
slots = int(sys.argv[2])
if slots <= 0:
    raise SystemExit("请提供本轮实际完成的正整数时隙数")
duration_s = slots * 0.0005  # 当前版本固定 30 kHz SCS
manifest = json.loads((root / "provenance_manifest.json").read_text())
config = json.loads((root / "inputs_snapshot/config_ran.json").read_text())
print("run_id =", manifest["run_id"])
print("scheduler =", config["Scheduler Mode"], "MAC CSI =", config["MAC CSI"])
print("row_counts =", manifest["row_counts"])

expected = manifest["row_counts"]["telemetry"]
if not expected:
    raise SystemExit("本轮没有传输记录，请检查小区关联、调度和日志")
columns = ["link", "ue_id", "outcome", "tb_size", "rv", "nPrb", "mcs"]
table = pq.read_table(root / "telemetry.parquet", columns=columns)
if table.num_rows != expected:
    raise SystemExit("遥测行数与本轮清单不符，请检查结果目录")

def summarize(rows, seconds):
    stats = defaultdict(lambda: dict(n=0, fail=0, ok_bytes=0,
                                    retx=0, prbs=0, mcs_sum=0))
    for row in rows:
        key = (row["link"], row["ue_id"])
        x = stats[key]
        ok = row["outcome"] == 1
        x["n"] += 1
        x["fail"] += int(not ok)
        x["ok_bytes"] += row["tb_size"] if ok else 0
        x["retx"] += int(row["rv"] != 0)
        x["prbs"] += row["nPrb"]
        x["mcs_sum"] += row["mcs"]
    for (link, ue), x in sorted(stats.items()):
        n = x["n"]
        yield (link, ue, n, x["fail"]/n, x["retx"]/n, x["prbs"]/n,
               x["mcs_sum"]/n, x["ok_bytes"]*8/seconds/1e6)

print("link UE attempts fail_rate rv_nonzero mean_PRB mean_MCS TB_Mbps")
for link, ue, n, fail, retx, prb, mcs, rate in summarize(table.to_pylist(), duration_s):
    print(link, ue, n, f"{fail:.2%}", f"{retx:.2%}", f"{prb:.1f}",
          f"{mcs:.2f}", f"{rate:.3f}")
PY
```

输出中的 `fail_rate` 是所有发送尝试中的失败比例，`rv_nonzero` 为非零冗余版本比例。平均 PRB 和 MCS 都按传输记录等权计算。脚本只列出出现过记录的 UE。做公平性分析时，要从场景中的完整 UE 名单补回从未获调度的用户，并把他们的速率计为零。

## 8. 两个值得真正跑的对照实验

### 8.1 实验一：相同街区、相同用户，PF 与 RR 如何分配资源？

用 4T4R 的双 RU 示例作基础，保持天线、坐标、功率、TDD、HARQ 和 CSI 来源一致，只改变 `Scheduler Mode`。这样可以复用同一个场景脚本，并通过两份 JSON 明确记录唯一的实验变量。

下面在当前实验目录中生成两份配置，保留原始示例不变。

```bash
mkdir -p "$RUN_ROOT/configs"
python3 - "$RUN_ROOT/configs" <<'PY'
import json
import sys
from pathlib import Path

base = json.loads(Path("examples/basic_2ru_4ue/config_ran.json").read_text())
for mode in ("PF", "RR"):
    cfg = dict(base)
    cfg["Scheduler Mode"] = mode
    path = Path(sys.argv[1]) / f"{mode}.json"
    path.write_text(json.dumps(cfg, indent=2) + "\n")
PY

for MODE in PF RR; do
  GPU=0 scripts/run.sh \
    --scenario examples/basic_2ru_4ue/scenario.py \
    --config_ran "$RUN_ROOT/configs/$MODE.json" \
    --server_address localhost:50051 \
    --output_dir "$RUN_ROOT/$MODE" || break
done
```

先用原示例的 20 个时隙检查两个配置都能运行。再复制完整场景目录，统一延长每个批次的连续时隙数，更换两个输出目录，并把两组命令都指向同一份新场景。

**为什么不直接把批次数乘以 100？** 每个批次从 `slot=0` 开始，[batchBoundaryCleanup()](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src_ran_ctrl/be_ctrl/src/be_ctrl.cu) 会清理 HARQ 数据、重置小区关联、部分 SINR 状态和估计信道。100 个批次各跑 20 个时隙，与 1 个批次连续跑 2000 个时隙，虽然都对应 1 秒模拟时间，却有不同的初始化次数。研究重传和自适应收敛时，应优先保留连续历史。

建议每组同时报告小区总成功 TB 速率、每 UE 获调度的时隙比例、低速用户表现和 Jain 公平指数。假设同一方向各 UE 的成功 TB 速率为 $x_i$，用户数为 $K$，则

$$
J=\frac{(\sum_{i=1}^{K} x_i)^2}{K\sum_{i=1}^{K}x_i^2}
$$

所有人都获得相同的非零速率时，$J=1$。如果全员速率都是零，分母也为零，应报告为无有效样本。即使 $J$ 很高，也要同时查看绝对速率，因为所有用户都很慢时也可能非常公平。

### 8.2 实验二：信道信息的时效性有多重要？

想研究海量天线下的 CSI 误差，可以从 64T64R 示例出发，固定 PF 调度和同一条移动轨迹。该示例默认只有一个 UE 航点。若直接沿用静态位置，测得的差别不能充分反映移动引起的 CSI 老化。应先添加明确的第二个航点，并确认仿真时长覆盖了实际移动。

| 组别 | `MAC CSI` | `Beamformers CSI` | 重点观察 |
| --- | --- | --- | --- |
| A | CFR | CFR | 以当前信道信息为参考 |
| B | SRS | CFR | 相对 A，观察调度侧估计误差的影响 |
| C | CFR | SRS | 相对 A，观察预编码侧估计误差的影响 |
| D | SRS | SRS | 比较两个环节同时依赖估计信道时的表现 |

这是建议的实验设计。先分别短跑确认版本和场景能接受组合，再进行长时间统计。四组保持相同的 SRS 时隙位置、阵列、功率、用户轨迹和信道采样粒度。对时隙内变化敏感的研究，可在显存允许时统一使用 14 个采样。不要只把某一组从 1 调到 14，否则比较同时引入了信道时间分辨率的变化。

可按距离上一个 SRS 时隙的时间分组，查看 MCS、层数、均衡后 SINR、初传失败比例和成功 TB 速率。要精确知道某个 UE 的 CSI 年龄，还需记录该 UE 最近一次**有效信道估计**的时间。TDD 表上出现 S 只说明有探测资源，不能证明所有 UE 在这一时刻都成功刷新了估计。

如果 B 的资源分配明显变化，而 C 的同类资源下均衡后 SINR 下降，就可以分别沿调度和波束计算两个方向查找原因。这是诊断思路，真正结论仍取决于实验记录。

## 9. 常见问题怎样定位？

| 现象 | 优先检查 | 可能的原因与操作 |
| --- | --- | --- |
| 已有 AODT 镜像，运行仍提示找不到镜像 | `docker image ls`、`DEVEL_IMAGE` | `run.sh` 会检查默认镜像是否存在，先运行 `scripts/build_image.sh` |
| 构建提示缺少 `fmtlog.patch` | cuBB 子模块与构建入口 | 核对递归子模块是否取齐，使用官方构建脚本准备补丁 |
| 镜像构建成功，首次运行卡在 CMake | `build/logs/ran_build.log` | 区分外部依赖下载、CUDA 架构不匹配和本地编译时间 |
| 场景加载失败 | `logs/dt_server.log`、`inputs_snapshot/start.yaml` | 检查时隙时间轴、地图、资产和 S3 地址。若启动前已失败，快照可能尚未生成 |
| 能连接 50051，随后报告 REMOTE | 物理 GPU、主机 IP、容器命名空间 | 核对服务端与客户端是否同机同卡。默认脚本使用 `--ipc=host` 和 `--pid=host`，只改网络模式并不等价 |
| 64T64R 初始化时内存不足 | 求解器预算、UE 数、采样数 | 先复现原始单 UE、单采样方案，再逐项增加规模 |
| 多 RU 场景启动后在某个时隙报错 | 同时调度的小区数 | 当前 [PDSCH 上限](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src_ran_ctrl/asim_lib/asim_cuphy_pdsch.hpp)为 12，不能仅按初始配置是否通过来判断 |
| 进程已结束，但没有 `telemetry.parquet` | 退出状态与清单的 `row_counts` | 空表不写文件。核对有无已关联 UE、数据时隙和真实调度 |
| 第一次能跑，改了客户端源码后行为没有变化 | `BUILD_DIR`、`AODT_DIR` 与常驻容器挂载 | 已安装的客户端可能被复用。切换新构建目录，并核对开发容器实际挂载 |
| 想打开 ML 或 DRL，配置预检查直接拒绝 | [ctrl_config.py](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/config/ctrl_config.py) | 该版没有附带相应模型资产，需要另行实现并验证模型接入 |

## 10. 从哪一层开始做二次开发？

如果准备把这个示例改成科研平台，可以先按问题选择入口，再决定是否需要改 C++ 或 CUDA。

| 研究目标 | 优先阅读的源码 | 最小改动建议 |
| --- | --- | --- |
| 自定义小区布局、室内场地与移动轨迹 | [示例场景](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/examples/basic_2ru_4ue/scenario.py)、[配置构建说明](https://docs.nvidia.com/aerial/aodt/configuring-sim-yaml) | 复制完整场景目录，先改地图与节点坐标 |
| 自定义 DU 与 RU 归属、BLER 目标 | [scenario_yaml.py](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/config/scenario_yaml.py)、[ran_settings.py](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/config/ran_settings.py) | 修改参数映射，并检查下游控制器对拓扑的假设 |
| 使用外部信道模型或回放实测信道 | [channel_client.py](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/channel_client.py)、[ran_engine.py](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/ran_engine.py) | 实现 `ChannelProvider.fetch()`，保留 UE 顺序、张量形状、时延与 GPU 生命周期约束 |
| 研究调度、HARQ 与预编码 | [be_ctrl.cu](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src_ran_ctrl/be_ctrl/src/be_ctrl.cu)、[asim.hpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src_ran_ctrl/asim_lib/asim.hpp) | 先复现已有 PF、RR 和 CSI 选择，再增加一项可切换策略 |
| 增加 HARQ 进程号、NDI 或 CSI 时间戳 | [shared_types.hpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src_ran_ctrl/support/shared_headers/api/shared_types.hpp)、[trace_logging.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src_ran_ctrl/asim_lib/trace_logging.cpp)、[ran_bindings.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src_ran_ctrl/bindings/ran_bindings.cpp) | 先在原生记录中增加字段，再通过 pybind11 暴露给 Python |
| 批量运行和记录实验来源 | [orchestrator.py](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/orchestrator.py)、[telemetry.py](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/src/telemetry.py) | 为每次运行分配独立目录，保存版本、输入和结果校验信息 |

例如，将东京地图换成室内停车场后，可以先固定两台虚拟 RU 的位置，令一个 UE 从入口沿车道走向拐角。第一轮记录每个位置的传播路径和服务小区，第二轮检查同一位置的 PRB、MCS 与 CRC，第三轮再调整 RU 朝向或调度策略。

如果拐角后频域信道明显变弱，资源分配保持不变，CRC 失败却增加，下一步就应该先检查遮挡、天线方向与链路自适应。如果信道仍然稳定，成功 TB 速率下降主要出现在多用户接入后，则更值得检查调度公平性和资源竞争。**把传播仿真与 RAN 仿真结合起来，就能把吞吐变化定位到具体位置、具体时隙和具体决策。**

---

## 参考资料

1. [NVIDIA Aerial Sample Apps · asim-ran 项目与运行说明](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/README.md)
2. [asim-ran 1.0.0 发布记录和已知限制](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/CHANGELOG.md)
3. [AODT 1.6.0 发行说明](https://docs.nvidia.com/aerial/aodt/release-notes)
4. [AODT 服务部署、地图与对象存储](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/main/deploy/README.md)
5. [AODT 运行工作流](https://docs.nvidia.com/aerial/aodt/runtime-workflow)与[开发工作流](https://docs.nvidia.com/aerial/aodt/dev-workflow)
6. [AODT 场景配置构建器](https://docs.nvidia.com/aerial/aodt/configuring-sim-yaml)
7. [NVIDIA Aerial CUDA-Accelerated RAN](https://github.com/NVIDIA/aerial-cuda-accelerated-ran)
8. [asim-ran 容器运行脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/scripts/run.sh)、[镜像构建脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/scripts/build_image.sh)与[原生构建脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-ran/scripts/build.sh)
