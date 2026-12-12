# 从一条 SLOT.indication 看懂 NVIDIA OCUDU–Aerial 的 5G 基站架构

把 OCUDU、NVIDIA Aerial 和 Open5GS 三个容器都启动，gNB 报告小区启动完成，手机却一直搜不到网。此时最值得追问的一件事是，**让 gNB 完成启动的第一条时隙指示，究竟是谁发的？**

在 [NVIDIA 的 ocudu-aerial 示例](https://github.com/NVIDIA/aerial-sample-apps/tree/main/ocudu-aerial)里，这条消息有两种来源。正常情况下，Aerial L1 会连续向上层报告时隙。若插件发出 `START.request` 后等了 4 秒还没收到真实指示，它可以先送一条帧号和时隙号均为 0 的占位消息，让 DU-high 在 5 秒超时前完成启动过程。

这个细节恰好揭示了整个项目的设计。调度器、物理层和射频单元各自有状态，彼此通过消息和时钟配合。一行启动日志只能说明其中一个环节走到了某一步。要验证基站真正工作，需要追踪配置如何送到 PHY、每半毫秒的调度如何执行、前传 IQ 如何到达 O-RU，以及终端发出的第一个随机接入前导如何返回上层。

本文以 **n78、3.75 GHz、100 MHz、30 kHz、4T4R** 为主线，从源码读到部署，再用一次单小区接入和两组双小区配置说明怎样验证。文中同时给出 DGX Spark 和 GH200 的配置差异，方便在已有 Aerial 平台上迁移。

> **版本与验证范围**　本文依据 NVIDIA Aerial Sample Applications 的 [`0f3d1f31` 快照](https://github.com/NVIDIA/aerial-sample-apps/tree/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial)、OCUDU–Aerial 1.0.0 及其锁定的 Aerial 26.2.0。实际执行了 Shell 语法检查、配置渲染、启动参数和模拟切换命令测试。没有在目标主机上编译三套镜像、启动真实 PHY 或进行空口测试。文中的射频与吞吐测试步骤供实验室复现，表格中的默认参数来自对应版本的文件。

## 1. 这套软件到底提供了什么？

同一个 `aerial-sample-apps` 仓库里，`asim-mc` 可以为天线阵列计算互耦，`asim-ran` 可以结合 AODT 做无线网络仿真。`ocudu-aerial` 则把软件基站分成了可以独立构建和调试的两部分。OCUDU 提供包含上层协议栈和调度器的 gNB 程序，Aerial 承担物理层与前传处理。配上核心网、受支持的硬件和配置匹配的 O-RU，就有了开展真实 5G SA 接入实验的基础。

对熟悉 OAI + Aerial 的工程师来说，最重要的变化发生在 **MAC 调度器及其向 L1 提交任务的接口**。核心网可以使用示例自带的 Open5GS，也可以继续接已有的 OAI CN5G。选择 OAI 核心网后，运行调度器的仍是 OCUDU。

### 1.1 先沿着一条下行业务看组件分工

假设一台手机已经完成注册并建立 PDU 会话，应用服务器现在向手机发送一个数据包。

1. 核心网 UPF 将下行用户数据通过 N3 交给 gNB。AMF 负责接入与移动性等控制流程，不承载这一包业务数据。
2. OCUDU 的用户面协议栈处理数据，调度器根据队列、无线质量、HARQ 状态和可用时频资源决定给谁发送、占哪些 PRB、用什么 MCS。
3. 在 MAC 与 PHY 的交界处，插件把 OCUDU 的调度描述转换成 Aerial 能解析的 SCF FAPI 消息。调度信息与要发的传输块分开表达。
4. Aerial 处理物理信道任务，通过前传向 O-RU 交付对应的控制信息及频域 IQ。O-RU 完成其职责范围内的低层物理处理和射频收发。
5. UE 解码并反馈。上行接收结果通过 Aerial 的 PHY 指示返回 OCUDU，成为后续调度的依据。

```mermaid
flowchart TD
    AMF["5GC · AMF"] <-->|"N2 / NGAP"| C["OCUDU · 控制面"]
    UPF["5GC · UPF"] <-->|"N3 / GTP-U"| U["OCUDU · 用户面"]
    C <--> M["DU-high · MAC 与调度器"]
    U <--> M
    M <--> P["编译进 gNB 的 Aerial 插件"]
    P <-->|"SCF FAPI / nvIPC 共享内存"| L["Aerial · cuphycontroller_scf"]
    L <-->|"O-RAN 7.2x 前传"| R["O-RU"]
    R <-->|"NR 空口"| UE["5G UE"]
    T["PTP 时钟源"] --> S["具备授时能力的交换机"]
    S --> L
    S --> R
```

*图 1　按功能划分的连接关系。L1 与 O-RU 之间的线表示逻辑前传，实际布线可以经过同一台交换机。时间同步路径单独画出，时钟源只接交换机。*

### 1.2 Split-6 和 7.2x 为什么同时出现？

| 分界位置 | 本例采用的机制 | 主要内容 | 首先查看哪里 |
|---|---|---|---|
| 5GC 与 gNB | N2、N3 | NGAP、用户面隧道 | AMF 地址、gNB 绑定地址、网络与路由 |
| DU-high 与 PHY | Split-6、SCF FAPI | 小区配置、时隙调度、传输块、解码结果 | gNB 插件、FAPI 头文件、nvIPC |
| 高层 PHY 与 O-RU | O-RAN 7.2x | 前传 C-plane、U-plane 与同步 | Aerial 控制器 YAML、网卡、交换机、O-RU |
| O-RU 与 UE | NR Uu | 同步信号、广播、随机接入、上下行业务 | 频点、TDD、功率、终端测量 |

**Split-6 说明 MAC 与 PHY 在哪里分工。FAPI 定义两侧说什么。nvIPC 负责把这些消息送过去。** 在本例中，传送方式是同一主机上的共享内存。7.2x 则位于更靠近天线的一侧。把 gNB 的 Docker 网络调通，能解决它到核心网的可达性问题，无法代替前传 VLAN、eAxC 和同步配置。

这也解释了一个乍看矛盾的构建选项。`Dockerfile.split6` 明确关闭 OCUDU 的 UHD 和 DPDK，实际系统仍然可以使用高速前传。直接负责前传的进程位于 Aerial 容器。即使 Compose 为 gNB 挂载了 USB 和 UHD 目录，也不能据此推断这套镜像会直接驱动 USRP。

## 2. 固定版本，找对真正执行的源码

### 2.1 从三个版本号读出依赖关系

[组件发布记录](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/CHANGELOG.md)将 2026 年 11 月的首次发布标为 1.0.0。该版本给出的验证组合是 OCUDU 26.04.0 与 Aerial CUDA-Accelerated RAN 26-2。父仓库通过 Git 子模块把依赖固定到具体提交。

| 层次 | 版本或提交 | 在工程中的作用 |
|---|---|---|
| [Aerial Sample Applications](https://github.com/NVIDIA/aerial-sample-apps/tree/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial) | `0f3d1f3144de` | 打包配置、脚本与依赖引用 |
| [OCUDU](https://gitlab.com/ocudu/ocudu/-/tree/e99b0d35f4ce037db4dce5fe0100fe12f71f88db) | `e99b0d35f4ce`，分支 `feat/aerial-plugin-rel-26-2` | 提供 `gnb_split_6` 和插件接入点 |
| [OCUDU Aerial L1 插件](https://gitlab.com/ocudu/work_groups/wg1_hw_accel/aerial_l1_ocudu_plugin) | 由上一级 OCUDU 子模块固定 | 位于 `ocudu/plugins/aerial`，完成适配 |
| [Aerial CUDA-Accelerated RAN](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/26.2.0) | 标签 `26.2.0`，提交 `4f65f97c1d5f` | 提供 PHY、SCF FAPI 定义、nvIPC 和硬件配置 |

目录里的 [PHY 能力说明](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/phy_capabilities.md)还保留了 OCUDU 25.10.0 的文档示例。做版本判断时，优先核对发布记录、实际检出的提交和二进制版本。类似地，仓库里 `asim-ran` 也有一份同名 Aerial 子模块。在本快照里它指向 `29f5870f`，与这里的 `4f65f97c` 不同。手工拷贝同名头文件时很容易选错来源。

### 2.2 一次只拉取本项目需要的依赖

新建用于复现的工作目录时，可以从父仓库拉取固定快照，再限定子模块路径。这样可以省掉独立仿真项目的依赖。

```bash
git clone https://github.com/NVIDIA/aerial-sample-apps.git
cd aerial-sample-apps
git checkout --detach 0f3d1f3144de53cc039e7bed20d54202592ec096
git submodule update --init --recursive -- \
  ocudu-aerial/ocudu \
  ocudu-aerial/aerial-cuda-accelerated-ran
cd ocudu-aerial
```

如果已经有递归下载好的仓库，直接进入 `ocudu-aerial/` 做下面的只读检查即可。本文后续宿主机命令均从这个目录执行。

```bash
git rev-parse HEAD
git submodule status --recursive -- ocudu aerial-cuda-accelerated-ran
git -C ocudu rev-parse HEAD
git -C ocudu/plugins/aerial rev-parse HEAD
git -C aerial-cuda-accelerated-ran rev-parse HEAD

for p in \
  ocudu/plugins/aerial/CMakeLists.txt \
  ocudu/docker/open5gs/Dockerfile \
  aerial-cuda-accelerated-ran/run_l1.sh \
  aerial-cuda-accelerated-ran/cuPHY-CP/scfl2adapter/lib/scf_5g_fapi/scf_5g_fapi.h
do
  test -s "$p" || printf '缺少文件 %s\n' "$p"
done
```

`git submodule status` 行首的减号通常说明未初始化，加号表示当前提交偏离父仓库记录。先确认是否存在自己的开发改动。复现发布组合时应使用父仓库固定的提交，直接追踪远端最新分支会让结果发生变化。

### 2.3 插件在编译时接入，nvIPC 在运行时加载

[构建设计](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/README.md)里有两种不同的加载机制，排障时需要分开处理。

| 组件 | 何时确定 | 关键证据 |
|---|---|---|
| Aerial Split-6 插件 | 构建 `gnb_split_6` 时 | `ENABLE_PLUGINS=ON`、`ENABLE_AERIAL_PLUGIN=ON`，嵌套插件源码齐全 |
| `libnvipc.so` | gNB 运行时 | `NVIPC_LIB_PATH`、`LD_LIBRARY_PATH`，库及其依赖能加载 |
| SCF FAPI 数据结构 | 编译时 | 头文件来自同一版本 Aerial，收发双方采用匹配的消息布局 |
| 小区与前传参数 | 启动时 | 基础 YAML、覆盖文件及 Aerial 实际加载的两份 YAML |

插件通过 OBJECT 文件参与 `ocudu_split6_plugin` 的构建，并提供 `ocudu::create_split6_plugin()`。关闭插件后，OCUDU 可以落到内置的 dummy 实现。此时即便 gNB 能启动，也不能靠在 YAML 增加一个传输字段，把这个二进制切换成 Aerial 版本。

相反，Aerial 插件已经编入程序，仍可能在运行时找不到 `libnvipc.so`。因为库通过 `dlopen` 打开，只看 `ldd gnb_split_6` 的直接依赖并不充分。一个更可靠的组合是检查构建选项、库文件及依赖，再查看运行中 gNB 的进程映射和实际 FAPI 交互。

## 3. 每 0.5 ms，MAC 与 GPU 之间交换什么？

### 3.1 P5 管小区状态，P7 管时隙业务

在 30 kHz 子载波间隔、普通循环前缀条件下，一个 10 ms 无线帧有 20 个时隙，每个时隙 0.5 ms。空口在一秒钟内推进 2,000 个时隙。即使业务量很小，调度器也必须跟上这条时间轴。

先看小区启动。下图概括正常控制流程和等待超时后的占位路径，省略实现内部回调与并发处理。

```mermaid
sequenceDiagram
    participant H as OCUDU DU-high
    participant P as Aerial 插件
    participant L as Aerial L1
    H->>P: 提交小区配置
    P->>L: CONFIG.request
    L-->>P: CONFIG.response
    P-->>H: 返回配置结果
    H->>P: 启动小区
    P->>L: START.request
    alt 及时收到真实时隙
        L-->>P: SLOT.indication
        P-->>H: 递交真实时隙
    else 约 4 秒仍未收到
        P-->>H: 占位 SLOT.indication 0.0
    end
    Note over H,L: 继续验证来自 L1 的连续时隙和调度
```

*图 2　DU-high 的 5 秒启动定时器与插件的 4 秒等待机制。时隙 0.0 在正常无线帧回绕时同样可能出现，判断占位消息要看日志上下文和来源。*

还有一个值得直接读代码的细节。README 用 PARAM、CONFIG、START 描述上层的 P5 过程，Aerial 的 [FAPI 消息支持表](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/cubb/cubb_integration_guide/scf_fapi/standard_support.html)却把 PARAM 请求和响应列为不支持。在这个版本的 [`phy::on_param_request()`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/scfl2adapter/lib/scf_5g_fapi/scf_5g_fapi_phy.cpp#L1125-L1128) 中，函数只输出告警。**不要把抓到完整的 PARAM 请求和响应对，设成这套示例启动成功的前提。** 更有用的证据是 CONFIG 的返回结果、START 后来自 L1 的真实时隙，以及随后的双向业务消息。

### 3.2 对着消息编号读日志和抓包

下表按功能重新整理 [Aerial 26.2.0 的 SCF FAPI 头文件](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/scfl2adapter/lib/scf_5g_fapi/scf_5g_fapi.h#L89-L110)。方向以 gNB 上层为 L2、Aerial 为 L1。不同配置和时隙中的消息组合会变化。

| ID | 消息 | 方向 | 现场要回答的问题 |
|---|---|---|---|
| `0x02 / 0x03` | `CONFIG.request / response` | L2 ↔ L1 | 哪个小区接受了哪些配置，返回码是什么？ |
| `0x04` | `START.request` | L2 → L1 | 哪个 PHY 实例被要求启动？ |
| `0x05 / 0x06` | `STOP.request / indication` | L2 ↔ L1 | 停止过程是否结束？ |
| `0x07` | `ERROR.indication` | L1 → L2 | 出错的是哪类消息、哪个时隙、哪个实例？ |
| `0x80` | `DL_TTI.request` | L2 → L1 | 此时隙是否安排了 PDCCH、PDSCH、SSB 或 CSI-RS？ |
| `0x81` | `UL_TTI.request` | L2 → L1 | PHY 需要在哪些资源接收 PRACH、PUSCH、PUCCH 或 SRS？ |
| `0x82` | `SLOT.indication` | L1 → L2 | 帧号和时隙号是否连续推进？ |
| `0x83` | `UL_DCI.request` | L2 → L1 | 如何经由下行 PDCCH 向 UE 发送上行授权？ |
| `0x84` | `TX_DATA.request` | L2 → L1 | PDSCH 需要发送的传输块在哪里？ |
| `0x85 / 0x86` | `RX_DATA.indication / CRC.indication` | L1 → L2 | 收到哪些上行数据，解码校验是否通过？ |
| `0x87` | `UCI.indication` | L1 → L2 | HARQ-ACK、SR、CSI 等控制信息是否返回？ |
| `0x88 / 0x89` | `SRS.indication / RACH.indication` | L1 → L2 | 有没有探测参考信号结果或随机接入前导？ |

例如，调度器给某个 UE 安排了一个下行传输块。`DL_TTI.request` 描述“用哪些资源发送”，`TX_DATA.request` 提供“发送哪些数据”。遇到下行调度正常但数据异常时，应把两条消息按小区、SFN、slot 和 PDU 关联信息对上。只确认某个时隙存在 PDSCH，无法证明负载也已正确交付。

上行同理。`UL_DCI.request` 名称里有 UL，但承载授权的 PDCCH 由基站向 UE 发送。此后 UE 才会在获准的上行资源发送 PUSCH。调试时要沿着授权指向的目标时隙找 `UL_TTI.request` 及 CRC、接收数据结果，不能要求它们全部出现在同一个 slot。

### 3.3 共享内存怎样影响实时性？

[DGX 的 L2 适配器配置](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/cuphycontroller/config/l2_adapter_config_P5G_DGX.yaml)和 [GH 的 L2 适配器配置](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/cuphycontroller/config/l2_adapter_config_P5G_GH.yaml)都采用 `transport.type: shm`，共享内存前缀为 `nvipc`。Compose 为 gNB 与 Aerial 设置 `ipc: host`，并让二者使用同一套 UID/GID 变量。这样，两边能访问宿主机上的同一组共享内存对象。

DGX 示例里的几个参数非常直观。

| 参数 | 文件值 | 读法 |
|---|---:|---|
| `mu_highest` | 1 | 最高 numerology 对应 30 kHz |
| `slot_advance` | 3 | 以 0.5 ms 换算，3 个时隙的时间跨度为 1.5 ms |
| `allowed_fapi_latency` | 0 | 配置没有给额外迟到时隙留余量 |
| `allowed_tick_error` | 10 | 文件注释给出的 tick 间隔误差单位是微秒 |
| `cpu_msg` | 15,000 × 200 | 消息缓冲区的单块字节数与块数 |
| `cpu_data` | 576,000 × 50 | CPU 数据缓冲池 |
| `cpu_large` | 4,096,000 × 16 | 大块 CPU 数据缓冲池 |
| `cuda_data / gpu_data` | 两者 `pool_len` 均为 0 | 此配置没有启用这两类数据池，PHY 计算仍可使用 GPU |

三个 CPU 池按配置相乘求和，原始容量约为 97.34 MB，另外还有管理结构、队列和抓包缓存。配置里的异步抓包缓存指数为 29，即 512 MiB。Compose 中同时出现 `shm_size: 4096m` 和主机 IPC 模式，现场判断可用容量应直接看主机 `df -h /dev/shm` 及实际占用。

3 个时隙的跨度也不等于每条消息有 1.5 ms 的自由处理时间。一次下行还要经历调度、消息组装、PHY 排队、GPU 执行与前传发送。哪怕平均计算时间足够短，只要其中一段偶尔超过截止时间，UE 也能观察到重传或吞吐抖动。

## 4. 读懂默认的 n78 小区

打开 [`configs/gnb_split6.yml`](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/configs/gnb_split6.yml)，先把频率、资源栅格、上下行时序和标识四组参数分开看。它们分别决定 UE 在哪里搜索、能用多少资源、什么时候收发，以及接入哪个网络。

### 4.1 从 ARFCN 算到实际带宽

| 字段 | 默认值 | 含义 |
|---|---:|---|
| `band` | 78 | NR n78 |
| `dl_arfcn` | 650000 | 下行载波参考频率对应 3,750 MHz |
| `channel_bandwidth_MHz` | 100 | 标称信道带宽 |
| `common_scs` | 30 | 公共子载波间隔，单位 kHz |
| `nof_antennas_dl / ul` | 4 / 4 | 下行、上行配置的天线数 |
| `pci` | 1 | 物理小区标识 |
| `plmn` | `"00101"` | 测试网络标识，前导零必须保留 |
| `tac` | 7 | 默认 Open5GS 示例的跟踪区码 |
| `ssb_block_power_dbm` | −12 | SSB 功率配置值，需要与实际发射链校准对应 |

对本例使用的 NR-ARFCN 范围，全球频率栅格换算为

$$
F_{\mathrm{REF}}[\mathrm{MHz}]=3000+0.015(N_{\mathrm{REF}}-600000).
$$

代入 650000，得到 3,750 MHz。后面的双频段示例使用 643276，同样代入得 3,649.14 MHz。这个公式适用于这里所处的频率区间，不能直接拿去换算所有 FR1 和 FR2 频点。

100 MHz、30 kHz 配置使用 273 个 PRB，每个 PRB 有 12 个子载波，因此资源栅格占宽为

$$
273\times12\times30\,000=98\,280\,000\ \mathrm{Hz}.
$$

标称信道带宽与资源栅格宽度相差 1.72 MHz。这个数字只描述频域宽度。时隙中的参考信号、控制信道、编码率和重传还会继续影响有效数据量。

从 OAI 配置迁移时尤其要留意 `dl_arfcn`、`absoluteFrequencySSB` 与 `absoluteFrequencyPointA`。三者描述的频率参考位置不同。举例来说，649920 对应 3,748.8 MHz，646724 对应 3,700.86 MHz。它们可以和 3,750 MHz 载波配置同时出现。真正要核对的是各自的物理含义、SSB 栅格和终端解出的广播信息，不能简单把三个字段填成相同数字。

### 4.2 把两段 TDD 配置还原成 10 个时隙

基础配置里，`dl_ul_tx_period` 采用时隙数。第一段有 4 个时隙，第二段有 6 个时隙。把两段依次展开，得到 **DDDDDDDSUU**，合计 5 ms。这里的 S 只是为了便于阅读而使用的特殊时隙记号。

| 相对时隙 | 起始时间 | 来自哪一段 | 固定下行符号 | 其余灵活符号 | 固定上行符号 |
|---|---:|---|---:|---:|---:|
| 0～3 | 0～1.5 ms | 第一段 | 每时隙 14 | 0 | 0 |
| 4～6 | 2～3 ms | 第二段前 3 个 | 每时隙 14 | 0 | 0 |
| 7 | 3.5 ms | 第二段特殊时隙 | 0 | 10 | 4 |
| 8～9 | 4～4.5 ms | 第二段最后 2 个 | 0 | 0 | 每时隙 14 |

一个组合周期有 140 个符号位置，其中固定下行 98 个、固定上行 32 个、灵活 10 个。固定下行、固定上行各占 70% 和约 22.86%。剩余 7.14% 的灵活符号要结合具体使用与收发转换要求解释。以每个时隙的 0～13 为符号编号，特殊时隙最后 4 个固定上行符号落在 **10～13**。

常见的工程误会是看到两个基站都写着“7D1S2U”，就认定时序完全一致。一个特殊时隙可以分配不同的下行、灵活和上行符号。即使完整上下行时隙数量相同，特殊时隙上的 PUCCH、SRS 和前传接收窗口也可能不同。

### 4.3 这张表为什么与 WNC 前传有关？

[版本记录中的第一条已知限制](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/CHANGELOG.md)正好落在这个特殊时隙上。该版本插件没有把 OCUDU 的 TDD 模式翻译为 `CONFIG.request` 中的 `TDD_PERIOD` 与 `SLOT_CONFIG` 两项 TLV。Aerial 有处理这两项的代码，但接收端无法从缺失的字段恢复完整配置。

| 要检查的内容 | Aerial 里的位置 | 用途 |
|---|---|---|
| `TDD_PERIOD`，`0x1026` | [PHY 配置处理](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/scfl2adapter/lib/scf_5g_fapi/scf_5g_fapi_phy.cpp#L2779-L2782) | 读取周期枚举 |
| `SLOT_CONFIG`，`0x1027` | [符号表解析器](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/scfl2adapter/lib/scf_5g_fapi/scf_5g_fapi_slot_config_tlv_parser.cpp) | 根据 numerology 和周期计算条目数，统计每个时隙的 DL、UL 起点和长度 |
| `ru_type` | [WNC DGX 模板](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/cuphycontroller/config/cuphycontroller_P5G_WNC_DGX.yaml) | 影响前传 section 使用何种符号范围 |

若把本文完整的 5 ms 模式作为一个周期描述，30 kHz 对应 10 个时隙，按解析器每时隙 14 个符号值计算，符号表主体需要 140 个字节。这个推算用于理解解析器的数据量，不能当作该版本插件实际发出了 140 个字节的证据。

在 `ru_type: 1` 的单 section 模式下，缺失上述 TLV 时，前传控制面可能按起始符号 0、长度 14 处理。这个范围恰好适用于完整时隙，却可能超出特殊时隙允许的范围。两份 WNC 示例的首个小区都使用 `ru_type: 1`，因此如果故障严格按每 5 ms 重复，要优先对照相对时隙 7 的前传 C-plane 和上行 IQ。

发布记录指出，`ru_type: 2` 和 `3` 使用 FAPI PDU 给出的符号范围，不受这一特定缺陷影响。切换前必须确认 O-RU 对 section 模式、压缩与调度方式的支持。直接把 1 改成 2 可能引入另一类互通问题。

### 4.4 随机接入和链路自适应看哪些字段？

| 配置区域 | 文件中的取值 | 现场解释 |
|---|---|---|
| PRACH | 索引 159，根序列 1，零相关区 14 | 联合核对 PRACH occasion、根序列和 O-RU 的 PRACH 流 |
| 前导功率 | `preamble_rx_target_pw: -126` | 接入功率控制参数，不能当作现场实测接收功率 |
| PDCCH | `coreset1_l_crb: 96` | 专用 CORESET 频域配置，影响控制资源 |
| PDSCH | 最大 273 RB，`max_rank: 4` | 调度范围与下行层数上限 |
| CSI-RS | 周期参数 20，关闭 CSI-RS 与 PDSCH 复用 | 读吞吐结果时计入参考信号及资源限制 |
| PUSCH | `p0_nominal_with_grant: -100`，`target_sinr: 25.0` | 启用闭环功控与基于 PHR 的带宽调整，目标 SINR 与实测值要分开记录 |
| PUCCH / PUSCH | `min_k1: 2`、`min_k2: 2` | 反馈与上行调度的最小间隔配置，具体时序仍受 TDD 可用资源限制 |
| 上下行 OLLA | `olla_target_bler: 0.1` | 外环链路调整目标，不能解释为应用层允许丢失 10% 的数据包 |

对上行速率不稳定的场景，建议把 UE 的 PHR、上行 PRB、MCS、CRC 结果和重传放到同一张表。终端接近功率上限时，分配更多 PRB 可能摊薄单位资源上的功率。若观察到 PHR 降低、带宽分配收缩、MCS 变化，先分析功控和调度器行为，再判断是否出现计算瓶颈。

## 5. Aerial L1 配置怎样落到 DGX Spark 和 GH200？

### 5.1 同一套系统有三处配置入口

| 配置入口 | 主要职责 | 更改后检查什么 |
|---|---|---|
| `docker/split6*.env` 与 Compose | 启动哪个服务、挂载哪些文件、传哪些环境变量 | `docker compose config` 展开的最终模型 |
| `configs/gnb_split6*.yml` 或 `.yaml` | 核心网、小区、调度、日志、CPU 主线程池 | 容器里渲染后的 YAML 与进程的 `-c` 参数 |
| Aerial 的 `cuphycontroller_*.yaml` 和 `l2_adapter_config_*.yaml` | 网卡、GPU、O-RU、前传、线程与 nvIPC | `run_l1.sh` 最终选定的文件、`l2adapter_filename` 及 L1 启动日志 |

选择 `docker/split6_dgx.env` 会改变 gNB 主线程池掩码。它没有直接把 L1 强制切换到 DGX 配置。Aerial 的 [`run_l1.sh`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/run_l1.sh) 还会读取平台 DMI 信息并处理首个位置参数。

| 脚本识别到的平台 | 未指定参数时的选择 |
|---|---|
| `NVIDIA-P4242-A04` | `P5G_WNC_DGX`，并设置 `UCX_REG_MT_THRESH=inf` |
| `Supermicro-G1SMH-G-1.02` | `P5G_WNC_GH` |
| 匹配 `QuantaEdge EGN77C-2U-` 前缀 | `P5G_WNC_GH` |
| DMI 可读但未命中已知平台 | 打印未知平台提示，默认使用 `P5G_WNC_GH` |
| 无法取得有效平台名 | 脚本提前退出，需要先查容器对 DMI 的访问 |

显式传入 `AERIAL_RUN_L1_ARGS=P5G_WNC_DGX` 可以消除默认文件选择的歧义。脚本仍会执行平台识别，因此 DMI 读取失败时，单独加参数不一定有效。

两个环境文件注释里都出现了 `P5G_WNC_FXN_GH`。在这里锁定的 [Aerial 配置目录](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/cuphycontroller/config)里，有 `P5G_WNC_GH` 和 `P5G_FXN_GH` 各自的文件，**没有同名的 `cuphycontroller_P5G_WNC_FXN_GH.yaml`**。如果要用 WNC 和 FXN 混合部署，需要先准备与两台设备对应的 L1 配置。仅取消注释会触发脚本的文件存在性检查。

### 5.2 DGX Spark 的 20 个 CPU 怎样分？

下表把 [通用环境文件](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/docker/split6.env)、[DGX 环境文件](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/docker/split6_dgx.env)、两个平台的控制器和 L2 适配器 YAML 放在一起读。数字均为文件里的逻辑 CPU 编号，现场自动配置或手工调优可能改变它们。

| 功能 | DGX Spark 示例 | Grace / GH 示例 |
|---|---|---|
| OCUDU 主线程池掩码 | `11-14,17-19` | `12-18` |
| 主线程池请求线程数 | 4 | 4 |
| L1 上行 worker | 5、6 | 4、5 |
| L1 下行 worker | 7、8、9 | 6、7、8 |
| 低优先级核 | 10 | 10 |
| H2D 复制线程 | 关闭，预留参数写 11 | 启用，绑定 11 |
| L2 适配器定时线程 | 15，优先级 99 | 9 |
| L2 适配器消息线程 | 16，优先级 95 | 9 |
| 非时隙低优先级任务 | 4 | 4 |

现在就能解释为什么 Spark 的 CPU 掩码中间跳过了 15、16。它们已经分给定时与消息处理。若把 `11-14,17-19` 顺手改成连续的 `11-19`，主线程池就有机会与这两条关键路径竞争。反过来，若打开 H2D 复制线程并沿用 CPU 11，也要同步复查 gNB 的掩码。

根据环境文件注释，主线程池按掩码核数预留 3 个核，请求线程数受到 `min(请求值, 掩码核数 − 3)` 约束。两套掩码都包含 7 个核，因而写 4 个 worker 正好与注释给出的上限一致。这个规则描述的是该线程池，不能用它计算整个 gNB 的线程总数。

### 5.3 环境文件里写了 P7 绑核，它真的生效了吗？

`split6_dgx.env` 中列出了接收线程名 `gnb_p7_rx`、CPU 4 和优先级 95。追踪当前版本，实际情况可以分三层验证。

1. **Compose 插值。** `--env-file` 提供插值来源。`gnb` 的 `environment` 显式传递 `GNB_MAIN_POOL_*`，却没有逐项转发 `OCUDU_AERIAL_P7_*`。文件中的任意键不会自动出现在容器里。
2. **启动脚本。** [`run_gnb_split6.sh`](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/scripts/run_gnb_split6.sh) 确实导出了 RX 和 TX 的线程名、优先级，默认名称分别为 `gnb_split6_p7_rx`、`gnb_split6_p7_tx`。这一点与环境文件里较早的注释有出入。脚本没有同样补出 RX CPU 4 的亲和性设置。
3. **实际线程。** 即使变量进入进程，也还要看所链接的代码是否使用它、线程是否独立创建、调度策略和允许核集合是什么。

在默认容器名下，可以从宿主机只读查看。

```bash
docker top ocudu_gnb -eo pid,ppid,comm,args
pid=$(docker inspect --format '{{.State.Pid}}' ocudu_gnb)
if [ "$pid" -gt 0 ]; then
  ps -L -p "$pid" -o pid,tid,psr,cls,rtprio,comm
  sudo grep -H '^Cpus_allowed_list:' /proc/"$pid"/task/*/status
  sudo grep 'libnvipc.so' /proc/"$pid"/maps
fi
```

先确认 PID 1 对应的是 gNB。若有调试器或自定义入口包在外层，应选 `docker top` 里真正的 gNB 宿主机 PID。`PSR` 只说明最近一次运行在哪个 CPU，`Cpus_allowed_list` 才是允许范围。还要注意 Linux 短线程名可能被截断。

### 5.4 用 WNC 的第一条前传配置做一次核对

在 [DGX WNC 配置](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/cuphycontroller/config/cuphycontroller_P5G_WNC_DGX.yaml)与 [GH WNC 配置](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/cuphycontroller/config/cuphycontroller_P5G_WNC_GH.yaml)中，首个 RU 的关键字段如下。这里列的是样例值，真实系统应以当前网卡、交换机和 O-RU 为准。

| 项目 | 示例值 | 需要对照的现场参数 |
|---|---|---|
| 网卡 PCI 地址 | `0000:01:00.0` | 目标前传口的真实 BDF，核对 `nics` 和 `cells` 两处 |
| NIC MTU | 8192 | 发包侧参数、交换机端口与 RU 支持的帧长 |
| 第一条小区 | `cell_id: 1`、`ru_type: 1` | 小区实例映射、目标 RU 和 section 模式 |
| VLAN / PCP | 564 / 7 | 前传业务 VLAN 及优先级 |
| 上下行 IQ | `comp_meth: 1`、`bit_width: 9` | 双端的 BFP 压缩方式与位宽 |
| SSB、PDCCH、PDSCH、CSI-RS | eAxC 0～3 | 4 路下行流 |
| PUSCH、PUCCH | eAxC 0～3 | 4 路常规上行流 |
| PRACH | eAxC 4～7 | 独立随机接入流 |
| SRS | eAxC 8～11 | 独立探测参考信号流 |
| numerology / PUSCH PRB stride | 1 / 273 | 对应 30 kHz 与本例资源栅格 |

以常见的实验网为例，设前传 C/U 使用带标签的 VLAN 2、PCP 7，管理面走 VLAN 100，PTP 从交换机分发。**保留模板第一条的 VLAN 564，会让真实 RU 等待的业务帧和主机发送的帧落在不同 VLAN。** 修改时应确认实际激活的 cell 项。下面其他条目里即便已经出现 VLAN 2，也不能证明第一条配置正确。管理 VLAN 和 PTP domain 又各有用途，不应填进这个前传字段。

前传帧长也容易被混用。交换机允许 9600 字节、Aerial 配置 8192，单凭两个数字不同还不能判定丢包。要确认实际最大帧长，按各设备对二层头部和 VLAN 标签的计数口径检查全路径能否承载，再查看巨帧、丢弃和错误计数器。

```bash
lspci -D | grep -Ei 'Ethernet|Mellanox|NVIDIA'
ip -br link
for dev in /sys/class/net/*; do
  if [ -e "$dev/device" ]; then
    printf '%s  %s\n' "$(basename "$dev")" "$(readlink -f "$dev/device")"
  fi
done

cfg=aerial-cuda-accelerated-ran/cuPHY-CP/cuphycontroller/config
ls "$cfg"/cuphycontroller_P5G*.yaml
grep -nE 'l2adapter_filename|nic:|mtu:|cell_id:|dst_mac_addr:|vlan:|pcp:|ru_type:' \
  "$cfg/cuphycontroller_P5G_WNC_DGX.yaml"
```

还有一处值得提前处理。`run_l1.sh` 支持读取 `RU_MAC`，并用 `sed -i` 修改第一个 `dst_mac_addr`。然而当前生产 Compose 没把这个变量转发给 `aerial`，并且把控制器配置目录**只读挂载**进容器。更稳妥的方式是在宿主机准备好专用 YAML，核对各 cell 的目标 MAC，再用文件名后缀选中它。手工增加 `RU_MAC` 环境变量仍会遇到只读挂载问题。

### 5.5 时间窗口怎么读？

WNC 首小区给出 `T1a_max_cp_dl_ns=464000`、`Tcp_adv_dl_ns=125000`、`T1a_max_up_ns=339000`。统一换成微秒，可以直接核验文件注释里的关系。

$$
464\ \mu s-125\ \mu s=339\ \mu s.
$$

同一模板里，UL C-plane 对应的 T1a 最小与最大值为 36 和 392 μs，Ta4 接收窗口为 84～280 μs。这里的 `up` 表示 U-plane，`ul` 才表示 uplink。若将 `T1a_max_up_ns` 直接解读成“上行最大时延”，排查方向就会偏离。

同步测试至少记录三份证据。第一份是 GM 与交换机端口的授时状态，第二份是计算节点 PHC 及系统时间相对参考时钟的偏差，第三份是 RU 锁定状态及前传早到、准时、晚到计数。模板中 `enable_ptp_svc_monitoring: 0`，不能因为 Aerial 日志没有时钟报警，就判定时钟链路正常。

## 6. 从源码构建三个容器

### 6.1 三个服务分别编译什么？

在 [`docker-compose.yml`](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/docker/docker-compose.yml) 中，默认启动的服务为 `5gc`、`gnb` 和 `aerial`。三者都定义了本地构建，不能只拉一个 Aerial 开发镜像就期待整套基站出现。

| 服务 | 默认容器名 | 本地镜像名 | 构建来源 |
|---|---|---|---|
| `5gc` | `open5gs_5gc` | `ocudu/open5gs-5gc` | `ocudu/docker/open5gs`，Ubuntu 22.04 构建参数 |
| `gnb` | `ocudu_gnb` | `ocudu/gnb` | [Dockerfile.split6](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/docker/Dockerfile.split6)，Ubuntu 24.04 |
| `aerial` | `ocudu_aerial` | `aerial-cuda-accelerated-ran:26-2_10.04` | [Dockerfile.aerial](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/docker/Dockerfile.aerial)，基于 NGC `26-2-cubb` 开发镜像 |

gNB 的多阶段构建先准备 OCUDU 和 ROHC 依赖，再从 Aerial 源码里打包 nvIPC，以 `NVIPC_CUDA_ENABLE=OFF` 编译 gNB 侧需要的库。接着把 Aerial 的 `scf_5g_fapi.h` 安装到 OCUDU 的 FAPI 适配器源码目录，编译带插件的 `gnb_split_6`，最后将程序和库复制到运行镜像的 `/usr/local`。

Aerial 的构建选择 [`build_aerial_sdk.sh`](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/testBenches/phase4_test_scripts/build_aerial_sdk.sh) 的 `10_04` 预设，目标为 `cuphycontroller_scf`。它关闭 PDSCH/PDCCH 一致性测试模式、cppcheck、pyAerial 与相应的 Python 信道绑定，减少这个目标不需要的依赖。构建阶段使用 CUDA stub 或兼容库解决链接问题，运行阶段仍需要真实的主机驱动和 GPU。

Dockerfile 为 Aerial 的 ccache 默认设置了 40G 上限。这个值描述编译缓存容量，不能拿来估算最终镜像大小或最低磁盘需求。首次编译前要给源码、镜像层、构建目录和缓存分别留出空间。

### 6.2 部署前先看宿主机

本例默认 Aerial 容器平台为 `linux/arm64`。先按 [Aerial 软件与硬件清单](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/install_guide/software_manifest.html) 对照目标版本的主机、GPU、网卡驱动和运行环境。已经能运行 CUDA 示例，也仍需核查前传与实时处理所需的设备和服务。

```bash
uname -m
lscpu
nvidia-smi
docker version
docker compose version
docker info --format '{{json .Runtimes}}'
ls -l /dev/gdrdrv
grep -E 'HugePages|Hugepagesize' /proc/meminfo
findmnt /dev/hugepages
df -h /dev/shm /var/lib/docker
ip route
```

`docker info` 与 `nvidia-smi` 只是主机检查的一部分。还要确认容器实际能访问 GPU、`gdrdrv`、hugepages 与目标前传 NIC。若 Docker 数据目录经过迁移，用 `docker info --format '{{.DockerRootDir}}'` 获取实际磁盘位置。

默认 Compose 使用特权容器、主机 IPC 和多个宿主机挂载，Aerial 还使用主机网络。建议在已规划好的专用实验机上运行。若机器已经跑着另一套 OAI + Aerial，切换前先记录原系统配置和运行状态，检查同名共享内存、前传网口、DPDK 前缀和 GPU 资源的占用。

还有一项容易在共享服务器上忽视的行为。`run_l1.sh` 会按 `use_green_contexts` 选择停止或重启它所连接的 CUDA MPS 服务。本文两份 WNC 模板均为 0，因而走重启 MPS 的分支。不要在有其他实验依赖同一 MPS 实例时直接启动第二套栈。

### 6.3 选择平台并生成可复查的配置

建议每一套实验保留独立的本地环境文件。以下用 Bash 数组保存公共参数。示例从 DGX Spark 开始，在 GH200 上把前两行变量改为 `docker/split6.env` 与 `P5G_WNC_GH`。单独的本地文件放到仓库外，避免把站点配置误提交。

```bash
template=docker/split6_dgx.env
profile=P5G_WNC_DGX
lab_dir="$HOME/ocudu-lab/$profile"
mkdir -p "$lab_dir"
lab_env="$lab_dir/split6.env"

if [ ! -e "$lab_env" ]; then
  cp "$template" "$lab_env"
  printf '\nAERIAL_RUN_L1_ARGS=%s\n' "$profile" >> "$lab_env"
fi

base=(-f docker/docker-compose.yml)
dc=(docker compose --env-file "$lab_env" "${base[@]}")
"${dc[@]}" config --services
"${dc[@]}" config --images
"${dc[@]}" config --quiet
```

本地文件已经存在时，命令会保留之前的内容。确认 `GNB_CONFIG_FILE`、`AERIAL_RUN_L1_ARGS` 以及各 IP 仍对应当前实验。下面用 Compose 的 JSON 输出打印部分字段，避免把整份环境和签约数据一起写进调试报告。

```bash
"${dc[@]}" config --format json | python3 -c '
import json, sys
s = json.load(sys.stdin)["services"]
for name, v in s.items():
    print(name, v.get("image"), v.get("ipc"), v.get("user"))
    for key in ("GNB_CONFIG_TEMPLATE", "GNB_CONFIG_OVERLAY",
                "GNB_MAIN_POOL_CPUS", "AERIAL_RUN_L1_ARGS"):
        if key in v.get("environment", {}):
            print(" ", key, v["environment"][key])
print("L1 command", s["aerial"].get("command"))
'
```

这里有两条路径规则。命令行 `--env-file` 从当前工作目录解析，所以本文用绝对路径。Compose 里的相对挂载路径以第一个 Compose 文件所在目录为基准，故 `../configs` 对应 `ocudu-aerial/configs`。同时检查当前 shell 是否已经导出了同名变量，它们可能覆盖环境文件。详细行为见 [Compose 变量插值](https://docs.docker.com/compose/how-tos/environment-variables/variable-interpolation/)。

### 6.4 首次构建与代理

先用有访问权限的 NGC 账号登录镜像仓库。随后显式列出三个构建目标。下面两种构建命令选择其一。

```bash
docker login nvcr.io
"${dc[@]}" build 5gc gnb aerial
```

如果构建过程需要代理，可以仅在本次构建传入代理参数。以下地址是示例，替换成构建容器实际能到达的代理地址。构建容器内的 `127.0.0.1` 通常指向容器自身。

```bash
proxy_url=http://192.0.2.10:7890
"${dc[@]}" build \
  --build-arg HTTP_PROXY="$proxy_url" \
  --build-arg HTTPS_PROXY="$proxy_url" \
  --build-arg ALL_PROXY="$proxy_url" \
  --build-arg NO_PROXY="localhost,127.0.0.1" \
  5gc gnb aerial
```

[Docker 的预定义代理参数](https://docs.docker.com/build/building/variables)用于构建步骤，例如下载软件包或通过 HTTPS 拉取依赖。它们不会回头改变宿主机执行 `git submodule update` 时的网络，也不能代替 Docker daemon 或 BuildKit 在解析 `FROM` 基础镜像时需要的代理和认证。排障时先看失败位置。

| 停在哪一步 | 先检查 |
|---|---|
| 递归初始化 OCUDU 或插件失败 | 宿主机访问 GitLab 的网络与子模块提交 |
| `load metadata for nvcr.io` 失败 | NGC 登录、基础镜像权限、构建器网络与证书 |
| `apt-get`、`git clone` 或 `pack_nvipc.sh` 中途失败 | 对应 RUN 步骤的代理、DNS、证书和下载源 |
| 编译时报 `scf_5g_fapi.h` 不存在 | Aerial 子模块目录、构建上下文、头文件复制步骤 |
| ARM 编译出现加密指令相关错误 | [`check_cpu_crypto.sh`](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/docker/check_cpu_crypto.sh) 的编译探测、目标 CPU 和编译器版本 |
| L1 构建时找不到 `libcuda.so.1` | 使用的开发基础镜像、CUDA stub 或 compat 库路径 |

三项服务在当前文件里都声明了 `pull_policy: build`。若已经完成构建并希望本次启动复用本地镜像，下面明确指定 `--no-build --pull never`。使用这一方式前，要保证三个镜像确实存在，并且本地标签对应刚才的构建。

```bash
"${dc[@]}" up -d --no-build --pull never 5gc aerial gnb
"${dc[@]}" ps -a
"${dc[@]}" logs --tail 100 5gc aerial gnb
```

使用默认部署方式时，也可以直接执行 `./install.sh build` 和 `./install.sh up`。需要非默认环境文件时使用 `SPLIT6_ENV_FILE="$lab_env" ./install.sh up`。注意 [`install.sh`](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/install.sh) 的 `up` 分支会额外传 `--build`，每次都进入构建检查。

### 6.5 修改配置后，到底要不要重新编译？

| 修改内容 | 通常需要的动作 | 原因 |
|---|---|---|
| 宿主机 `configs/gnb_split6.yml` | 让 gNB 重新启动并渲染，协调 L1 小区状态 | 配置目录运行时挂载 |
| `GNB_CONFIG_OVERLAY`、CPU 掩码、`AERIAL_RUN_L1_ARGS` | 重新执行带正确环境文件的 Compose `up`，按需重建容器 | 变量在创建容器时确定，单纯 `restart` 会沿用旧环境 |
| 已挂载的控制器 YAML 或 nvlog 配置 | 按计划重启对应服务，必要时重新完成小区启动 | 文件运行时挂载，进程会在启动时读取 |
| OCUDU 调度器或 `plugins/aerial` 的代码 | 重新构建 `gnb`，或在开发容器中重新编译 | 程序和插件在编译时组合 |
| Aerial PHY 内核或控制器代码 | 重建对应 L1 二进制 | 默认部署运行镜像中的编译产物 |
| FAPI 布局或 nvIPC ABI | 同步双方版本，复查头文件和库后重建 | 共享内存两端必须理解相同的数据结构 |

## 7. 用 Open5GS 完成第一次单小区接入

### 7.1 先确认三个容器究竟在等谁

默认 `ran` 网络是 `10.53.1.0/24`，Open5GS 为 `10.53.1.2`，gNB 为 `10.53.1.3`。gNB 还连接 `172.19.1.0/24` 的 metrics 网络，地址为 `172.19.1.3`。Aerial 则使用主机网络。核心网一侧的 IP 调整不改变 L1 前传口的 MAC 或 VLAN。

`gnb` 对两个依赖采用不同条件。Open5GS 必须通过健康检查，包含 `127.0.0.20:7777` 的 UDR 服务和 SCTP 38412 的 NGAP 监听。Aerial 只需达到 `service_started`。因此，即使 Docker 的依赖关系完全满足，Aerial 仍可能在初始化网卡、GPU 或 MPS。

```bash
docker inspect --format '{{.State.Health.Status}}' open5gs_5gc
docker exec open5gs_5gc ss -H -l -A sctp
docker logs --tail 150 ocudu_aerial
docker logs --tail 150 ocudu_gnb
docker exec ocudu_gnb sh -c 'tr "\000" " " < /proc/1/cmdline; echo'
```

`GNB_START_DELAY` 支持非负整数秒，可以用于复现启动先后关系的影响。如果加延时后偶尔能启动，说明应进一步记录 L1 实际就绪时间与消息次序。任意固定延时都无法检测网卡初始化失败、配置无效或共享内存权限不一致。

### 7.2 确认 gNB 实际读的是什么配置

[渲染脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/scripts/render_gnb_config.sh)先展开包含默认值的占位表达式，再用 `envsubst` 替换核心网和本地 IP。默认输出由 `mktemp` 生成，形式为 `/tmp/gnb_config.XXXXXX.yml`。实际文件名会随启动改变。README 里简写成 `/tmp/gnb_config.yml`，排障时应以当前进程参数和日志为准。

```bash
docker logs ocudu_gnb 2>&1 | grep -E 'Rendered gNB config|gNB config overlay' | tail -6
docker exec ocudu_gnb sh -c 'ls -lt /tmp/gnb_config.*.yml | head'
docker exec ocudu_gnb sh -c 'tail -80 /tmp/gnb.log'
```

命名卷 `gnb-storage` 挂载到 `/tmp`。这个目录可能残留前一次实验的日志、配置和 PCAP。先确定时间戳和本次进程实际使用的路径，再解释其中的地址、PCI 与 CPU 参数。

### 7.3 签约文件、PLMN 与数据业务

默认 Open5GS 容器将签约表挂载到 `/open5gs/subscriber_db.csv`，并显式设置 `SUBSCRIBER_DB=subscriber_db.csv`。这个设置很重要，它会让入口程序走 CSV 文件路径，避免只读取环境文件里的单个内联订户。

默认示例说明给出的 DNN 为 `internet`，SST 为 1，SD 包括 `19cde1` 和 `ffffff`。使用独立测试 SIM 时，在本地副本中按实际卡数据配置身份与鉴权参数，保持核心网切片策略、DNN 和 UE 配置相符。不要把真实鉴权材料放进公开文章、截图或工单。

```bash
if [ ! -e configs/subscriber_db.local.csv ]; then
  install -m 600 configs/subscriber_db.csv configs/subscriber_db.local.csv
fi
git check-ignore configs/subscriber_db.local.csv
```

私有副本准备好后，直接运行 Compose 的用户需要在选定的本地环境文件里把 `OPEN5GS_SUBSCRIBER_DB_PATH` 设为 `../configs/subscriber_db.local.csv`。使用 `install.sh` 时，若当前仍为默认数据库路径，它会优先选择已存在的本地副本。两种入口可能因此读到不同的签约表。

```bash
docker inspect open5gs_5gc --format \
  '{{range .Mounts}}{{println .Source "->" .Destination}}{{end}}'
```

这条命令只核对挂载来源，不会把签约内容打印到终端。即使路径正确，也要在核心网日志里确认订户已加载并完成鉴权。

### 7.4 以接入事件为单位做验收

| 阶段 | 需要看到的证据 | 这一阶段仍不能说明什么 |
|---|---|---|
| 容器启动 | 三个服务运行，5GC 健康 | gNB 与 AMF 是否完成 NG Setup |
| 核心网连接 | SCTP 建连，NG Setup 成功 | 射频链路是否已发射正确的同步信号 |
| 小区配置 | L1 收到配置，返回成功，处理 START | 特殊时隙的符号表是否完整 |
| 时隙运行 | 来自 Aerial 的 SFN/slot 连续，L2 有持续调度 | UE 是否能正确解出广播 |
| UE 搜网 | 终端可以发现目标频点、PCI，解出必要系统信息 | 上行 PRACH 能否返回 |
| 随机接入 | 看到前导指示、RAR、Msg3 和竞争解决过程 | SIM 鉴权是否成功 |
| 注册与会话 | 注册成功，PDU 会话建立并分到 UE 地址 | 数据网出口、DNS 和 MTU 是否正确 |
| 双向业务 | 网络端和终端分别收到流量，记录丢包、速率、时延 | 长时间稳定性与多 UE 容量 |

这张表用于分层取证，实际启动中 NG Setup 与 PHY 准备可能并行。手机只能搜到小区时，优先补齐上行证据。手机已取得地址但打不开网页时，应先分开验证到 UPF、到外部 IP、域名解析和应用访问的路径。

如果只测试默认栈，完成第 14 节的日志归档后，可在宿主机执行 `"${dc[@]}" down`，停止并移除本次 Compose 容器，保留命名卷。切换为另一套 Compose 文件时也要使用与启动时相同的参数结束原实验。以下各节沿用第 6 节定义的 Bash 变量，新开终端时需重新定义。

## 8. 已有 OAI CN5G，如何保留原来的核心网？

NVIDIA 提供了两份配套文件。[Compose 覆盖文件](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/docker/docker-compose.oai-cn.yml)负责修改服务依赖和 Docker 网络，[OAI 专用 gNB 模板](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/configs/gnb_split6_oai_cn.yaml)负责修改 AMF、gNB 地址与跟踪区。它们要一起理解。

| 参数 | 默认 Open5GS | OAI CN5G 示例 |
|---|---|---|
| 核心网运行方式 | 本项目构建并启动 | 外部项目预先启动 |
| AMF | `10.53.1.2` | `192.168.70.132` |
| gNB 对 AMF 的绑定地址 | `10.53.1.3` | `192.168.70.140` |
| NGAP | SCTP 38412 | SCTP 38412 |
| TAC | 7 | 1 |
| PLMN / SST | `00101` / 1 | `00101` / 1 |
| MAC 日志级别 | `info` | `debug` |
| 外部 Docker 网络 | 无此要求 | `oai-cn5g-public-net` |

覆盖文件把 `5gc` 放进独立的 `open5gs` profile，并通过 [`!override`](https://docs.docker.com/reference/compose-file/merge/) 替换 `gnb.depends_on`。gNB 仍依赖 Aerial 启动，同时加入现有 OAI 网络。这里替换的是依赖字段，基础文件的网络仍可能保留，因此实际绑定地址要逐项核对。

以下是切换到 OAI 的独立实验流程。若上一组服务仍在使用相同容器名、GPU 或前传口，应先保存记录并有计划地结束上一组实验。新实验不需要再构建 Open5GS。

```bash
docker network inspect oai-cn5g-public-net \
  --format '{{json .IPAM.Config}}'

oai=(docker compose --env-file "$lab_env" \
  -f docker/docker-compose.yml -f docker/docker-compose.oai-cn.yml)
"${oai[@]}" config --quiet
"${oai[@]}" config --services
"${oai[@]}" build aerial gnb
"${oai[@]}" up -d --no-build --pull never aerial gnb
"${oai[@]}" logs --tail 100 gnb
```

部署前确认网络实际存在、子网包含 `192.168.70.140` 且该地址空闲。若当前 Compose 无法识别 `!override`，先更换支持这一语法的版本，并用 `config` 确认合并结果。直接删掉标签可能让 Open5GS 的依赖重新出现。

OAI 模板把两端地址写成了字面值。即使通用环境文件里仍有 `OPEN5GS_IP=10.53.1.2`，渲染器也不会把 OAI 的固定 AMF 地址改回去。反过来，只改 `OPEN5GS_IP` 同样无法重定向这份 OAI 模板。现场地址不同，需要同步修改专用模板和外部网络分配。

**一个容易漏掉的检查是 N3。** NG Setup 成功只说明 N2 控制面可用。若注册后有 UE IP 却没有下行业务，应检查会话建立中通告的 GTP-U 端点、UPF 至 gNB 的路由以及 gNB 多网卡选址。此后再检查数据网出口与 DNS。默认 Open5GS 测速脚本中的容器名和地址也需要换成 OAI 实际的 UPF 网络环境。

## 9. 第二个小区怎么加？一次强制切换能证明什么？

### 9.1 两份覆盖配置分别改变了什么？

项目将公共射频和调度参数放在基础配置中，双小区特有的差异放在另一个文件的 `cells` 列表里。启动器使用两次 `-c` 传递它们，第二份配置覆盖相应设置。覆盖文件本身不经过环境变量渲染。

| 选用的文件 | 小区 1 | 小区 2 | 适合观察 |
|---|---|---|---|
| 只用 `gnb_split6.yml` | n78、PCI 1、3,750 MHz | 无 | 单小区接入、负载基线 |
| [`gnb_split6_n78x2.yml`](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/configs/gnb_split6_n78x2.yml) | n78、PCI 1 | n78、PCI 2，PRACH 根序列索引 64 | 同频覆盖、干扰及切换 |
| [`gnb_split6_n78_n48.yml`](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/configs/gnb_split6_n78_n48.yml) | n78、PCI 1 | n48、PCI 2，ARFCN 643276 | 异频配置、终端频段能力与切换 |

第一份双小区覆盖文件把第二个小区的 PRACH 根序列索引改为 64。第二份双频段文件显式改变 band 与 ARFCN，却没有写同样的 PRACH 覆盖。不能把两份文件的差异混在一起描述。尤其在 n48 实验中，还要核查终端支持的带宽组合、第二台 RU 的频段和测试条件。

若只想确认 Compose 有没有选中第二份文件，可以在宿主机运行下面的只读检查。

```bash
GNB_CONFIG_OVERLAY=gnb_split6_n78x2.yml \
  "${dc[@]}" config | grep -E 'GNB_CONFIG_(TEMPLATE|OVERLAY)|AERIAL_RUN_L1_ARGS'
```

这条命令只修改本次 `config` 的输入。正式运行时，要把选定的 `GNB_CONFIG_OVERLAY` 与对应的 `AERIAL_RUN_L1_ARGS` 一起写入实验环境文件，并核对 L1 控制器文件已经存在。若自定义文件名为 `cuphycontroller_LAB_2CELL.yaml`，传给脚本的是 `LAB_2CELL`。

### 9.2 为什么 L1 文件里已经有 8 条 cell，仍要准备第二个小区？

本次读取两份 WNC 模板，每份都有 8 个 `cells` 条目，L2 适配器也预列了多个 instance。与此同时，基础 gNB 直接配置的是一个小区。三种数目表达的含义不同。

- YAML 里的条目描述可供选择的参数和资源配置。
- 真正启动的小区需要上层实例发出对应配置，并在 L1 完成创建与启动。
- 能在给定带宽、天线数、UE 数和业务负载下稳定工作的数量，还要由实际测试确定。

同样，[Aerial 26-2 发布说明](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/release_notes/latest_release.html)中有 DGX Spark 配合 eCPRI 测试设备和菊花链拓扑的四小区性能数据。它有自己的测试设备、业务模型和软件组合。不能直接把那组结果写成 OCUDU 插件配四台商用 O-RU 的 OTA 验收值。这里的示例明示了单小区和两种双小区配置，真实硬件上的多小区容量应单独记录。

双小区实验前可以先完成下面这张映射表，每个空格都要有配置或日志证据。

| 检查项 | 小区 1 | 小区 2 |
|---|---|---|
| gNB 侧 PCI | 1 | 2 |
| 频率 | 3750 MHz | 3750 或 3649.14 MHz |
| Aerial 侧实例 | 记录 CONFIG 中的实例号与日志中的物理小区 ID | 独立核对，避免把 PCI 直接当数组下标 |
| 前传 | NIC、RU MAC、VLAN、PCP、eAxC | 第二组实际前传参数 |
| 时钟 | RU 锁定、PHC 偏差与稳定窗口 | 同步源和窗口对齐 |
| 单独验证 | 搜网、接入、上下行流量 | 重复同样的单小区测试 |
| 同时运行 | 同时记录流量和错误 | 同时记录流量和错误 |

### 9.3 强制切换脚本如何找到目标小区？

[`ho_ue.sh`](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/scripts/ho_ue.sh) 默认读取 `ocudu_gnb` 最近 80 行日志，从调度器输出中找第一列为 PCI、第二列匹配 RNTI、第三列为竖线的记录。若有多条匹配，它取最后一次出现的服务 PCI。当前小区为 1 时选择 2，当前为 2 时选择 1。

以下示例只适用于已经接入的测试 UE。执行前把 `0x4603` 换成最新调度表中的实际 RNTI。

```bash
docker logs --tail 80 ocudu_gnb
./scripts/ho_ue.sh 0x4603
```

对使用默认 PCI 的 OAI CN5G 场景，应按模板将 TAC 改为 1，并在需要时扩大日志范围。

```bash
HO_TAC=1 HO_LOG_TAIL=300 ./scripts/ho_ue.sh 0x4603
```

若服务 PCI 为 1，使用 Open5GS 默认参数时，脚本生成的控制台命令为 `ho 1 0x4603 2 00101 7`。它通过容器内 `/proc/1/fd/0` 把命令送进 gNB 标准输入。生产 `gnb` 服务的 `stdin_open: true` 正是为了让这种控制方式可用。开发容器里 PID 1 可能仍在执行 `sleep infinity`，此时沿用同一方法并不能把命令送给手工启动的 gNB。

两个注意点很实用。其一，脚本把不带 `0x` 的输入也按十六进制解析。其二，RNTI 在小区内有意义，不同小区可能出现相同值。多 UE 场景要先用终端测量与小区上下文确认对象，再执行切换。

判断切换成功至少需要三项证据。目标小区出现新的 UE 上下文和调度，终端的服务 PCI 发生变化，持续业务在可接受的中断时间后恢复。强制命令能帮助验证切换执行路径，自动测量上报、事件触发和移动性策略仍需另外设计实验。

## 10. 验证 4T4R、MCS 与 SRS，先弄清功能边界

从 OCUDU 支持某个配置，到最终用户获得对应无线能力，中间还隔着插件字段翻译、Aerial 实现和设备能力。下面列出几个会直接影响实验结论的例子。

### 10.1 4 根接收天线能否得到 4 层上行？

4 根接收天线可以接收单层传输，也可以给接收合并提供更多观测。空间层数还取决于 UE 发射能力、SRS 端口、码本、调度和实际无线信道。仓库的能力说明给出 OCUDU 上行默认最大 rank 为 1，码本式多层上行需要 SRS，层数受到 SRS 端口数约束。

以下四个观察量应分别记录。

| 观察量 | 能证明的事情 |
|---|---|
| `nof_antennas_ul: 4` | 上层把 4 路上行天线作为配置输入 |
| 4 条 PUSCH eAxC 流有数据 | 前传侧有相应接收路径 |
| `enable_srs: 1` | L1 模板打开了 SRS 相关处理能力 |
| UE 实际获配的 PUSCH 层数、SRS 配置和 CRC 结果 | 目标 UE 是否真正工作在多层上行 |

下行也存在相同的区别。`pdsch.max_rank: 4` 说明调度上限。只有结合实际调度层数、UE 能力、有效 MCS 和 BLER，才能回答第四层有没有带来净吞吐收益。

### 10.2 当前插件明确记录了哪三项限制？

| 限制 | 1.0.0 的行为 | 会影响什么实验 |
|---|---|---|
| 单 section TDD 符号表 | 未发送 `TDD_PERIOD` 和 `SLOT_CONFIG` | 特殊时隙前传符号范围，见第 4 节 |
| 下行预编码 | 没有向 Aerial 注册 OCUDU 选择的预编码矩阵，PDSCH 的矩阵和波束索引固定为 0 | 动态码本、波束选择、基于 PMI 的预编码策略 |
| PUSCH CSI Part 2 | 缺少 `UCI_CONFIG` 映射表，且 PUSCH PDU 的相关使能标志有问题 | 依赖可变长度 CSI Part 2 的反馈实验 |

Aerial 端有 [`UCI_CONFIG` 处理分支](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/scfl2adapter/lib/scf_5g_fapi/scf_5g_fapi_phy.cpp#L3049-L3062)和[映射表解析器](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/scfl2adapter/lib/scf_5g_fapi/scf_5g_fapi_uci_config_parser.cpp)，SCF 头文件把该 TLV 定义为 `0x1036`。接收端具备解析代码，只能证明它知道怎样处理该字段。插件没有发送映射信息时，端到端功能仍然缺失。

下行预编码也是类似的情况。若希望验证一个新的波束选择算法，最早应看的指标是 OCUDU 输出的索引能否在送往 Aerial 的 PDSCH PDU 里观察到相应变化。若调度器已经改变选择，线上索引始终为 0，继续收集吞吐数据很难区分不同策略的效果。

### 10.3 链路自适应的三个读数陷阱

**MCS 数字必须与表名一起看。** 按本项目的 OCUDU 能力说明，常用 64-QAM 数据表的最大数据 MCS 为 28，256-QAM 表为 27。两份日志中的 MCS 数值即使一样，对应调制阶数与编码率也可能不同。

**PUCCH 格式按小区配置组合。** 参考文档列出了 `f0_and_f2`、`f1_and_f2`、`f1_and_f3`、`f1_and_f4`。分析 HARQ-ACK、SR 和 CSI 时，先确认 UE 使用的资源集与格式，再核对 UCI 指示对应的内容。不能把 OCUDU 能配置的所有组合视为该插件在每一款终端上均已验证。

**SRS 参数有自己的计数方向。** 仓库说明支持每资源 1、2、4 个符号，起始位置参数从时隙末尾反向计数。对普通 CP 的 14 符号时隙，位置 0 从最后一个符号理解。涉及多符号时仍需核对持续长度与实际映射范围，尤其要确认资源全部落在许可的上行符号内。

## 11. 如何测出一组可解释的吞吐率？

仓库同时提供了 [网络侧 Bash 脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/test_scripts/run_iperf3_nw.sh)和 [Android 侧 PowerShell 脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/test_scripts/run_iperf3_ue.ps1)。两边分别充当客户端与服务端，方向是相对于手机定义的。

| 测试 | 发送端 | 接收端 | 脚本默认设置 |
|---|---|---|---|
| 下行 DL | 网络侧客户端 | 手机上运行的服务端 | UE 目标 `10.45.0.16`，端口 5202，UDP 发送目标 2000M |
| 上行 UL | 手机客户端 | 核心网侧服务端 | `10.45.0.1:5201`，UDP 发送目标 200M |
| 双 UE | 两套客户端或服务端 | 按 UE 地址区分 | 第二条上行默认 5203，第二个下行目标需另给 IP |

网络侧默认通过 `--network container:open5gs_5gc` 共用 Open5GS 容器的网络命名空间，默认数据包长度 1200 字节，测试时长 300 秒。UE 侧需要 ADB 已授权，手机上已有可执行的兼容版 iperf3，脚本默认路径为 `/data/local/tmp/iperf3.20`。使用其他路径时通过 `-IperfPath` 指定。

**2000M 和 200M 是 UDP 发送目标。** 如果无线链路的能力低于这个负载，发端仍可能显示接近目标的发送速率。报告应采用接收端吞吐、丢包和抖动，结合无线侧 MCS、层数、BLER 与 PRB 占用分析。

### 11.1 先做一组短时单向测试

下面采用较低的起始负载，方便先排除自身网络、路由和客户端启动时序的问题。替换 UE 地址，确认业务经过试验蜂窝网络。在有多台 ADB 设备时用 `-Serial` 指定目标。

**下行先开手机服务端。** 在运行 ADB 的 Windows 控制机上，从复制好的项目目录执行。

```powershell
adb devices
adb shell /data/local/tmp/iperf3.20 --version
.\test_scripts\run_iperf3_ue.ps1 -Mode dl -TestSeconds 90
```

手机服务端就绪后，在 Linux 主机执行 30 秒下行。这里把默认的网络端倒计时改成 2 秒。手机端留出更长的接收时间，避免两端分别计时导致末尾被截断。

```bash
CLIENT_TARGET_IP=10.45.0.16 TEST_SECONDS=30 \
BANDWIDTH=100M CLIENT_START_DELAY_SEC=2 \
  ./test_scripts/run_iperf3_nw.sh --mode dl
```

**上行先开网络服务端。** 在 Linux 主机执行下面的命令，等它报告监听就绪。

```bash
SERVER_BIND_IP=10.45.0.1 ./test_scripts/run_iperf3_nw.sh --mode ul
```

再在 Windows 控制机运行上行客户端。

```powershell
.\test_scripts\run_iperf3_ue.ps1 -Mode ul -TestSeconds 30 -Bandwidth 20M
```

网络侧的纯 UL 模式会等待服务端进程结束。记录完客户端与服务端结果后可在该终端结束此次测试。若将两个方向改成 `both`，还要检查 `UE_TEST_SECONDS`、`CLIENT_START_DELAY_SEC` 与 `NW_UL_HOLD_AFTER_DL_SEC`，防止下行先结束时把上行服务一并停掉。手机脚本退出时可能按 iperf3 路径清理进程，不宜和同一路径下的其他测试共用一台手机。

### 11.2 用同一套条件做阶梯负载

建议先单 UE、单方向，再进入双向和多 UE。在每一档记录相同时间窗口，首轮不改变 TDD、增益和调度器参数。下面是实验设计示例，数值均为发送目标。

| 轮次 | 发送目标 | 重点观察 |
|---|---|---|
| 1 | DL 100 Mbps，UL 20 Mbps，分别测 | 数据路径与稳定性 |
| 2 | DL 300、600、900 Mbps，逐档测 | 下行层数、MCS、重传与接收吞吐拐点 |
| 3 | UL 50、100、150 Mbps，逐档测 | PHR、SINR、上行带宽、CRC、前传缺包 |
| 4 | 取单向稳定档位同时收发 | PUCCH 反馈、调度竞争和时隙错误 |
| 5 | 增加第二台 UE，固定总发送目标 | 小区总吞吐、每 UE 吞吐与公平性 |
| 6 | 稳定流量下触发一次切换 | 中断时长、丢包、目标 PCI 与恢复时间 |

若要观察手机侧变化，[飞行模式脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/test_scripts/adb-airplane-mode.ps1)可以读取或改变连接状态，[小区监测脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/test_scripts/adb-telephony-registry-monitor.ps1)则通过 Android 的 `dumpsys telephony.registry` 轮询服务状态。以下示例只读状态，监测 30 次。

```powershell
.\test_scripts\adb-airplane-mode.ps1 -Status
.\test_scripts\adb-telephony-registry-monitor.ps1 -IntervalSeconds 1 -Count 30
```

一秒一次的 Android 状态轮询适合观察注册与服务小区变化。要测几十毫秒级的切换中断，应取连续业务包的时间戳，结合 gNB 事件时间与端到端丢包记录。

## 12. 开发模式，怎样只改调度器或插件？

如果修改的是 OCUDU 调度策略、FAPI 适配逻辑或日志，反复构建整套 L1 会浪费时间。开发模式提供两个来源不同的容器，`gnb_dev` 使用 [专用开发镜像](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/docker/Dockerfile.split6.dev)，`aerial_dev` 使用 NGC 的 Aerial 开发基础镜像。两边都把源码目录挂到容器内。

| 宿主机位置 | 容器内位置 | 用途 |
|---|---|---|
| `ocudu/` | `gnb_dev:/workspace` | OCUDU 源码 |
| `ocudu/build/` | `gnb_dev:/workspace/build` | gNB 构建目录 |
| `scripts/` | `gnb_dev:/workspace/split6_scripts` | 编译和运行脚本 |
| `aerial-cuda-accelerated-ran/` | `aerial_dev:/opt/nvidia/cuBB` | L1 源码和构建产物 |
| `nvipc_src/` | `aerial_dev:/nvipc_out`、`gnb_dev:/workspace/gt_common_libs` | 在两边共享打包后的 nvIPC 源码 |

### 12.1 避免开发栈和默认栈一起启动

默认三个服务没有设置 profile，开发服务才标为 `dev`。只打开 `--profile dev` 而不点名服务，可能让默认的 gNB 和 Aerial 也参与启动。尤其两个 L1 共用主机 IPC、前传设备和同一默认前缀时，应显式点名。

另一个细节是 `gnb_dev` 的默认命令为 `sleep infinity`，但 `aerial_dev` 默认直接运行 `run_l1.sh`。如果宿主机源码中还没有可执行的 `cuphycontroller_scf`，开发 L1 容器可能很快退出，后面的 `docker exec` 就进不去了。

对首次编译，可在独立的实验副本中准备下面的本地覆盖文件，例如保存在 `$lab_dir/dev-hold.yml`，让开发 L1 先保持运行。该文件是本文根据 Compose 行为给出的辅助方案。

```yaml
services:
  aerial_dev:
    command: ["fixuid", "/bin/bash", "-c", "exec sleep infinity"]
```

```bash
dev=(docker compose --env-file "$lab_env" \
  -f docker/docker-compose.yml -f "$lab_dir/dev-hold.yml" --profile dev)
"${dev[@]}" config --quiet
"${dev[@]}" build 5gc gnb_dev
"${dev[@]}" up -d 5gc gnb_dev aerial_dev
"${dev[@]}" ps -a
```

这里假设默认栈已经退出，并且使用 Open5GS。开发 gNB 默认使用 `10.53.1.4` 与 `172.19.1.4`。请确认挂载目录对容器内用户可写。开发容器的编译会直接在宿主机写入文件。

### 12.2 先同步接口，再编译两端

第一步，从 Aerial 开发容器调用 [nvIPC 打包脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/scripts/copy_nvipc_to_out.sh)。开发模式还需要手工完成生产 Dockerfile 自动做的头文件同步。下面只在目标文件不存在时创建它，已存在时用 `cmp` 检查差异。

```bash
docker exec ocudu_aerial_dev bash /nvipc_scripts/copy_nvipc_to_out.sh

src=aerial-cuda-accelerated-ran/cuPHY-CP/scfl2adapter/lib/scf_5g_fapi/scf_5g_fapi.h
dst=ocudu/lib/fapi_adaptor/phy/p7/scf_5g_fapi/scf_5g_fapi.h
if [ ! -e "$dst" ]; then
  install -D -m 644 "$src" "$dst"
fi
cmp "$src" "$dst"
```

若存在差异，先确认双方版本并保留本地修改，再同步正确头文件。第二步，编译 gNB 侧的 nvIPC 和 OCUDU。

```bash
docker exec -it ocudu_gnb_dev bash
```

在 gNB 开发容器内执行以下命令。

```bash
cd /workspace
test -s plugins/aerial/CMakeLists.txt
DO_INSTALL=1 ./split6_scripts/build_nvipc.sh
./split6_scripts/build_gnb_split6_aerial_plugin.sh
find /usr/local /workspace/plugins/aerial/gt_common_libs/build \
  -name 'libnvipc.so*' -print
```

为什么这里选用带 `aerial_plugin` 后缀的脚本？[通用脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/scripts/build_gnb_split6.sh)在检测到插件 CMake 文件时才增加插件选项。[专用脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/scripts/build_gnb_split6_aerial_plugin.sh)在找不到插件时直接报错，更适合把“必须编入 Aerial 插件”当作实验前提的场景。

还应注意 [`build_nvipc.sh`](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/scripts/build_nvipc.sh) 的实际目录。它会把 `/workspace/gt_common_libs` 的内容复制到 `/workspace/plugins/aerial/gt_common_libs` 再构建。若安装库的目录与运行脚本默认值不同，应以 `find` 找到的真实库目录设置 `NVIPC_LIB_PATH`。不要把打包来源目录误当成最终编译目录。

第三步，在宿主机另开终端进入 L1 开发容器。

```bash
docker exec -it ocudu_aerial_dev bash
```

在 Aerial 开发容器中，沿用生产 Dockerfile 的关键构建参数，并启动已核对硬件参数的 L1。

```bash
cd /opt/nvidia/cuBB
./testBenches/phase4_test_scripts/build_aerial_sdk.sh \
  --preset 10_04 --targets cuphycontroller_scf -- \
  -DENABLE_CONFORMANCE_TM_PDSCH_PDCCH=OFF \
  -DENABLE_CPPCHECK=OFF \
  -DENABLE_PYAERIAL=OFF \
  -DENABLE_GPU3GPPCHAN_PYTHON=OFF
./run_l1.sh "$AERIAL_RUN_L1_ARGS"
```

最后回到 gNB 容器。如果确认库位于 `/usr/local/lib`，执行下面的命令。若库位于其他目录，替换为实际目录。

```bash
cd /workspace
NVIPC_LIB_PATH=/usr/local/lib ./split6_scripts/run_gnb_split6.sh
```

开发实验完成后，先在各自的前台终端正常结束 gNB 与 L1，保存日志和代码差异，再在宿主机用 `"${dev[@]}" down` 结束这一组容器。恢复默认部署时使用原始 Compose 参数，避免把临时的 `sleep infinity` 带到运行实验中。

## 13. 不接 O-RU，能提前验证哪些问题？

### 13.1 启动前检查一次 CPU 与 TDD

下面给出一个独立的小工具。它读取**已经渲染的**基础 gNB YAML，沿着控制器的 `l2adapter_filename` 找到 L2 配置，计算频率、TDD 符号分配和部分关键线程的 CPU 集合交集。把代码保存为 `audit_split6.py`，使用带 PyYAML 的 Python 3 执行。

```python
from pathlib import Path
import sys
import yaml

def read(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))

def expand(mask):
    cpus = set()
    for block in str(mask).split(","):
        ends = list(map(int, block.split("-")))
        cpus.update(range(ends[0], ends[-1] + 1))
    return cpus

gnb = read(sys.argv[1])
ctrl_file = Path(sys.argv[2])
ctrl = read(ctrl_file)
adapter = read(ctrl_file.parent / ctrl["l2adapter_filename"])
drv = ctrl["cuphydriver_config"]
cell = gnb["cell_cfg"]
arfcn = int(cell["dl_arfcn"])
if not 600000 <= arfcn <= 2016666:
    raise ValueError("本例只处理 15 kHz 全球频率栅格区间")

tdd = cell["tdd_ul_dl_cfg"]
patterns = [tdd] + ([tdd["pattern2"]] if "pattern2" in tdd else [])
slots = dl = ul = 0
for p in patterns:
    slots += p["dl_ul_tx_period"]
    dl += 14 * p["nof_dl_slots"] + p["nof_dl_symbols"]
    ul += 14 * p["nof_ul_slots"] + p["nof_ul_symbols"]
assert dl + ul <= 14 * slots
mask = expand(gnb["expert_execution"]["affinities"]["main_pool_cpus"])
l1 = set(drv["workers_ul"] + drv["workers_dl"])
l1.update([ctrl["low_priority_core"], drv["dpdk_thread"]])
for key in ("timer_thread_config", "message_thread_config",
            "nonslot_lp_thread_config"):
    l1.add(adapter[key]["cpu_affinity"])
if drv["enable_h2d_copy_thread"]:
    l1.add(drv["h2d_copy_thread_cpu_affinity"])

ru = drv["cells"][0]
print("MHz", round(3000 + (arfcn - 600000) * 0.015, 3))
print("slots, DL, UL, flexible", slots, dl, ul, 14 * slots - dl - ul)
print("main pool", sorted(mask), "overlap", sorted(mask & l1))
print("first RU", ru["nic"], "VLAN", ru["vlan"], "PCP", ru["pcp"])
if ru["ru_type"] == 1 and dl + ul < 14 * slots:
    print("CHECK: special-slot section range, plugin 1.0.0")
```

如果已有运行中的 gNB，可以先从启动日志确认配置路径，再用 `docker cp` 复制到本地。若要在 Docker 启动之前检查仓库默认参数，也可以在装有 `gettext-base` 的 Linux 主机上运行原始渲染脚本。下面只读取仓库自带的简单键值环境文件，不要用 `source` 加载未经检查的外部文件。

```bash
cfg=aerial-cuda-accelerated-ran/cuPHY-CP/cuphycontroller/config
work=$(mktemp -d)
(
  set -a
  source docker/split6_dgx.env
  set +a
  GNB_CONFIG_TEMPLATE="$PWD/configs/gnb_split6.yml" \
  GNB_CONFIG_RENDERED="$work/gnb-dgx.yml" \
    bash scripts/render_gnb_config.sh
)
python3 audit_split6.py "$work/gnb-dgx.yml" \
  "$cfg/cuphycontroller_P5G_WNC_DGX.yaml"
```

下表是本文用同一段 Python 对照两套模板得到的输出摘要。第三行故意将通用 gNB 掩码与 DGX 的 PHY 模板配对，用于检查脚本是否真的能发现差异。

| gNB 环境 | L1 配置 | 主线程池与所查 L1 核交集 | 组合周期的 DL / UL / 灵活符号数 |
|---|---|---|---|
| `split6_dgx.env` | `P5G_WNC_DGX` | 空 | 98 / 32 / 10 |
| `split6.env` | `P5G_WNC_GH` | 空 | 98 / 32 / 10 |
| `split6.env` | `P5G_WNC_DGX` | **15、16** | 98 / 32 / 10 |

这组对照可以解释一个实际现象。即使 `run_l1.sh` 成功自动识别了 DGX Spark，只要 Compose 仍在读通用环境文件，gNB 就可能继续使用 `12-18` 的掩码。频率、带宽和 TDD 完全正确，任务却有机会和 L1 的关键线程竞争。

这段工具只检查样例字段，未合并第二个 `-c` 文件，也没有读取运行时自动绑核、IRQ、其他服务和线程实际亲和性。集合为空只能说明列出的静态配置没有重叠。是否满足时限，仍要看真实负载下的线程和时隙统计。

### 13.2 本文实际做过哪些离线测试？

为了把配置文件里“打算怎样启动”和脚本“实际交给程序什么参数”分开，本文在隔离目录中运行了原始渲染脚本和启动脚本。用 Git 附带的兼容 `envsubst` 实现替换本机缺少的 gettext 工具，用只记录参数的替身进程代替 `gnb_split_6`。下表为实际观察结果。

| 测试 | 结果 |
|---|---|
| 11 个 Shell 文件执行 `bash -n` | 通过，包含锁定版本 Aerial 的 `run_l1.sh` |
| 两套 gNB 环境 × 单小区、同频双小区、双频段、OAI 核心网 | 8 种启动参数组合符合预期，基础配置均可解析 |
| Open5GS 与 OAI 地址 | 前者 AMF 为 `10.53.1.2`、TAC 7，后者为 `192.168.70.132`、TAC 1 |
| 双小区覆盖 | 启动参数为两个 `-c`，基础配置在前，原始覆盖文件在后 |
| 不存在的覆盖文件、负数启动延时、空 gNB IP | 对应三项输入均被脚本拒绝 |
| 用模拟调度日志测试 `ho_ue.sh` | PCI 1 与 2 可双向生成预期命令，未知 PCI 3 被拒绝 |
| 频率和 CPU 静态检查 | 三组结果见上一节，成功识别故意引入的 CPU 15、16 交集 |

切换测试用替身命令模拟 `docker logs`，仅记录 `docker exec` 的目标命令，没有把命令送到真实终端。上述测试没有运行 Docker Compose、OCUDU C++ 配置解析器或 Aerial 硬件程序，也没有执行 Windows PowerShell 脚本。实际镜像兼容性、真实时隙、前传互通、切换和吞吐率均需在目标平台确认。

## 14. 从第一条异常开始排查

### 14.1 六种常见症状

| 观察到的现象 | 先核对的证据 | 下一步 |
|---|---|---|
| `aerial` 刚启动就退出 | 第一条错误、目标二进制、DMI 与控制器 YAML | 拆分镜像问题、平台识别失败和配置文件不存在 |
| gNB 已启动，只有占位时隙 | L1 的 CONFIG、START、连续时隙，nvIPC 前缀与运行库 | 核对插件、共享内存身份、L1 状态和真实消息来源 |
| 手机搜不到小区 | SSB 调度、前传 DL 计数、RU 发射状态、频率与同步 | 从 L1 驱动到空口逐段确认 SSB 是否出现 |
| 能搜网，接入始终不成功 | `RACH.indication`、RAR、Msg3、CRC 与 Msg4 | 若前导就缺失，重点看 PRACH eAxC、时机和前传接收窗口 |
| 注册完成但无法访问网络 | PDU 会话、N3 双向流量、UPF、路由与 DNS | 先测本地数据网，再逐步扩展到外网和域名 |
| 低负载稳定，高负载偶发断流 | 同一 SFN/slot 前后的 FAPI、调度、前传与 CPU 事件 | 分辨计时线程迟到、L2 调度异常和接收 IQ 缺失 |

### 14.2 常见 FAPI 错误码怎样解读？

以下错误码根据 [NVIDIA FAPI 错误表](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/cubb/cubb_integration_guide/scf_fapi/standard_support.html)整理。它们位于 `ERROR.indication` 的错误信息中，和第 3 节的**消息类型编号**是两套不同的编码。举例来说，消息类型 `0x03` 指 CONFIG 响应，而错误码 `0x03` 指时隙与预期不一致。

| 错误码 | 主要含义 | 第一项检查 |
|---|---|---|
| `0x01` | 当前状态不接受该消息 | CONFIG、START、STOP 的实际先后与是否重复 |
| `0x02` | 配置无效 | L1 拒绝的配置项、TLV 长度和实例 |
| `0x03` | 下行 TTI 的 SFN 或 slot 与预期不符 | 同一小区前后的真实时隙、请求编号和首发错误 |
| `0x06` | UL DCI 或 TX DATA 指向意外的帧号或时隙 | 调度与数据消息的关联、队列延迟 |
| `0x34` | L1 定时线程错过时隙边界，相应指示不会发给 L2 | timer 核、调度延迟、抢占与系统负载 |
| `0x36 / 0x37` | 下行或上行 C-plane 发送异常 | 网卡、发包时限、section 与符号范围 |
| `0x38` | 下行 GPU 处理失败 | 同时刻 GPU 和物理信道处理日志 |
| `0x42` | PTP 服务异常 | 时钟源、时间同步服务与链路状态 |
| `0x44` | O-RAN 前传上行 IQ 等待超时 | 对应 RU 的 UL 控制面、eAxC、VLAN、收包数与 Ta4 |
| `0x45` | 消息容量超过限制 | 超限信道类型、UE 数、每时隙 PDU 数与负载 |

### 14.3 两个排障推演

**情形一，先出现 `MSG_LATE_SLOT`，紧接着出现 SFN/slot mismatch。** 先按小区和时间对齐 L1 与 gNB 的记录。若 L1 报 `0x34`，那一条时隙指示可能已经被跳过，后面的时隙不匹配有可能是连锁反应。优先检查定时线程所在的 CPU 有没有被其他任务长时间占用。Spark 平台尤其值得先核对 15、16 两个逻辑核，再检查容器实际得到的 CPU 掩码和实时调度策略。

**情形二，`L1_MISSING_UL_IQ` 总在同一类特殊时隙出现。** 把出错的 slot 按组合周期归类。对于默认帧对齐方式，一个无线帧中相对位置 7 对应 slot 7 和 17。若错误集中在这两个位置，就可以把前传 C-plane 的起始符号、符号长度与实际收到的 IQ 时间戳逐项对照。假如全部上行时隙都没有数据，优先扩大到 RU 发流、MAC、VLAN、eAxC 和时钟状态。分布不同，最应该检查的环节也不同。

### 14.4 给下一轮实验留下能对齐的证据

默认 gNB 模板启用了 NGAP PCAP，目标文件为 `/tmp/gnb_ngap.pcap`，MAC PCAP 默认关闭。若问题出在注册，NGAP 很有帮助。若问题在空口随机接入和时隙调度，还需要相应的 MAC、FAPI 或前传侧数据。Aerial 适配器的 nvIPC PCAP 与 O-RAN 网线上的以太网抓包观察的是不同位置。

```bash
umask 077
run_dir=$(mktemp -d "$HOME/ocudu-run.XXXXXX")
git rev-parse HEAD > "$run_dir/revision.txt"
git submodule status --recursive -- ocudu aerial-cuda-accelerated-ran \
  > "$run_dir/submodules.txt"
"${dc[@]}" ps -a > "$run_dir/services.txt"
"${dc[@]}" logs --no-color --timestamps --since 15m \
  > "$run_dir/stack.log" 2>&1
docker cp ocudu_gnb:/tmp/gnb.log "$run_dir/gnb.log"
docker cp ocudu_gnb:/tmp/gnb_ngap.pcap "$run_dir/gnb_ngap.pcap"
printf '%s\n' "$run_dir"
```

运行时复制的 PCAP 可能仍在缓冲，严谨的结束记录应在程序正常关闭文件后补采。使用 OAI 核心网时，替换为对应 Compose 数组，并从外部核心网工程另取日志。对外共享之前检查日志和抓包里的用户标识、网络地址与业务数据。公开复现实验通常只需要脱敏后的参数、事件时间线和统计值。

## 15. 做完第一次实验，应该留下哪三个结论？

回到文章开头，如果 gNB 显示小区已经启动，手机却搜不到网，我会先找三份彼此独立的证据。

**第一份来自主机内部。** 确认实际加载的二进制和 nvIPC 库，找到 CONFIG 的处理结果，观察 START 之后是否有连续的真实时隙。如果只有那条 4 秒后出现的占位消息，检查范围仍然集中在 L1 启动与进程间通信。

**第二份来自网线和空口。** 确认正确的前传网口、VLAN、eAxC 和目标 MAC 上有对应小区的业务，检查 RU 授时与特殊时隙符号范围，再看终端能否解出 SSB、系统信息，以及基站是否收到随机接入前导。

**第三份来自端到端业务。** 核对从 NG Setup 到 UE 注册、PDU 会话、上下行接收吞吐的完整记录。确认单小区可重复后，再逐项引入第二台 RU、双频段、切换或新调度算法。

对从事 AI-RAN 研究的团队，这三份证据还有另一层价值。改动一个调度决策后，可以沿着 OCUDU 调度结果、FAPI 字段、PHY 执行结果和 UE 反馈逐段核实它到底改变了什么。尤其在预编码索引固定、部分 CSI 反馈还未贯通的版本里，这一步往往比再跑一轮峰值吞吐更能解释实验结果。

---

### 源码与参考资料

- NVIDIA [OCUDU–Aerial 说明](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/README.md)、[版本与已知限制](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/CHANGELOG.md)、[PHY 能力说明](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/phy_capabilities.md)和[子模块定义](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/.gitmodules)。
- NVIDIA [生产与开发服务定义](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/docker/docker-compose.yml)、[Open5GS 基础小区配置](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/configs/gnb_split6.yml)和 [OAI CN5G 覆盖文件](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/ocudu-aerial/docker/docker-compose.oai-cn.yml)。
- NVIDIA [Aerial 26.2.0 启动入口](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/run_l1.sh)、[WNC GH 配置](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/cuphycontroller/config/cuphycontroller_P5G_WNC_GH.yaml)、[WNC DGX 配置](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/cuphycontroller/config/cuphycontroller_P5G_WNC_DGX.yaml)和 [SCF 消息定义](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/4f65f97c1d5f701ce911f7dda8f1b1f3f0c7693c/cuPHY-CP/scfl2adapter/lib/scf_5g_fapi/scf_5g_fapi.h)。
- NVIDIA [Aerial FAPI 支持表](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/cubb/cubb_integration_guide/scf_fapi/standard_support.html)和 [Aerial 版本说明](https://docs.nvidia.com/aerial/cuda-accelerated-ran/latest/release_notes/latest_release.html)。文档路径中的 `latest` 会随发布更新，复现实验以固定提交和对应版本资料为准。
- 3GPP [TS 38.104，ETSI V17.14.0](https://www.etsi.org/deliver/etsi_TS/138100_138199/138104/17.14.00_60/ts_138104v171400p.pdf)，频率栅格与信道带宽可对照第 5.4.2 和 5.3.2 节。
- Docker [Compose 配置展开](https://docs.docker.com/reference/cli/docker/compose/config/)、[多文件合并](https://docs.docker.com/reference/compose-file/merge/)和[构建参数](https://docs.docker.com/reference/cli/docker/compose/build/)。
