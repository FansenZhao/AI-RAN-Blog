# 人还在走，为什么 5G 基站测到的速度却是零？

**用一部手机和一台 O-RU，读懂 NVIDIA Aerial ISAC dApp 001**

手机固定在支架上，基站天线也纹丝不动。一个人从它们前方走过，屏幕上却出现了一个移动的亮斑。如果他保持步速，转身横穿场地，亮斑还可能滑向零速度附近，甚至从检测框里消失。

这时，是人停下了，还是基站暂时“看不见”他的运动？

[NVIDIA Aerial ISAC dApp 001](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/dapps/isac-dapp-001) 提供了一种观察这个现象的办法。它从 5G 基站获取一部终端发出的上行探测参考信号（SRS），将接收信号中的多径和运动信息实时画出来。手机负责发射，基站负责接收，走过场地的人无需携带任何设备。

![NVIDIA ISAC dApp 001 实时面板，左侧为距离–多普勒图和功率时延谱，中间为历史曲线，右侧为目标读数](https://raw.githubusercontent.com/NVIDIA/aerial-isac-sdk/main/dapps/isac-dapp-001/visualizer/isac-dapp-001-visualizer.png)

*图 1　NVIDIA 官方示例界面。左上角的方框选中了一个回波峰，右侧显示 9.2 m 和 3.90 m/s。图片来自 [NVIDIA 官方仓库](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-001/visualizer/isac-dapp-001-visualizer.png)，© 2026 NVIDIA，按 [Apache 2.0](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/LICENSE) 许可使用。*

先记下这两个读数。读完这篇文章，再回头看这张图，就会明白为什么仅凭它们还不能断言“有人在基站前方 9.2 米处，以每秒 3.90 米的速度奔跑”。

## 1. 把手机和基站摆在同一侧

先看 NVIDIA 公开的 [Scene A，Run 001](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq#scene-a-run-001)。研究人员在室外停车场划出一块宽 5.79 米、纵深 25 米的区域。站在场地近端向后退 7.43 米，左边架设一部 Samsung Galaxy S22，右边架设一台 WNC 4T4R O-RU。两台设备并排位于测试区外，横向间隔约 5.79 米。

| 实验项目 | Run 001 公开记录 |
|---|---|
| 发射端 | 一部商用 Samsung S22，高 1.50 米 |
| 接收端 | WNC 4T4R O-RU，2 × 2 面板天线，高 1.43 米 |
| 无线配置 | n48，中心频率 3.62499 GHz，带宽 100 MHz，子载波间隔 30 kHz |
| 上行探测 | 载波 273 PRB，SRS 覆盖 272 PRB，标称周期 2.5 毫秒 |
| 采集平台 | GH200、Aerial Testbed 1.1、Aerial L1 26-1.2、OAI L2/L3 |
| 采集内容 | 两名行人和一辆车，85 秒，共 33,148 条 SRS 记录 |

这里的“单 UE”指的是**选用一部手机作为信号源**。这条链路可以同时出现来自多人或车辆的回波。网页一次只跟随一个选中的峰，不能据此把亮斑数量直接当作人数。

## 2. 人在走，为什么速度会读成零？

无线信号可以从手机直接传播到 O-RU，也可以先经人体反射再抵达 O-RU。把后一条路径的两段长度加起来，记为 L。

> L = 手机到行人的距离 + 行人到 O-RU 的距离

在收发两端固定时，多普勒频移取决于 L 变化得有多快。行人向两台设备走来，两段路径同时缩短，界面显示正速度。反向走，两段路径同时变长，读数变成负值。

最有意思的是横穿场地。设行人在中线上，距测试区近端 10 米，向右横走。此刻他离左侧手机越来越远，离右侧 O-RU 越来越近。在对称的俯视几何下，两段路径的瞬时变化恰好抵消。

假设步速始终为 1.5 m/s，忽略高度差，按示例配置的速度换算方式，朝设备走时读数约为 **+1.48 m/s**，横向经过中线时约为 **0 m/s**，背向设备走时约为 **−1.48 m/s**。这是几何计算示例，实际人体的四肢摆动和环境多径还会产生其他回波。

[查看 Scene A 的现场照片与等距离曲线](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq#scene-a-run-001)

这就回答了开头的问题。人可以一直在走，而这条链路测得的路径变化率一度接近零。如果可视化程序还设置了最低速度门限，检测标记就可能暂时消失。

**距离读数也要看参考点。** dApp 随附配置采用 `range_mode = monostatic`，把处理后的时延 τ 换算为 cτ/2，其中 c 是光速。这是距离轴的显示约定，物理上的收发设备仍分处两地。单个距离读数对应一组候选位置，无法唯一确定人在平面上的坐标。

做数据对比时还要留意一处细节。Run 001 的 `targets.jsonl` 沿用了早期标注，`range_m` 等于 L 减去收发基线，再减去 4 米的对齐偏移，`velocity_mps` 则以远离为正。把标签直接叠到网页上，距离和方向都可能对不上。应先核对 `metadata.json` 中的 `range_convention`，统一零点、比例和速度正负号。这个 4 米偏移只适用于该记录的标注。

## 3. 同一批信号，为什么要画两张图？

在官方空口方案里，OpenAirInterface（OAI）负责调度手机发送 SRS。Aerial L1 在基站侧提供接收到的原始 SRS I/Q 样本，dApp 通过 E3 接口订阅这些数据。开发者可以把处理过程理解为一条通信信道估计链路，后面接了两条观察信道的分支。

[应用主程序](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-001/isac_app.cpp)接收 E3 数据并调用进程内的 Triton 引擎。[Triton Python 后端](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-001/scripts/isac_rd_model.py)重建已知的 SRS 序列，做最小二乘信道估计，将每根接收天线的结果依次写入滑动窗口。窗口填满后，应用对齐定时，再分别计算两张图。

### 左下角的 PDP 回答“哪些路径带来了能量”

功率时延谱（Power Delay Profile，PDP）把不同传播时延上的能量画成曲线。该分支保留直达波和静态反射，跳过杂波抑制和多普勒 FFT。即便停车场里没有人走动，墙面、地面和停放车辆仍可能留下稳定的峰。

### 左上角的 RD 图回答“哪些路径在变化”

距离–多普勒图（Range–Doppler Map，RD 图）还需要补偿跨时隙相位跳变、压低静态背景。沿子载波方向做逆傅里叶变换，分离传播时延。沿历次 SRS 观测组成的慢时间方向做傅里叶变换，分离多普勒频移。

因此，**同一面墙的回波在 PDP 上很强，在 RD 图上却可能很弱**。现场调试时可以先观察空场，再让一人往返走动。若 PDP 上的主要峰基本稳定，而 RD 图出现随步行方向改变正负号的亮斑，就找到了区分静态背景与运动回波的线索。

这里的 Triton 负责运行信号处理程序。dApp 001 的核心是数字信号处理，生成这两张图无需先训练神经网络。

## 4. 回到截图，读懂 9.2 米和 3.90 米每秒

看图 1 时，建议按下面的顺序读。

1. **先看左上角的亮斑。** 横轴是等效距离，纵轴是由多普勒换算出的速度。方框标记的峰位于 9.2 米、+3.90 m/s 附近，表示这条反射路径正在缩短。单凭这一帧，无法判断反射物是人还是车。
2. **再看中间的两条历史曲线。** 在约 −16 秒附近，距离曲线先上升后下降，速度也从负转正。这两处变化相互印证。只看一帧亮斑，很容易漏掉这个转折。
3. **最后检查天线和门限。** 默认的 Power Sum 视图按功率合并各接收天线。切到 Per Antenna 可以检查亮斑是否只出现在某一路。若能看见亮斑却没有“+”标记，先检查检测门限、最低速度和距离范围。

还有一个对二次开发很重要的区别。图上的“+”和跟踪框由可视化服务根据图谱计算。dApp 通过 ZeroMQ 默认端口 `5559` 发送的是三段消息，依次为元数据、每根天线的 RD 幅度矩阵和 PDP 功率向量。订阅这个端口可以获得图谱，若需要平面坐标或轨迹，还需增加角度或其他链路的观测，也可以采用多部 UE 和支持多链路融合的 [dApp 002](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/dapps/isac-dapp-002)。

## 5. 每 2.5 毫秒收到一次 SRS，多久更新一张图？

打开 [随附的 app_config.json](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-001/config/app_config.json)，三个参数就能解释大部分时间关系。

| 参数 | 配置值 | 对应的物理含义 |
|---|---:|---|
| `slot_rate_hz` | 400 | 选中 UE 每秒提供 400 次 SRS 观测 |
| `window_size` | 40 | 每张图使用 40 次观测，名义窗口为 100 毫秒 |
| `window_stride` | 20 | 每新增 20 次观测更新一次，间隔为 50 毫秒 |

在连续、按原速输入且没有丢失观测的条件下，相邻窗口共用一半数据，稳定后理论上每秒生成 **20 张图**。官方截图另显示 36.6 Hz，截图没有交代这次运行的输入节奏，不能直接用它推断 Run 001 的输出帧率。图中的 Map Latency P50 为 1.32 毫秒，描述的是示例运行中的处理耗时。它与积累数据所需的时间、图谱刷新周期是三个不同指标。

同样的区别也适用于分辨率。示例将 40 次观测补零后做 512 点多普勒 FFT，频率网格间隔为 400 ÷ 512，约 0.78 Hz。但 100 毫秒观测时长对应的未加窗分辨尺度约为 10 Hz，实际还要考虑 Blackman 窗带来的主瓣展宽。

**想让两个速度接近的峰更容易分开，值得先试的是延长观测窗口。** 代价是窗口内的运动状态更容易发生变化。转弯或者加速时，长窗口可能把原本集中的峰拉宽。只增加 FFT 点数，则主要让图上的采样网格更密。

## 6. 首次体验，从 85 秒的真实记录开始

不接手机和 O-RU，也可以用 [E3 Agent Standalone](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/cuPHY-CP/e3agent-standalone) 把 Run 001 按采集时间戳送进 dApp。采集时使用的设备版本与今天读取文件所需的版本要分开看。当前公开 trace 为 1.2 格式，官方回放指南建议使用能读取该格式的 Agent，例如 Aerial CUDA-Accelerated RAN 26-2.1 所带版本。

以下步骤假设两个仓库都放在用户主目录下，已按各自说明准备好 Agent、NVIDIA Docker 运行环境及 `hf` 命令。第一次启动 dApp 时脚本可以构建镜像。仅下载信号文件即可查看图谱。

**终端一，下载 Run 001 并等待 dApp 订阅。**

```bash
RUN="$HOME/aerial-isac-srs-iq/data/aerial-isac-srs-iq-001"
hf download nvidia/aerial-isac-srs-iq --repo-type dataset \
  --include 'data/aerial-isac-srs-iq-001/srs_iq.trace' \
  --local-dir "$HOME/aerial-isac-srs-iq"

cd "$HOME/aerial-cuda-accelerated-ran/cuPHY-CP/e3agent-standalone"
./restart_e3agent_standalone.sh --wait-subscriber -t "$RUN/srs_iq.trace"
```

**终端二，使用实测回放配置启动 dApp。**

```bash
cd "$HOME/aerial-isac-sdk/dapps/isac-dapp-001"
./restart_script.sh -a ../../examples/ota/dapp-001-trace-replay.json
```

在同一台机器上打开 `http://localhost:5001/`。远程浏览器将 `localhost` 换成服务器地址。页面从 CDN 加载 Plotly，浏览器所在的机器需要能够访问该资源。

日志先出现 `WARMUP`，表示应用正在积累观测。看到 `CRUISING` 和窗口填满后，再检查图谱是否持续更新。默认循环回放时，记录首尾的时间跳变会让窗口短暂重新预热。

### 从回放转到 n78 实网，要改哪几处？

- **确认数据来自哪个容器。** [e3_config.json](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-001/config/e3_config.json) 随附的 IPC 目标是 `container:e3agent-standalone`。接入真实基站时，改为实际的 Aerial L1 容器，例如 `container:nv-cubb`，并确认 L1 已启用 E3 Agent 和 SRS I/Q 数据输出。
- **按真实调度填写采样率。** [官方 OAI 示例](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/docs/running-ota-with-oai.md)用 30 kHz 子载波间隔、DSUUU 帧结构，每 5 个 NR 时隙发送一次 SRS。若实验网每 10 个时隙才发一次，同一 UE 的采样率便是 200 Hz，此时 40 次观测要积累约 200 毫秒。将 `slot_rate_hz` 改为 200 时，还要把 `max_slot_gap` 从 5 调到至少 10。否则，[模型的间隔检查](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-001/scripts/isac_rd_model.py)会把正常的 10 时隙间隔当成中断，反复重置缓冲区。
- **对齐载频和导频。** 使用 n78 时，将 `carrier_freq_hz` 改成实际中心频率，并逐项核对 `srs.seq` 的序列 ID、带宽配置、梳状间隔及偏移、循环移位和起始子载波。自动选 UE 仍要求导频参数匹配。

此外，[实测回放配置](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/examples/ota/dapp-001-trace-replay.json)消去两个主要杂波分量，按每帧峰值归一化。随附的实时配置消去一个分量，采用 RSRP 参考。比较两次实验的亮度之前，先统一这两项设置。

## 7. 一个比“看见亮斑”更有用的实验

找一位参与者，先沿场地中线走向设备，再沿原路走回，最后以相近步速从左向右横穿中线。让另一位同事记录三段运动的起止时刻。实验结束后，把距离历史、速度历史和实际动作放在一起对照。

第一段应该看到距离减小、速度为正，第二段方向相反。第三段最值得反复看。横穿中线时，如果检测框丢失，先暂停画面，检查原始 RD 热图中的能量是否靠近零速度，再调整网页的最低速度门限。若热图本身也看不清目标，就用同一份 SRS 记录比较不同的杂波抑制设置。

这样就能把三个问题分开。目标的运动方向是否产生了足够的多普勒？信号处理是否保留了这个回波？网页又是否把它标了出来？

能沿着这三个问题从屏幕回到无线信道，正是 dApp 001 适合作为通感一体化第一项实验的原因。

---

**进一步阅读**　[应用说明与输出格式](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-001/README.md) · [距离与速度轴源码](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/src/aerial_isac/sensing/rangedoppler.py) · [完整回放指南](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/docs/replaying-traces-with-e3agent-standalone.md) · [公开实测数据及标注](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq)
