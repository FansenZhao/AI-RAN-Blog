# 四部手机、一台 5G 基站，如何追踪没带手机的行人？

**从停车场实测读懂 NVIDIA Aerial ISAC SDK 1.1**

一名行人在停车场里走出一条折线。四部 Google Pixel 8 固定在场地两侧的三脚架上，一台 WNC 4T4R O-RU 朝向场地。行人无需携带无线设备，基站却能根据四部手机发出的 5G 信号，估算他走过的路线。

打开 NVIDIA 发布的 [Run 004 跟踪演示](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/docs/scene_b_tracking.webp)，先看下半幅俯视图。红点是无线信号估算的位置，白圈来自视频标注。再看上半幅画面里行人转弯的瞬间，两者能重合多久？什么时候会分开？

这两个问题，正好串起了通感一体化（Integrated Sensing and Communication，ISAC）的两个环节。先从无线信号里发现运动，再把不同角度的观测拼成一条可信的轨迹。

## 1. 同一个人，为什么会有四个“距离”？

在 5G NR 中，基站可以安排终端周期性发送上行探测参考信号（SRS），用来估计无线信道。信号有一部分直接抵达接收天线，还有一部分经地面、建筑和行人反射后抵达。人一走动，经过人体的那条传播路径就会随之改变。

NVIDIA 在两个室外停车场做了九次采集。场景 A 用一部 Samsung S22 和一台 O-RU，收发两端相距约 5.79 米。场景 B 的标记区域长 35.66 米、宽 10.16 米，手机增加到四部，每条长边各放两部，O-RU 放在一条短边外。四部手机共用一个接收端，形成四条双基地链路。

[场景 B 的设备照片与平面图](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq#scene-b-runs-002-to-009)

以场景 B 为例，读距离–多普勒图时，首先要弄清楚距离轴的含义。以直达路径为基准，反射信号多走的路程叫作**超额路径长度**。

> 超额路径长度 = 手机到行人的距离 + 行人到 O-RU 的距离 − 手机到 O-RU 的直达距离

假设行人站在场地中线上，离起点 18 米。按公开坐标和行人模型高度计算，UE 23 和 UE 24 的超额路径长度都是 1.52 米。行人横向朝 UE 23 一侧走 3 米，UE 23 的数值降到 0.24 米，UE 24 的数值却升到 3.72 米。**同一个动作，在两条链路上产生了方向相反的变化。**

从几何上看，固定一条链路的路径总长，目标可能落在以发射端和接收端为焦点的椭球面上。给定目标高度，候选位置就落在一条椭圆上。多部手机放在不同方位，会给出不同的椭圆。再结合路径长度的变化率和前几帧的运动趋势，就能逐步缩小位置范围。

这也解释了为什么手机的摆放很重要。若几部手机挤在同一个角落，增加的观测往往很相似。把它们分散到场地两侧，更有机会从另一条链路上看清某个方向的运动。

## 2. 基站怎样从 SRS 里提取运动？

[Aerial ISAC SDK](https://github.com/NVIDIA/aerial-isac-sdk) 是 NVIDIA Aerial Sense 平台的一部分。它把感知处理接到基站的分布式单元（DU）。在官方空口示例中，OpenAirInterface（OAI）调度各个终端发送 SRS，Aerial L1 通过 E3 Agent 向感知应用提供原始 SRS I/Q 样本。

拿到样本之后，可以把处理过程拆成四步。

1. **分清每部手机的信号。** 用各自已知的 SRS 导频做最小二乘信道估计。连续收集多次结果，得到按时间、接收天线和子载波排列的复数信道数据。
2. **消除容易被误判为运动的变化。** 定时提前量调整、频偏和跨时隙相位跳变都会影响观测。先补偿这些误差，再抑制墙面、地面等静态反射形成的杂波。
3. **把多径和运动分开看。** 沿子载波维做 IFFT，分辨各条路径的时延。沿连续 SRS 观测构成的慢时间维做 FFT，分辨多普勒频移。两者合在一起，就得到距离–多普勒图（RD 图）。
4. **从峰值形成轨迹。** 恒虚警率检测（CFAR）根据局部背景挑出候选峰。跟踪器再检查不同链路上的候选峰能否由同一目标解释，并利用连续观测更新位置与速度。

这里有个容易误读的现象。行人沿某条等路径长度的椭圆走时，即使步速很快，这条链路上的多普勒也可能接近零。换个角度观察，运动就可能明显得多。多链路融合既有助于定位，也能弥补单个观察方向的不足。

## 3. 两个实时应用，分别能看到什么？

仓库提供了两个实时感知应用（dApp）。两者都能从 E3 订阅数据，并通过浏览器显示处理结果。

| 应用 | 处理对象 | 主要输出 | 适合先验证的问题 |
|---|---|---|---|
| [isac-dapp-001](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/dapps/isac-dapp-001) | 选定的一部 UE | 各接收天线的 RD 图和功率时延谱（PDP） | 人走动时，哪些峰会随之变化？ |
| [isac-dapp-002](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/dapps/isac-dapp-002) | 同一小区内的多部 UE | 各链路的 RD 图、检测点及融合轨迹 | 多条链路能否持续跟住同一个人？ |

从 001 切换到 002，有一项工作比启动容器更关键。需要实测每部手机和 O-RU 的三维坐标，并将空口临时标识 RNTI 与对应终端的 IMSI 关联起来。手机重新接入时，RNTI 可能变化。缺少有效映射的链路仍能显示图和检测点，却无法参与场地坐标系里的轨迹融合。

如果想替换算法，可以从 [sensing 算法库](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/src/aerial_isac/sensing) 入手。要比较完整的检测和跟踪结果，则可以用 [pipeline](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/src/aerial_isac/pipeline) 和命令行工具 `aerial-isac`。库里还提供波达方向估计算法，当前示例跟踪器使用路径长度及其变化率即可工作。

## 4. 公开实测的 0.87 米，该怎么读？

回到开头那条折线。NVIDIA 公布了两种估计器在相同数据上的结果。扩展卡尔曼滤波器（EKF）随观测递推更新，滑动窗口估计器则利用后续观测修正较早的状态。官方示例将窗口法的报告时间向后推迟了 3 秒。

| 场景 B 实测片段 | 窗口法跟踪覆盖率 | EKF 跟踪覆盖率 | 窗口法水平 RMSE | EKF 水平 RMSE |
|---|---:|---:|---:|---:|
| 002 · 单人走跑 | 97.6% | 99.5% | 0.85 米 | 0.90 米 |
| 003 · 双人步行 | 87.8% | 72.2% | 0.98 米 | 1.15 米 |
| 004 · 单人折线行走 | 100% | 98.1% | 0.87 米 | 0.92 米 |
| 005 · 车辆往返 | 97.7% | 75.9% | 1.00 米 | 1.10 米 |

数据来自 [NVIDIA 公布的空口数据离线评测](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/examples/ota#results)。跟踪覆盖率统计有多少目标帧在目标位置 3 米内存在一条已报告轨迹。水平均方根误差（RMSE）只统计匹配成功的轨迹。

单看误差，双人步行比单人折线行走只多了 0.11 米。但用同一个窗口法比较，平均每帧的虚假轨迹数从 0.008 增加到 0.224。对于需要统计人数的应用，多报一个人可能比把位置估偏几十厘米更麻烦。

还有一层限制。场景 B 的参考轨迹由两路相机投影、融合而来，[数据集说明](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq#scene-b-runs-002-to-009)给出的参考位置精度为数米量级。因此，0.87 米衡量的是这次实验中无线轨迹与视频参考轨迹的吻合程度。要验证绝对定位精度，还需要误差更小、时间同步可靠的独立测量系统。

## 5. AI 在哪一步发挥作用？

人在停车场里走得很慢时，反射能量容易靠近零多普勒区域。这里也聚集着大量静态背景。传统滤波器压制得越强，就越容易把慢速目标一起削弱。

SDK 1.1 随附的 [NeuralMTI](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/src/aerial_isac/pipeline/neural_mti) 尝试解决这个问题。传统算法先用奇异值分解（SVD）去除最强的一个杂波分量，NeuralMTI 再利用多帧对齐的 RD 图，通过带窗口注意力机制的 U-Net 清除残余杂波，尽量保留运动目标。

[NVIDIA 技术博客](https://developer.nvidia.com/blog/nvidia-aerial-sense-unlocking-high-fidelity-sensing-in-cellular-networks/)报告，仿真中检测准确率平均相对提升 41.2%，误检数减少 60.7%。[版本说明](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/CHANGELOG.md)也明确了适用范围。早期版本 v0.1.0 使用单一仿真场景中的金属球目标训练，仅接入离线处理流程。上面的停车场实测表不能用来证明这项 AI 增益，两款实时 dApp 也没有集成该模型。

## 6. 在 DGX Spark 或 GH200 上，从哪里开始？

最容易复现的起点是 Run 004。先用公开数据跑出轨迹，再逐步换成自己的信号源。这样每次只引入一组新变量。

**第一步，离线复现。** 在装有 Git、Python 3.12 和 venv 的 Linux 环境中，以下命令只下载 Run 004，并运行检测、窗口法跟踪和绘图。单次采集的原始信号文件可达十几至二十多 GiB，建议预留足够空间。

```bash
git clone https://github.com/NVIDIA/aerial-isac-sdk.git
cd aerial-isac-sdk
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[measured]" huggingface_hub
hf download nvidia/aerial-isac-srs-iq --repo-type dataset \
  --include "data/aerial-isac-srs-iq-004/*" --local-dir ./captures

RUN=./captures/data/aerial-isac-srs-iq-004
aerial-isac capture-info "$RUN/srs_iq.trace"
aerial-isac detect-measured --capture "$RUN/srs_iq.trace" \
  -n "$RUN/network.json" -c examples/ota/detection.json \
  --cpi-slots 128 --snapshot-interval-s 0.32 --no-plot -o run004
aerial-isac track run004/observations.json --network "$RUN/network.json" \
  --config examples/ota/people.json --estimator window \
  --report-score 12 --lag-s 3 --world "$RUN/targets.json" --out-dir run004/window
aerial-isac plot-tracks run004/window/observations.tracks.json \
  --network "$RUN/network.json" --world "$RUN/targets.json" \
  --report-score 12 --lag-s 3
```

最后一条命令生成俯视轨迹和时间序列图。首页演示里的同步视频需要单独处理。若要研究手机位置对跟踪的影响，可以转到 [Sionna RT 示例](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/examples/simulation)，固定行人路线，只改变发射端的位置。

**第二步，回放实时应用。** 用 [E3 Agent Standalone](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/docs/replaying-traces-with-e3agent-standalone.md) 将采集记录或仿真生成的 trace 送给 dApp。没有射频设备时，也能验证从数据订阅到浏览器显示的完整过程。

**第三步，接入真实基站。** 官方验证组合为 Aerial CUDA-Accelerated RAN 26-2.1、Aerial Sample Apps 1.2.1 和 Aerial Testbed 1.2，当前感知支持单小区。公开数据采用 n48、3.62499 GHz、100 MHz 带宽和 30 kHz 子载波间隔。移植到 n78 时，要按实际载频、TDD 时隙结构和每部 UE 的 SRS 周期重新核对参数。

[OAI 空口指南](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/docs/running-ota-with-oai.md)采用 DSUUU，每部 UE 每 2.5 毫秒发送一次 SRS，即每秒 400 次。累积 128 次观测对应约 320 毫秒的相干处理窗口。NVIDIA 给出的单张 RD 图处理时间约为 DGX Spark 2.4 毫秒、GH200 1.6 毫秒。单图耗时、积累信号所需的时间和轨迹报告延迟，分别对应系统的不同环节。

## 7. 第一个值得做的对照实验

把四部手机固定好，让同一个人沿同一条折线走一遍，保存这次采集。随后对同一份数据分别选用同侧两部手机、对侧两部手机和全部四部手机，保持检测参数一致。比较三组结果时，记下目标在哪个转弯处丢失、重新跟上花了多久，以及每帧多出了多少条虚假轨迹。

如果某个拐角每次都会丢人，回到那几秒的 RD 图，看看各条链路上的目标峰是否同时靠近零多普勒。能从一条断开的轨迹，一路查回到手机的位置、行人的运动方向和原始信道观测，这正是这套开源工具对通信工程师最有用的地方。
