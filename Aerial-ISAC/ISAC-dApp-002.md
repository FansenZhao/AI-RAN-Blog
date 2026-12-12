# 四部手机都没动，5G 基站怎么画出行人的轨迹？

**从四张距离–多普勒图读懂 NVIDIA Aerial ISAC dApp 002**

停车场里，一名行人沿着折线往前走。四部 Google Pixel 8 固定在道路两侧，一台 WNC 4T4R O-RU 架在道路尽头。行人没有携带无线设备，基站却能估算他在哪里转弯、又朝哪个方向走去。

打开 NVIDIA 的 [Run 004 实测演示](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/docs/scene_b_tracking.webp)，留意画面下方的红点和白圈。红点来自无线信号，白圈来自同步视频。两者偶尔分开，又重新靠拢。摄像机在这里提供了独立的比较依据，跟踪器只靠无线观测就能生成红点。

[上一篇介绍的 dApp 001](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/dapps/isac-dapp-001) 可以选中一部手机，观察运动目标留下的回波。到了 [dApp 002](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/dapps/isac-dapp-002)，有一个新问题。**四条链路给出的距离和速度并不一致，基站怎么知道这些回波来自同一个人？**

![NVIDIA Aerial ISAC dApp 002 官方界面，左侧为四条 UE 链路的距离–多普勒图，右侧为场地与目标轨迹](https://raw.githubusercontent.com/NVIDIA/aerial-isac-sdk/main/dapps/isac-dapp-002/visualizer/isac-dapp-002-visualizer.png)

*图 1　左边四张图分别来自 UE 22、23、24、25。右边的三角形代表固定手机，白色方块代表 O-RU，圆点和折线表示目标及其运动历史。[原图](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-002/visualizer/isac-dapp-002-visualizer.png) © 2026 NVIDIA，按 [Apache 2.0](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/LICENSE) 许可使用。*

## 1. 四部手机怎样摆放？

NVIDIA 在室外停车场划出了一块长 35.66 米、宽 10.16 米的区域。两条长边外各放两部手机，O-RU 位于一条短边外，沿场地长轴接收信号。四部手机都接入同一个 5G 小区。

按 [Scene B 公开数据集](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq#scene-b-runs-002-to-009)的坐标定义，以场地一角为原点，沿长边朝 O-RU 的方向为 x 轴，沿短边为 y 轴，高度为 z 轴。

| 设备 | x（米） | y（米） | z（米） |
|---|---:|---:|---:|
| UE 22 | 30.17 | 12.24 | 1.39 |
| UE 23 | 8.23 | 12.24 | 1.39 |
| UE 24 | 8.23 | −2.08 | 1.39 |
| UE 25 | 30.17 | −2.08 | 1.39 |
| WNC O-RU | 38.37 | 5.08 | 1.21 |

实验采用 n48 频段，中心频率 3.62499 GHz，带宽 100 MHz，子载波间隔 30 kHz。每部手机每 2.5 毫秒发送一次上行探测参考信号（SRS）。O-RU 接收到的信号里，既有手机直接发来的分量，也有经过行人、汽车和建筑物反射的分量。

一部手机与 O-RU 构成一条收发分离的双基地链路。四部手机共用一个接收端，就形成了四条观察方向不同的链路。这种部署称为**多基地感知**。手机提供已知位置的信号源，行人是改变传播路径的反射目标。

## 2. 同一个人，怎么会同时靠近和远离？

假设行人站在场地中心线附近的 (18.00, 5.08) 米处，以 1.5 m/s 的速度沿 y 轴正方向横穿场地。他正走向 UE 22 和 UE 23 所在的一侧，背后是 UE 24 和 UE 25。

对于任意一部手机，经行人反射的信号要走两段路。

> 反射路径总长 L = 手机到行人的距离 + 行人到 O-RU 的距离

在这一瞬间，行人的运动方向与他到 O-RU 的连线垂直，因此第二段距离的瞬时变化率为零。四条链路的差异全部来自第一段。

按上表的设备坐标和 0.875 米的行人反射点高度计算，可以得到下面这组结果。

| 链路 | 反射路径总长 | 路径变化率 | 默认界面等效速度 |
|---|---:|---:|---:|
| UE 22 → 行人 → O-RU | 34.50 m | −0.76 m/s | +0.38 m/s |
| UE 23 → 行人 → O-RU | 32.50 m | −0.89 m/s | +0.44 m/s |
| UE 24 → 行人 → O-RU | 32.50 m | +0.89 m/s | −0.44 m/s |
| UE 25 → 行人 → O-RU | 34.50 m | +0.76 m/s | −0.38 m/s |

*表中是按公开坐标构造的几何算例，未从图 1 或 Run 004 的某一帧提取。默认显示模式为 `monostatic`，等效速度等于路径变化率的负二分之一。*

最值得看的是 UE 23 和 UE 24。两条反射路径在这一瞬间一样长，速度读数却一正一负。只看一个时刻的路径长度，分不清行人往哪边走。加上多普勒信息，运动方向就有了约束。

如果直接把四个速度读数求平均，结果恰好为零。行人明明在走，平均值却把运动抵消了。**多基地融合的关键，是保留每条观测对应的收发位置，寻找一个能够同时解释四组读数的位置和速度。**

## 3. 从原始 SRS I/Q 到一条轨迹

### 3.1 为每部手机单独估计信道

Aerial L1 通过 E3 Agent 提供原始 SRS I/Q 和每部 UE 的导频参数。dApp 002 按各自的 SRS 序列做最小二乘信道估计，把结果写入独立的环形缓冲区。这样，每条链路都保留了连续的信道变化。

[实测回放配置](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/examples/ota/dapp-002-trace-replay.json)中，`slot_rate_hz` 为 400，`cpi_slots` 为 128，`snapshot_interval_s` 为 0.32。每条链路用 128 次观测形成一个相干处理区间（CPI），名义时长为 320 毫秒，每隔 320 毫秒生成一张新图。

由此可以读懂图 1 顶部的 **MAP RATE 13.0 Hz**。按上述配置估算，每部手机每秒生成约 3.125 张图，四部手机合计约 12.5 张。总出图速率与单条轨迹的更新频率要分开看。图中显示的十几毫秒处理延迟，也不包含积累整个观测窗口所需的时间。

### 3.2 从亮斑中挑出候选回波

[Triton 后端](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-002/scripts/isac_srs_model.py)对各链路的观测做定时和相位校正，生成距离–多普勒图，再通过恒虚警率检测（CFAR）从局部背景中找出显著的峰。

这时得到的仍是分散的检测点。一个人可能产生多个峰，环境中的其他运动也会产生回波。把每幅图中最亮的点连起来，很可能把不同目标拼到一起。

### 3.3 用场地几何判断哪些峰属于同一目标

跟踪器利用每条链路的直达径估计路径长度偏差。校正后，固定一条链路的反射路径总长，目标可能位于以手机和 O-RU 为焦点的椭球面上。给定目标高度，候选位置就落在一条椭圆上。

多条链路给出多条椭圆。真实环境里有噪声，这些椭圆通常不会精确交于一点。跟踪器在指定区域内寻找能得到多条链路共同支持的位置，作为新轨迹的起点。

对于已经建立的轨迹，算法先预测目标下一刻的位置和速度，再算出各链路应当看到的路径长度和变化率。跟踪器用卡方门限剔除偏差过大的候选点，用全局最近邻方法完成匹配，最后由扩展卡尔曼滤波器（EKF）更新状态。

这也解释了为什么右侧能画出二维轨迹。当前[实时跟踪流程](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/docs/overview.md)利用多条链路的路径长度、变化率和目标高度先验完成定位，无需先从四根接收天线估出到达角。输出中虽然包含 z 坐标，解读高度时仍要考虑先验约束。

## 4. 为什么四张图都在刷新，右侧却没有轨迹？

能画出距离–多普勒图，说明系统可以处理某部手机的信号。要把这条观测放进场地坐标系，系统还要知道**发射这段信号的手机当时架在哪里**。

回放数据里有两个小文件专门解决这个问题。

| 文件 | 作用 | 缺失或错误时的表现 |
|---|---|---|
| `ue_map.csv` | 按时间段将临时标识 RNTI 对应到终端的 IMSI | 找不到对应终端的链路无法参与跟踪 |
| `network.json` | 记录 O-RU 和各部手机的空间坐标 | 缺少场地文件会关闭跟踪，坐标错误会使几何关系失真 |

例如，UE 23 重新接入后可能获得新的 RNTI。应用需要根据这次接入的有效时间找到对应的 IMSI，再从场地文件中查出它的位置。若把两部手机互换位置，却没有更新场地文件，四张图依然可能正常刷新，跟踪器却在用错误的几何关系解释它们。

排查时还有两个容易漏掉的细节。

- **新建轨迹需要多少条链路？** 官方的 [Scene B 回放配置](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/examples/ota/dapp-002-trace-replay.json) 和[实网示例配置](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-002/config/app_config_live.json)都将 `birth_min_links` 设为 4。若只有三条链路能提供一致的有效检测，按这两份配置就无法建立新轨迹。这个数值是起始条件，不能据此断定已建立的轨迹丢一条链路就会立即消失。
- **场地长边究竟对应哪个轴？** 公开数据集的长边沿 x 轴，[实网示例 site_example.json](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-002/config/site_example.json) 则沿 y 轴。部署到新场地时，手机坐标、O-RU 坐标、起始搜索区 `surveillance_region_xy_m` 和轨迹维持区 `maintenance_region_xy_m` 要使用同一套坐标系。

## 5. 用 Run 004 回放一名行人的折线路线

第一次体验可以先用公开数据。E3 Agent Standalone 按采集时间戳回放记录，dApp 则沿用实时订阅和处理流程。整个实验无需接入实际手机、O-RU 或运行中的基站。

以下命令假设两个 NVIDIA 仓库位于用户主目录，已按[回放指南](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/docs/replaying-traces-with-e3agent-standalone.md)准备好支持 trace 1.2 格式的 [E3 Agent Standalone](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/tree/main/cuPHY-CP/e3agent-standalone)、NVIDIA Docker 运行环境、`jq` 和 Hugging Face 的 `hf` 命令。

**终端一，下载 Run 004 并启动回放。**

```bash
hf download nvidia/aerial-isac-srs-iq --repo-type dataset \
  --include 'data/aerial-isac-srs-iq-004/*' \
  --local-dir "$HOME/aerial-isac-srs-iq"

RUN="$HOME/aerial-isac-srs-iq/data/aerial-isac-srs-iq-004"
cd "$HOME/aerial-cuda-accelerated-ran/cuPHY-CP/e3agent-standalone"
./restart_e3agent_standalone.sh --wait-subscriber -t "$RUN/srs_iq.trace"
```

**终端二，加载场地和终端映射，启动 dApp 002。**

```bash
RUN="$HOME/aerial-isac-srs-iq/data/aerial-isac-srs-iq-004"
cd "$HOME/aerial-isac-sdk/dapps/isac-dapp-002"
./restart_script.sh -a ../../examples/ota/dapp-002-trace-replay.json -r "$RUN"
```

这里的 `-r` 很重要。[启动脚本](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-002/restart_script.sh)会只读挂载采集目录，从中读取 `network.json` 和 `ue_map.csv`。如果只给 Agent 一个信号文件，dApp 就缺少将四条链路放回场地的依据。

在同机浏览器打开 `http://localhost:5001/`，远程访问时换成服务器地址。页面需要浏览器能从 CDN 加载 Plotly。先确认日志显示 4 个 RNTI 已完成映射、4 条链路参与跟踪，再观察右侧轨迹何时出现。新轨迹需要经过确认，初始几帧只有图谱属于正常现象。

## 6. 实测的 0.92 米意味着什么？

NVIDIA [公布了 Scene B 的离线评测结果](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/examples/ota#results)。dApp 002 的实时跟踪使用 EKF，因此下面选取与行人回放配置对应的 EKF 一列。

| 记录 | 实验内容 | 跟踪覆盖率 | 水平 RMSE | 平均每帧虚假轨迹数 |
|---|---|---:|---:|---:|
| Run 002 | 单人走路和跑步 | 99.5% | 0.90 米 | 0.003 |
| Run 003 | 两人步行 | 72.2% | 1.15 米 | 0.300 |
| Run 004 | 单人折线行走 | 98.1% | 0.92 米 | 0.008 |

跟踪覆盖率统计的是目标帧中有多少比例能在参考位置 3 米内找到一条已报告轨迹。水平均方根误差（RMSE）只统计成功匹配的轨迹。两项指标要放在一起看。

从单人折线走到双人步行，水平 RMSE 增加了 0.23 米，跟踪覆盖率却下降了 25.9 个百分点。对需要连续统计人数的应用，漏跟和重复报告可能比这 23 厘米更值得优先排查。

另外，Run 004 常见的 **0.87 米**来自另一种离线滑动窗口估计器，示例报告滞后 3 秒。实时 EKF 对应的是表中的 **0.92 米**。这两组数值均以视频融合轨迹为参照，[数据集说明](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq#scene-b-runs-002-to-009)也指出参考位置自身存在数米量级的不确定性。因此，这些结果适合在相同数据上比较算法，不能当作现场绝对定位精度的承诺。

## 7. 从停车场回放走向自己的 n78 实验网

在 DGX Spark 或 GH200 上接入已有的 Aerial L1、OAI L2 和 WNC O-RU，可以先用 dApp 001 验证一条链路，再切换到 002。转到真实空口后，优先核对三件事。

1. **核对采样节奏。** 按实际载频、子载波间隔和每部 UE 的 SRS 周期填写 `carrier_hz`、`scs_hz` 和 `slot_rate_hz`。若 SRS 周期由 2.5 毫秒改成 5 毫秒，128 次观测就需要 640 毫秒，需重新评估窗口长度和更新间隔。
2. **测量场地。** 记录每部手机和 O-RU 的三维位置，更新跟踪区域。实网示例可通过 `./restart_script.sh -c e3_config_live.json` 启动。官方自动映射工具在使用测试 SIM 的 OAI 环境中验证过，应在自管测试网并取得参与者同意后使用。先启动映射工具再让终端接入，分享日志前移除终端标识。
3. **区分信号图和轨迹消息。** 默认 ZeroMQ 端口为 `5559`。每张 RD 图由 JSON 元数据和二维 float32 功率矩阵组成，轨迹则用独立的单段 JSON 消息发布。要接入自己的可视化平台，可读取 `track_frames` 中的轨迹 ID、`position_m`、`velocity_mps` 和 `position_std_m`。这里的坐标属于场地文件定义的局部坐标系。

如果只做一次对照实验，建议把四部手机固定好，让一名行人沿场地中线走到一半，再直角转弯，横穿场地。回放时，先遮住右侧平面图，仅看四张 RD 图，试着判断转弯发生在哪一秒、行人转向哪一侧。再对照融合轨迹和同步视频，检查自己的判断。

你会发现，最有用的线索往往就是那几秒里四张图的分歧。一部分链路的回波靠近零多普勒，另一部分链路的速度开始变号。只要知道每部手机放在哪里，这些看似矛盾的变化，就能共同说明一个人如何转过了弯。

---

**延伸阅读**　[ISAC dApp 002 使用说明](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/dapps/isac-dapp-002/README.md) · [多基地跟踪源码](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/src/aerial_isac/pipeline/tracking.py) · [OAI 空口部署指南](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/docs/running-ota-with-oai.md) · [NVIDIA 公开 SRS I/Q 数据集](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq)
