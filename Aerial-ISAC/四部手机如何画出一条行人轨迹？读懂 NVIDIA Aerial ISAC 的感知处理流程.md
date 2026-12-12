# 四部手机如何画出一条行人轨迹？读懂 NVIDIA Aerial ISAC 的感知处理流程

停车场里，一名行人沿折线行走。场地两侧固定着四部手机，尽头架着一台 WNC O-RU。手机照常发送 5G 上行探测参考信号（SRS）。即使行人没有携带这些手机，基站仍能从信号的反射中估计他的位置。

在 NVIDIA 公开的 Run 004 实测中，滑动窗口跟踪器的**目标帧跟踪率达到 100%，水平位置均方根误差为 0.87 米**。既然每帧都跟到了，为什么还有接近一米的误差？如果要求系统马上给出当前位置，还能得到同样的结果吗？

![NVIDIA Run 004 实测，上方为同步摄像机画面，下方为无线定位与视频参考位置的俯视对照](https://raw.githubusercontent.com/NVIDIA/aerial-isac-sdk/c8c4f2ceadddccd744165030de7ed379a9ad0db8/docs/scene_b_tracking.webp)

*图 1　[NVIDIA 官方实测动画](https://github.com/NVIDIA/aerial-isac-sdk/tree/c8c4f2ceadddccd744165030de7ed379a9ad0db8)。下方红点表示无线估计位置，白圈表示视频参考位置。*

沿着 [`aerial_isac.pipeline` 源码](https://github.com/NVIDIA/aerial-isac-sdk/tree/main/src/aerial_isac/pipeline)看一遍，就能理解这两个数字从何而来。整套处理流程的关键分界线是一个文件，叫 `observations.json`。文件生成之前，算法在每条无线链路上寻找回波。文件生成之后，算法才开始推断哪些回波属于同一个人，以及这个人正往哪里走。

## 1. 四根天线和四部手机，各自贡献了什么？

Run 004 来自 [NVIDIA Aerial ISAC SRS I/Q 数据集](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq)的 Scene B。四部 Google Pixel 8 分布在约 35.66 米 × 10.16 米的标记区域两侧，共用一台 WNC 4T4R O-RU。基站运行在 GH200 上，Aerial 负责 L1，OpenAirInterface 负责 L2/L3。整段采集约 130.9 秒。

这里有两个“四”，对定位的作用很不一样。

- **四根接收天线**同时接收同一部手机的 SRS。程序分别计算每根天线的距离–多普勒图，再将对应网格的功率相加，得到这部手机对应的一张检测图。
- **四部发射手机**位于不同位置。每部手机与 O-RU 构成一条双基地链路。同一个人站在场地中央，四条反射路径的长度通常各不相同。

将第 $i$ 部手机的位置记为 $s_i$，接收机位置记为 $r$，行人位置记为 $p$。经行人反射的几何路径长度为

$$
L_i(p)=\lVert p-s_i\rVert+\lVert p-r\rVert
$$

在固定高度的平面上，满足一个路径长度的点通常构成一条椭圆。单条链路可以说“人可能在这条椭圆上”。当多条链路从不同方向观察同一个人，几组约束就能把位置缩小到一片区域。跟踪器还会利用路径长度的变化率，检查这个位置是否符合前后时刻的运动。

这也解释了为什么示例没有调用 MUSIC 测角，仍然能画出俯视轨迹。当前多基地跟踪器使用路径长度及其变化率。由于各节点高度相近，垂直方向的几何约束较弱，跟踪器还会引入高度先验。

## 2. 从 I/Q 到轨迹，中间经过哪些模块？

`aerial_isac.sensing` 提供信号处理、几何计算和数据关联等基础算法。`aerial_isac.pipeline` 负责把这些算法组合成可重复运行的实验，规定每一步接收什么数据、输出什么结果。命令行工具 `aerial-isac` 就是这套流程的入口。

```mermaid
flowchart TD
    A["实测 SRS I/Q"] --> B["按 UE 解扩、校正并组帧"]
    C["Sionna RT 场景"] --> D["根据传播路径生成信道"]
    B --> E["逐链路生成距离–多普勒图"]
    D --> E
    E --> F["CFAR 检测与峰值细化"]
    F --> G["observations.json"]
    G --> H["跨链路关联与状态估计"]
    I["network.json 节点坐标"] --> H
    G --> J["评估单链路检测"]
    H --> K["observations.tracks.json"]
    K --> L["评估轨迹与绘图"]
    M["参考轨迹"] --> J
    M --> L
```

*图 2　离线处理中的数据流。实测与仿真共用检测和跟踪接口。实测回放时，视频参考轨迹用于评估，无线跟踪器可以独立运行。*

### 2.1 先把实测信号整理成可比较的信道样本

[`capture.py`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/capture.py) 定义采集数据的读取接口。[`e3_trace.py`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/e3_trace.py) 负责 E3 记录格式。处理实测文件时，记得把 `ue_map.csv` 和 `srs_iq.trace` 放在同一目录。前者记录临时无线标识 RNTI 在各时间段对应哪部 UE，程序据此将无线记录与 `network.json` 中的节点关联起来。

接下来，[`measured_cpi.py`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/measured_cpi.py) 按 UE 整理信道估计，处理定时提前量、共用梳状资源的信号分离以及相位校正。否则，即使反射物完全静止，收发振荡器的漂移也可能在多普勒轴上拉出一片能量。

Run 004 的载频为 3.62499 GHz，带宽 100 MHz，子载波间隔 30 kHz。慢时间采样率由 **SRS 实际发送周期**决定。这里每部手机每 2.5 ms 发一次 SRS，即每秒 400 次。

| 时间参数 | 官方实测示例 | 对处理结果的影响 |
| --- | ---: | --- |
| 单个相干处理区间（CPI） | 128 条 SRS 记录 | 每张图积累约 0.32 秒信号 |
| 相邻快照起点间隔 | 0.32 秒 | 正常连续采样时相邻窗口恰好衔接 |
| 单链路快照更新率 | 3.125 Hz | 四条链路各自按这一节奏产生观测 |

检测文件以窗口首样本记录时间，跟踪器把该次测量放在 CPI 中点。两种时间相差约 0.16 秒。假设行人以 1.5 米/秒行走，拿窗口起点的相机位置直接对比中点的无线位置，仅时间差就对应约 24 厘米的位移。

### 2.2 在每条链路上找峰，暂时不分配目标身份

[`detection.py`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/detection.py) 先沿频率维做 IFFT 得到时延信息，再沿慢时间维做 FFT 得到多普勒信息。`combine_antennas()` 对接收天线的功率求和。随后，恒虚警率检测器（CFAR）根据附近网格的背景功率判断峰值是否足够突出，再将相邻的超门限网格分组，细化峰值位置。

这一步最容易误解的是“一个亮点代表一个人”。一辆车可以在多条传播路径上形成多个峰，两个人也可能在某一条链路上落入同一个分辨单元。程序因此把结果保留为一组匿名观测 `ObservationSet`，让后面的跟踪器结合其他链路和历史状态判断。

实测示例的 [`detection.json`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/ota/detection.json) 还设置了三项值得留意的参数。

| 配置项 | 数值 | 含义 |
| --- | ---: | --- |
| `clutter_band_hz` | 0.78 | 抑制零多普勒附近 ±0.78 Hz 的静态杂波 |
| `static_spatial_null_rank` | 1 | 压制一个主要的静态空间分量 |
| `cfar.pfa` | 1e−10 | 设定噪声模型下单个检测单元的虚警概率 |

如果行人沿某条链路的等距离椭圆切向运动，路径长度可能几乎不变。即使他走得很快，这条链路的多普勒也可能落进杂波抑制带。换个方向观察，同一人的多普勒就可能明显偏离零点。**多链路既提供定位所需的几何约束，也能减少单一视角下的漏检。**

## 3. 读懂 observations.json，先弄清距离和速度的定义

[`detection_results.py`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/detection_results.py) 将检测结果按 `links → snapshots → observations` 组织。本文版本的格式标识为 `aerial-isac-detection-results/4`。先找链路，再找时间窗口，最后才是该窗口内的候选回波。

| 字段 | 物理含义 | 常见误读 |
| --- | --- | --- |
| `link_id` | 发射机与接收机组成的链路 | 当成行人的身份编号 |
| `time_s` | 实测快照首样本相对采集起点的秒数 | 当成窗口中心时刻 |
| `los_range_m` | 在该快照测量坐标下估计的直达径位置 | 当成现场测量的收发间距 |
| `range_m` | 双基地路径长度测量值，实测时可能带同步偏置 | 当成行人到基站的单程距离 |
| `velocity_mps` | 路径长度变化率，路径变长为正 | 当成行人的地面速度 |
| `snr` | 峰值功率与局部背景估计之比，采用线性值 | 直接读成 dB |

举一个简化的数值例子。假设现场测得手机与 O-RU 相距 11 米，但直达径出现在 15 米处，那么这条链路的偏置估计为 +4 米。某个候选峰的 `range_m` 为 43 米，去掉偏置后得到约 39 米。跟踪器要找的是**手机到行人、再到 O-RU 两段距离之和约为 39 米**的位置。

实际代码会在同步状态稳定的一段时间内合并多个偏置估计。重新同步造成偏置跳变时，再按时间段分别估计。用一条链路的偏置去修正其他三条链路，会让原本应该相交的几组几何约束错开。

如果你已经看过 SDK 的双基地 RD 图，还要留意纵轴。有些图采用 $f_D\lambda/2$ 表示等效速度。按当前接口的符号约定，它等于 `velocity_mps` 的负二分之一。比如路径每秒增长 6 米，检测文件记作 +6 m/s，这类图上显示的是 −3 m/s。

## 4. 跟踪器怎样把四组回波关联成一个人？

[`tracking.py`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/tracking.py) 把位置和速度写成六维状态 $[x,y,z,v_x,v_y,v_z]$。已有轨迹到达下一帧时，跟踪器先按运动模型预测位置，再根据各条链路的收发坐标，反推出应该看到的路径长度和变化率。

随后，它按以下顺序处理观测。

1. **筛选候选点**。根据预测误差与测量不确定度，利用卡方门限排除不合理的回波。
2. **分配观测**。在每条链路内做全局最近邻分配，避免同一个回波被两条轨迹重复使用。
3. **建立新轨迹**。将当前帧中尚未分配的观测汇总，在监视区域内寻找多条链路共同支持的位置。
4. **维护身份**。多次得到支持后确认轨迹。短暂丢失时用预测维持，持续丢失或不确定度过大时结束轨迹。

这里有一个直接影响实验布置的参数。官方行人配置 [`people.json`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/ota/people.json) 将 `birth_min_links` 设为 **4**。如果把四部手机减到两部，只修改网络坐标，跟踪器仍会等待四条链路共同支持新轨迹。此时就可能出现“每张 RD 图都有峰，俯视图上却没有人”的现象。

四条链路是这份配置的起轨条件。减少链路后，还要重新评估几何歧义和虚假轨迹，不能只降低门限就沿用原有性能结论。

## 5. 回到开头，100% 跟踪率和 0.87 米误差如何同时成立？

NVIDIA 在同一份检测结果上比较了两种位置估计方法。扩展卡尔曼滤波器（EKF）随新观测递推更新。[滑动窗口估计器](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/window_tracking.py) 用因子图重新求解最近一段轨迹，还能利用后续观测修正窗口内较早的关联。

下表摘自 [Scene B 官方实测结果](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/ota/README.md#results)。窗口法使用 `--report-score 12 --lag-s 3`，EKF 使用 `--report-score 8`，不额外设置报告滞后。

| 实测场景 | 估计器 | 目标帧跟踪率 | 每帧虚假轨迹数 | 水平 RMSE |
| --- | --- | ---: | ---: | ---: |
| Run 004，单人折线行走 | 滑动窗口 | 100.0% | 0.008 | 0.87 m |
| Run 004，单人折线行走 | EKF | 98.1% | 0.008 | 0.92 m |
| Run 003，两人行走 | 滑动窗口 | 87.8% | 0.224 | 0.98 m |
| Run 003，两人行走 | EKF | 72.2% | 0.300 | 1.15 m |

[评估代码](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/evaluation.py)在每个有目标的评估帧中，将估计位置与参考位置做一对一匹配，水平匹配门限为 3 米。只要每个目标帧都有匹配结果，跟踪率就是 100%。再把成功匹配的位置误差做均方根统计，就得到 0.87 米。多报出来的轨迹另计，所以全程跟到目标也可能同时出现虚假轨迹。

**对实时应用更重要的是 3 秒报告滞后。** 这意味着窗口法在评价某个时刻的位置时，允许利用随后最多 3 秒的数据修正结果。这 3 秒属于算法允许等待的观测时间，与 GPU 执行一次计算花多久是两个指标。

同一组数据也说明了为什么不能只看 RMSE。窗口法从单人场景换到双人场景，水平 RMSE 只增加 0.11 米，但目标帧跟踪率下降了 12.2 个百分点。只统计成功匹配的帧，会漏掉系统没跟上的那些时刻。

## 6. 复现 Run 004，一次检测、两次跟踪

以下步骤在同一个 Bash 终端中执行。实测数据处理使用 `measured` 依赖，无需安装 Sionna RT。下载部分只取本实验需要的四个文件，原始 I/Q 体积较大，建议预留数十 GB 空间。

### 6.1 安装 SDK，检查采集记录

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVIDIA/aerial-isac-sdk.git
cd aerial-isac-sdk
GIT_LFS_SKIP_SMUDGE=1 git checkout c8c4f2ceadddccd744165030de7ed379a9ad0db8

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[measured]" huggingface_hub

DATA="$HOME/aerial-isac-srs-iq"
SUB="data/aerial-isac-srs-iq-004"
RUN="$DATA/$SUB"
CFG="examples/ota"

hf download nvidia/aerial-isac-srs-iq --repo-type dataset \
  "$SUB/srs_iq.trace" "$SUB/ue_map.csv" \
  "$SUB/network.json" "$SUB/targets.json" \
  --local-dir "$DATA"

aerial-isac capture-info "$RUN/srs_iq.trace"
```

先查看四部 UE 的记录范围和采样间断。遇到调度空缺或丢失记录时，检测程序会跳过不满足均匀采样要求的窗口。

### 6.2 运行逐链路检测

```bash
aerial-isac detect-measured \
  --capture "$RUN/srs_iq.trace" \
  --network "$RUN/network.json" \
  --config "$CFG/detection.json" \
  --cpi-slots 128 --snapshot-interval-s 0.32 \
  --no-plot -o run004

aerial-isac score \
  --observations run004/observations.json \
  --network "$RUN/network.json" \
  --world "$RUN/targets.json"
```

`score` 在链路的距离和速度坐标上评价检测结果。若省略参考场景，评分程序按空场处理，会将所有观测计为虚警。对有行人的 Run 004，评分时应同时提供 `--world` 和 `--network`。

### 6.3 复用同一批观测，对比两种跟踪器

```bash
aerial-isac track run004/observations.json \
  --network "$RUN/network.json" --config "$CFG/people.json" \
  --estimator ekf --report-score 8 \
  --world "$RUN/targets.json" --out-dir run004/ekf

aerial-isac track run004/observations.json \
  --network "$RUN/network.json" --config "$CFG/people.json" \
  --estimator window --report-score 12 --lag-s 3 \
  --world "$RUN/targets.json" --out-dir run004/window

aerial-isac plot-tracks run004/window/observations.tracks.json \
  --network "$RUN/network.json" --world "$RUN/targets.json" \
  --report-score 12 --lag-s 3
```

两个输出目录各有一份 `observations.tracks.json`，记录轨迹身份、关联到的观测和状态历史。绘图命令输出俯视图与测量时间序列。它不会自动生成文章开头那种带实景视频的合成动画。

如果只改跟踪参数，可以反复读取同一份 `observations.json`。如果改了 CPI、杂波抑制或 CFAR 参数，就需要重新执行检测。把实验按这个边界拆开，才能判断性能变化来自回波检测，还是来自轨迹关联。

## 7. 从离线实验走向实时 dApp

`pipeline` 还有几条入口，适合在复现 Run 004 后继续验证。

| 想验证的问题 | 入口 | 需要关注的结果 |
| --- | --- | --- |
| 移动 UE 布置后，定位几何会如何变化？ | [`detect-simulated`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/simulation/README.md) | 在 Sionna RT 中固定目标轨迹，改变节点坐标后比较跟踪结果 |
| 某些位置为何总有重复回波？ | [`build-clutter-map`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/clutter_map.py) | 用同一布置的空场记录估计背景，再观察虚假轨迹变化 |
| 神经网络能否保留更多慢速目标？ | [`neural-mti`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/neural_mti/README.md) | 比较同等虚警条件下的检出率，注意早期版本仅使用仿真数据训练 |
| 检测器能否赶上下一个窗口？ | [`detect-realtime`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/realtime_detection.py) | 逐条输入采集数据，比较每个 CPI 的处理时长与快照间隔 |
| 怎样把仿真信道交给 dApp 回放？ | [`generate-trace`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/docs/generating-traces.md) | 生成 E3 格式的 `.trace`，核对回放配置与信道参数 |

要接入真实基站，可以按所需输出选择 dApp。[isac-dApp-001](https://github.com/NVIDIA/aerial-isac-sdk/tree/c8c4f2ceadddccd744165030de7ed379a9ad0db8/dapps/isac-dapp-001) 适合先检查单个 UE 的距离–多普勒图和功率时延谱。[isac-dApp-002](https://github.com/NVIDIA/aerial-isac-sdk/tree/c8c4f2ceadddccd744165030de7ed379a9ad0db8/dapps/isac-dapp-002) 则在 DU 侧处理小区内多条 UE 链路，实时检测并发布跟踪结果。

有两点会直接影响从离线结果到现场演示的判断。首先，`detect-realtime` 预先把选定区间的数据读入内存，主要测量逐时隙检测的耗时。它不包含现场从空口采集、E3 传输到最终显示的完整延迟。其次，[`LiveTracker`](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/live_tracking.py) 只能使用已经到达的观测估计距离偏置，离线跟踪则可以利用整个稳定时间段。

若要在自己的 Aerial 平台上验证实时效果，建议先复现单链路的回波，再核对四条链路各自的直达径偏置，最后用相同的报告滞后比较轨迹。这样，即使现场出现“图上有峰，地图上没有人”，也能沿着 `observations.json` 找到应该先检查的环节。

---

**源码与数据**

本文依据 [NVIDIA Aerial ISAC SDK 源码版本 c8c4f2ce](https://github.com/NVIDIA/aerial-isac-sdk/tree/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline)、[处理流程说明](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/docs/overview.md)、[Scene B 复现实验](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/ota/README.md)及 [NVIDIA 实测数据集](https://huggingface.co/datasets/nvidia/aerial-isac-srs-iq)撰写。文中跟踪指标来自 NVIDIA 发布的实测结果，未在本地重跑完整采集。图 1 引用仓库原始动画，需联网加载。
