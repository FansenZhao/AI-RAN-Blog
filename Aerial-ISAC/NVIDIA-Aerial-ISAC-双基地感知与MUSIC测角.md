# 用 5G 上行 SRS 给移动目标测角，MUSIC 为什么没赢过波束形成？

在 NVIDIA Aerial ISAC SDK 的一段仿真中，一个金属球从接收阵列的左前方飞向右前方。起初，常规波束形成和 MUSIC 都能把方位角估到真值附近。到了最后一帧，目标已经转到约 **59°**，两种算法却都指向 **36°** 左右。

更有意思的是，MUSIC 的谱峰看起来明显更尖。为什么换了算法，两个结果却一起偏了二十多度？

沿着 NVIDIA 的 [双基地 DOA 与 MUSIC 示例](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/examples/bistatic_doa_music.ipynb) 走一遍，我们可以从 5G 上行探测参考信号（SRS）中读出距离、多普勒和方向，再用几行三角函数解释这段轨迹中最显眼的偏差。

![NVIDIA 官方轨迹回放，左侧为射线追踪场景，右侧为距离–多普勒图、波束响应和 MUSIC 伪谱](https://raw.githubusercontent.com/NVIDIA/aerial-isac-sdk/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/assets/doa_music_trajectory_animation.gif)

*图 1　NVIDIA 官方[轨迹回放](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/examples/assets/doa_music_trajectory_animation.gif)。留意右侧两张角度图中，估计峰和红色真值标记如何逐渐分开。动画每 10 步取一帧，误差统计使用全部 130 步。*

## 1. 谁在发射，谁在接收，谁是目标？

在这条双基地链路里，地面发射机承担 UE 的角色，发送已知 SRS。架高的无线单元（RU）同时收到直达信号、建筑物反射和移动目标的散射。感知系统要从这些叠加的传播路径中找出金属球的回波。**球体本身无需携带终端。**

NVIDIA 用 Sionna RT 在旧金山三维场景中搭建了这次实验。发射机和接收机都固定，只有目标沿两段直线运动。

| 对象 | 场景坐标（米） | 配置 |
|---|---|---|
| 地面 TX | (227, −108.5, 23.5) | 单根垂直极化半波振子 |
| 接收 RU | (227, −95.5, 33.5) | 2×2 均匀矩形阵列（URA），水平和垂直间距均为半波长 |
| 金属球 | (248, −116, 40) → (240, −100, 40) → (230, −90, 40) | 先以 15 m/s 运动，转向后降至 10 m/s |

收发两端水平相隔 13 m，高差 10 m。球心始终比 RU 高 6.5 m。这个高度差在起点看似不大，等目标接近 RU，就成了影响测角的关键。

示例使用通用天线模型，所有结果均来自射线追踪仿真。若要对照商用硬件，仓库另有一个采用 WNC O-RU 模型的[距离–多普勒示例](https://github.com/NVIDIA/aerial-isac-sdk/blob/main/examples/bistatic_rd_monte_carlo.ipynb)。本文的测角数据不能直接当作某款 4T4R O-RU 的实测指标。

## 2. 同一份 SRS，怎样读出三个物理量？

仿真载频为 3.75 GHz，波长约 7.99 cm。NR 资源网格配置为 273 个 PRB，子载波间隔为 30 kHz。SRS 采用 Comb-2，相邻有效导频相隔 60 kHz，每个时隙在符号索引 13 上提取一次信道估计。

接收机知道每个导频上发了什么。把接收符号与已知序列做最小二乘（LS）解扩，就能得到各天线、各时隙、各导频上的复信道估计。首个分析窗口得到的 CSI 张量形状为 **`[4, 280, 1632]`**。

| 沿哪个维度观察 | 回波留下的特征 | 处理方法 |
|---|---|---|
| 1,632 个 SRS 频点 | 传播时延引起相位随频率变化 | 沿频率轴做 IFFT，找出各条路径的时延 |
| 280 个时隙 | 运动引起相位随时间变化 | 沿慢时间轴做 FFT，估计多普勒频移 |
| 4 个接收阵元 | 同一波前到达各阵元时存在相位差 | 根据阵元坐标构造导向矢量，估计到达方向（DOA） |

实际处理时，代码先用 Gram 矩阵方法去掉一个主导杂波分量，再在频率维加 Hann 窗、慢时间维加 Blackman 窗。经过 8,192 点时延 IFFT 和 512 点多普勒 FFT，得到形状为 `[512, 8192, 4]` 的复数距离–多普勒（R–D）数据立方体。

接下来要保留两份信息。找目标时，把四路幅度平方相加再开方，在合成图上搜索峰值，并用相邻点做抛物线插值。测方向时，回到各通道的复数数据。**如果只保存合成后的热力图，阵元间的相位关系就丢了。**

### 为什么图上读到 28.2 m 和 11.3 m/s？

先看距离。设发射机到目标、目标到接收机两段路径之和为 $L$。同一个 $L$ 对应一组可能的位置，在固定高度的平面上形成椭圆。示例设置了 `range_mode="monostatic"`，因此横轴显示等效距离 $L/2$，收发两端依旧分置。

起点处，经球心计算的总路径约为 57.8 m。SDK 进一步考虑球面反射，将路径修正为约 55.9 m，对应约 27.95 m 的等效距离。算法读出 28.2 m，误差约 0.3 m。若直接把这个数当作 RU 到球心的距离，就会误解定位结果。

速度也需要结合几何关系。示例按球心位置计算两段路径长度之和 $L_c$，速度轴采用

$$
v_{\mathrm{RD}}=-\frac{1}{2}\frac{\mathrm d L_c}{\mathrm dt}.
$$

目标同时靠近收发两端时，总路径缩短，图上速度为正。起点处球体沿轨迹以 15 m/s 运动，投影到这条双基地链路后，图上对应的速度约为 11.3 m/s。两者描述的是同一次运动。

## 3. 波束形成和 MUSIC 各自怎样找方向？

常规波束形成逐个尝试候选方位角。对每个角度，接收机根据阵元位置计算预期相位差，补偿后将四路信号相干叠加。方向匹配时，叠加后的响应就会增强。示例扫描 128 个方位角，在检测到的距离和多普勒位置取出角度切片，再对峰顶插值。

MUSIC（多重信号分类）换了一个问题来问。假设这里有一个主导信号，哪些候选方向与噪声子空间最接近正交？

在这个例子中，源码里的三个细节决定了它如何回答这个问题。

1. 以目标所在的 R–D 单元为中心，沿距离轴和多普勒轴分别向两侧各取 3 格，最多得到 7×7 个四通道复向量。相邻频格可能相关，因此这 49 个样本不能视作 49 次独立观测。
2. 估计 4×4 空间协方差矩阵，做前后向平均和对角加载。默认设定一个信号源，特征分解后留下三个噪声子空间维度。
3. 对 128 个候选方位求导向矢量在噪声子空间上的投影。投影越小，MUSIC 伪谱越高。代码直接取最大值所在的网格点，网格间隔为 2.8125°。

两种方法都要处理阵列的前后模糊。偶极子面板在某些前后对称方向上会产生相同的相位关系，所以图中可能出现两个很强的峰。示例把角度折回前半空间，不能据此认定场景里有两个目标。

| 起点的方位角 | 结果 | 相对真值的偏差 |
|---|---:|---:|
| 场景几何真值 | −44.3° | — |
| 常规波束形成，检测单元 | −41.9° | +2.4° |
| MUSIC，真值单元 | −42.2° | +2.1° |
| MUSIC，检测单元 | −42.2° | +2.1° |

这里特意做了两次 MUSIC。一次直接告诉算法目标应落在哪个 R–D 单元，另一次让它沿用检测器找到的单元。两次都得到 −42.2°，说明在这个起点上，即使给出正确的距离和多普勒单元，剩余角度误差仍然存在。

## 4. 为什么最后一帧的 59° 变成了 36°？

把整段约 32 m 的轨迹跑完，起点那 0.3° 的微小优势就消失了。下面是官方 Notebook 保存的 130 帧方位角误差统计，两个角度序列都没有经过卡尔曼滤波。

| 测角方法 | 绝对误差中位数 | 绝对误差 P90 | 均方根误差（RMSE） |
|---|---:|---:|---:|
| 常规波束形成 | 2.30° | 11.96° | 7.26° |
| MUSIC | 2.37° | 12.22° | 7.39° |

两种方法在多数帧上的表现相近。更值得追问的是，为什么在轨迹末段，两个估计值会一起落到真值下方？

### 四个阵元只有两个水平位置

在 3.75 GHz 下，2×2 面板相邻阵元间距约为 4 cm，对角线长约 5.7 cm。但用于区分水平方向的两列只相距半个波长。默认配置 `DOA_AZIMUTH_ONLY = True` 把搜索限制在水平面内，同一列上下两个阵元在搜索模型中使用相同的相位。垂直阵元可以参与合并，却没有增加水平孔径。

这还带来一个容易忽略的后果。**目标有仰角时，水平相位差同时受方位角和仰角影响。** 设方位角为 $\theta$、仰角为 $\phi$，以阵列正前方为方位零度。对本例的阵列朝向，水平两列间距为 $d$，单条远场来波的水平相位差满足

$$
\Delta\psi=\frac{2\pi d}{\lambda}\cos\phi\,\sin\theta.
$$

一维扫描把仰角固定在 0°，于是要用一个方位角解释全部水平相位差。在前半空间内，匹配到的表观方位角近似为

$$
\hat\theta_{\mathrm{1D}}=\arcsin(\cos\phi\,\sin\theta).
$$

把示例的航点、速度和 20 ms 步长代入，就能独立做一次几何核算。

| 时刻 | 球心相对 RU 的位置（米） | 真实方位角 | 真实仰角 | 一维模型预测的方位角 |
|---|---|---:|---:|---:|
| 起点，0 s | (21.00, −20.50, 6.50) | −44.3° | 12.5° | −43.0° |
| 第 130 帧，2.58 s | (3.19, 5.31, 6.50) | 59.0° | 46.4° | 36.3° |

到了最后一帧，目标与 RU 的水平距离仅约 6.2 m，高差却仍有 6.5 m。一维模型由此预测出约 **22.7°** 的偏差，与官方曲线末端的偏移非常接近。即使把 MUSIC 的搜索网格加密到 1,024 点，这个几何偏差也会保留。

这是一项基于理想单径的几何推算。它能解释末段的系统性偏移，无法单独解释中途突然跳开的离群点。多径、噪声和 R–D 选峰仍可能影响逐帧结果。

### 在原图上加一条预测曲线

运行完轨迹仿真后，可以在 Notebook 中新增一个单元格。下面的代码直接读取仿真保存的方位角和仰角真值，不需要重新做射线追踪。

```python
import numpy as np
import matplotlib.pyplot as plt

t = np.asarray(traj_results["times"])
gt = np.asarray(traj_results["gt_per_rx"][0])
beam = np.asarray(traj_results["est_per_rx"][0])[:, 2]
music = np.asarray(traj_results["music_az_per_rx"][0])

az, el = np.deg2rad(gt[:, 2:4]).T
u = np.cos(el) * np.sin(az)
az_1d = np.rad2deg(np.arcsin(np.clip(u, -1, 1)))

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(t, gt[:, 2], "k--", label="True azimuth")
ax.plot(t, az_1d, color="tab:red", label="1D projection")
ax.scatter(t, beam, s=16, marker="s", label="Beamforming")
ax.scatter(t, music, s=12, marker="^", label="MUSIC")
ax.set(xlabel="Time (s)", ylabel="Azimuth (deg)")
ax.grid(alpha=0.25)
ax.legend()
plt.tight_layout()
plt.show()
```

读这张图时，先比较红线与黑色虚线。两者的间距代表理想条件下降维带来的偏差。再看两组散点到红线的距离，就能观察还有多少误差需要从测量和信号处理环节寻找原因。

## 5. 读懂距离和速度的误差表

示例前后使用了两个不同的相干处理时间（CPI）。单次分析取 280 个时隙，轨迹仿真每步只取 40 个时隙。两者都补零到 512 点做多普勒 FFT，图上速度刻度一样，分开两个相近速度目标的能力却不同。

| 分析方式 | 时隙数 | 观测时间 | 速度网格间隔 | 计入 Blackman 窗后的速度分辨率 |
|---|---:|---:|---:|---:|
| 起点单次分析 | 280 | 140 ms | 约 0.156 m/s | 约 0.53 m/s |
| 逐步轨迹仿真 | 40 | 20 ms | 约 0.156 m/s | 约 3.80 m/s |

表中 3.80 m/s 按 SDK 的窗函数主瓣展宽公式复算。Notebook 末尾打印的 0.53 m/s 来自单次分析。补零可以把频谱画得更细，实际观测时长决定了多普勒分辨能力。对单个孤立峰做插值，估计误差也可以小于分辨率。

轨迹部分还对距离和速度分别运行了一维卡尔曼滤波器。下面三列指标放在一起，才能看清滤波带来的取舍。

| 量测 | 绝对误差中位数 | 绝对误差 P90 | RMSE |
|---|---:|---:|---:|
| 原始等效距离（m） | 0.264 | 0.943 | 16.976 |
| 滤波后等效距离（m） | 1.251 | 2.213 | 1.486 |
| 原始速度（m/s） | 0.151 | 1.031 | 1.442 |
| 滤波后速度（m/s） | 0.309 | 0.692 | 0.414 |

原始距离误差的中位数只有 0.264 m，RMSE 却接近 17 m，说明少数严重误差对总体结果影响很大。滤波后，距离 RMSE 降至 1.486 m，同时中位数和 P90 都变大了。对于希望轨迹少跳变的应用，这种取舍可能值得。若关心大多数帧的测距精度，就还要检查滤波参数和跟随滞后。

## 6. 如何复现，再做一个有用的对照实验

NVIDIA 在仓库中列出的验证平台包括 GH200 和 DGX Spark（GB10），环境为 Python 3.12、CUDA 13.0。准备好 NVIDIA GPU、兼容驱动和 Git LFS 后，可以按以下步骤启动。命令固定到本文分析的 SDK 1.1.0 提交。

```bash
git lfs install
git clone https://github.com/NVIDIA/aerial-isac-sdk.git
cd aerial-isac-sdk
git checkout c8c4f2ceadddccd744165030de7ed379a9ad0db8
git lfs pull

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e ".[rt]"

cd examples
jupyter lab bistatic_doa_music.ipynb
```

从 `examples/` 启动，Notebook 才能按默认相对路径读取 `simulation/dapp-001-trace-replay.json`。首次运行可以将 `max_trajectory_steps` 设为 10，确认整条处理链能跑通。要观察末段偏差，再恢复为 `None`，重新执行配置和轨迹单元格。

结果保存在 `analysis_outputs/doa_music/`。其中 `traj_results.msgpack` 保存逐帧真值和估计值，`07_trajectory_doa_compare.png` 展示两种测角结果。完整轨迹还会生成约 1.64 GB 的 `channel_estimates.trace`，包含 5,200 条由仿真信道估计生成的 SRS 记录，可供 E3 回放。

**最值得做的下一组实验，是固定同一批复数 R–D 数据和检测单元，只改变角度搜索的维度。** 在检测峰附近调用 `doa_music_from_complex_rd_cube()`，分别设置 `num_angles_el=None` 和 `num_angles_el=32`，比较末段的方位偏差。这样能复用同一份观测，也能避免为每个距离和多普勒单元展开完整的二维角度网格。

这里有一个实现细节。轨迹脚本调用 MUSIC 时显式传入了 `num_angles_el=None`。只把 Notebook 的 `DOA_AZIMUTH_ONLY` 改为 `False`，常规波束形成会增加仰角搜索，轨迹中的 MUSIC 仍沿用一维扫描。做对照时需要同时检查这处调用。

回到开头的问题，MUSIC 可以把峰画得更尖，但峰的位置仍取决于阵列模型是否包含真实来波方向。**当两种算法在同一段轨迹上朝同一个方向偏移时，先算一遍几何投影，往往比继续加密搜索网格更有用。**

---

### 原始示例与源码

本文依据 NVIDIA Aerial ISAC SDK 1.1.0 的 Notebook 已保存输出和对应源码撰写。角度投影与两种 CPI 的分辨率为独立复算，未重新运行完整 GPU 射线追踪仿真。文中动画由 NVIDIA 官方仓库在线加载。

- [原始 Notebook 与全部输出图](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/bistatic_doa_music.ipynb)
- [示例安装说明](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/README.md) · [SRS 与距离–多普勒配置](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/examples/simulation/dapp-001-trace-replay.json)
- [阵列导向矢量、空间协方差与 MUSIC](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/rt/radar_processing.py#L612-L937) · [轨迹逐帧测角实现](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/pipeline/rt/monte_carlo.py#L774-L831)
- [距离与速度轴计算](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/sensing/rangedoppler.py#L757-L841) · [窗函数主瓣展宽计算](https://github.com/NVIDIA/aerial-isac-sdk/blob/c8c4f2ceadddccd744165030de7ed379a9ad0db8/src/aerial_isac/sensing/preproc.py)
