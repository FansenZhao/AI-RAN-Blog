# 半波长间距还要算互耦吗？用 NVIDIA asim-mc 计算阵元方向图并接入 AODT

把 8 根完全一样的半波振子排成一行，工作在 3.75 GHz，间距取半个波长。先只激励最左端的振子，再换到靠近中心的第 4 根，其余端口都接上相同的负载。站在阵列正前方观察，两次得到的方向性会一样吗？

用 NVIDIA 开源的 **asim-mc 1.0.0** 计算，边缘阵元在正前方的方向性为 **3.031 dBi**，近中心阵元为 **3.863 dBi**。把观察方向从正前方分别转向左右 30°，边缘阵元两侧的读数相差约 **1.77 dB**，近中心阵元只相差 **0.07 dB**。

同一个振子，移动几个阵元的位置，周围的电磁环境就变了。NVIDIA 在 [Aerial Sample Applications](https://github.com/NVIDIA/aerial-sample-apps/tree/main/asim-mc) 中为这类问题提供了独立的互耦求解器。它让无线系统仿真可以使用每个阵元在阵工作时的方向图，进而研究这些差异如何影响波束、覆盖与信道。

本文沿着一块面板从建模到使用的过程，拆解薄线矩量法、互阻抗矩阵、端口加载、嵌入式阵元方向图和 AODT 面板文件。中间穿插两组可复现实验，一组用 8 阵元线阵看位置和间距，另一组用 4×2 双极化面板检查导出顺序、数据精度和仿真配置。

> **实验范围**　本文基于 [asim-mc 源码快照](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/README.md)（提交 `0f3d1f31`）。[版本记录](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/CHANGELOG.md)列出的验证平台为 Aerial Omniverse Digital Twin（AODT）1.6.0。文中带有“本次运行”的数据来自本文在 x86-64 CPU 上编译运行的求解器。AODT 部分单独验证了 CSV 解析与频率检查，未启动完整仿真服务，也没有进行 CUDA 性能测试或天线暗室测量。

## 1. asim-mc 在 AI-RAN 仿真中处于什么位置？

做 RAN 仿真时，天线、传播环境和通信协议经常同时出现在一张架构图里。要理解 asim-mc，只需先分清三个问题。

| 问题 | 对应项目 | 主要输入与输出 |
|---|---|---|
| 把一根振子放进有限阵列后，它朝各个方向辐射多少？ | `asim-mc` | 阵列几何、极化、频率 → 逐阵元方向图、面板 CSV |
| 在指定建筑、道路和材质环境中，无线信号怎样传播？ | AODT | 场景、收发位置、天线面板等 → 射线路径、信道等仿真结果 |
| 给定信道环境后，5G RAN 的调度和物理层表现怎样？ | `asim-ran` | AODT 相关信道仿真与 RAN 配置 → L2 调度和 L1 PHY 仿真结果 |

```mermaid
flowchart TD
    A["几何、极化、频点"] --> B["asim-mc 求解阵元耦合"]
    B --> C["逐阵元方向图"]
    C --> D["本地检查方向图切面"]
    C --> E["导出面板 CSV"]
    E --> F["AODT 面板配置"]
    G["建筑、材质与收发位置"] --> H["AODT 传播仿真"]
    F --> H
    H --> I["比较覆盖与信道"]
    H --> J["进一步开展 RAN 仿真"]
```

*图 1　从电磁建模到系统仿真的数据流。仿真使用哪种天线模型，是可以独立控制的实验变量。*

**已经部署好 AODT 1.6.0，还需要为 asim-mc 单独构建 Docker 镜像吗？** 官方提供的是 CMake 工程，直接编译就能得到 C++ 静态库、Python 扩展和 CSV 导出工具。只要 AODT 能读取生成的文件，求解器可以放在另一台工作站上运行。面板几何、频率、极化和模型参数不变时，可以重复使用同一份 CSV。只用 AODT 内置天线模型时，也可以跳过这一环。

目录名使用连字符 `asim-mc`，Python 模块名使用下划线 `asim_mc`。这两个名字在后面的命令中都会出现。

## 2. 从孤立振子到嵌入式阵元方向图

### 2.1 阵因子模型省略了什么？

设阵列中第 $n$ 个阵元的位置为 $\mathbf r_n$，馈电权重为 $w_n$，观察方向的单位向量为 $\hat{\mathbf u}$，波数为 $k=2\pi/\lambda$。若所有阵元具有相同的孤立方向图 $E_0$，并能把端口间相互作用忽略掉，常见的阵列方向图表达式为

$$
E(\hat{\mathbf u})=E_0(\hat{\mathbf u})
\sum_{n=1}^{N}w_n\exp\!\left(jk\hat{\mathbf u}\cdot\mathbf r_n\right).
$$

右侧的求和就是阵因子。这个模型把几何与馈电的作用分离出来，适合迅速研究波束指向、加权和阵列孔径。它也隐含了一个很强的假设，每个阵元都能共用同一张方向图。

给阵元 0 施加电压后，它产生的电磁场会在其他振子上感应电流。即使那些端口没有接入激励源，只要振子和负载仍在那里，感应电流就会重新辐射。边缘阵元主要在一侧有邻居，中间阵元两侧都有邻居，返回来的场在幅度和相位上自然不同。

阵元间距取 $0.5\lambda$ 经常用于控制空间采样和扫描时的栅瓣风险。这个选择本身没有令互阻抗变成零。**栅瓣问题由阵列空间采样决定，互耦问题由相邻导体和端口之间的电磁作用决定。** 两者都和间距有关，但要用不同的量去评估。

### 2.2 EEP、AEP 和整阵波束各表示什么？

在 asim-mc 的语境中，Embedded Element Pattern（EEP，嵌入式阵元方向图）与 Active Element Pattern（AEP，有源阵元方向图）指同一类结果。选定一个端口激励，其他端口按规定阻抗终接，保留所有阵元，计算这个激励状态下的辐射方向图。依次激励所有端口，就获得一组 EEP。

| 观察对象 | 激励与环境 | 可以回答的问题 |
|---|---|---|
| 孤立振子 | 只有一个阵元 | 单根天线的基本方向性怎样？ |
| 某个端口的 EEP | 整块阵列存在，指定端口激励，其余终接 | 这个端口受到周围阵元影响后，方向图如何变化？ |
| 整阵波束 | 多个端口按权重共同工作 | 主瓣指向哪里，旁瓣和零陷在哪里？ |
| 系统覆盖图 | 整阵波束叠加传播、场景和接收条件 | UE 在某个位置能获得怎样的信道和接收功率？ |

因此，文章开头的 0.832 dB 是两个端口在同一方向上的**方向性差值**。仅凭这个差值，还不能计算整阵增益损失，也不能得出 UE 的 RSRP 一定下降多少。

### 2.3 当前模型覆盖哪些天线？

[模型常量](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/mom_constants.h)和[输入校验](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/array_wire.cpp)给出了比接口参数名更具体的限制。

| 项目 | asim-mc 1.0.0 的实现 |
|---|---|
| 阵元模型 | 自由空间中的细线半波振子，长度 $0.5\lambda$，半径 $10^{-5}\lambda$ |
| 频率 | 0.5 至 6 GHz，每次计算只接受一个频点 |
| 阵列 | 均匀线阵 ULA、均匀矩形阵 URA，支持单极化和交叉双极化 |
| 激励与加载 | 自阻抗计算采用 Delta Gap 激励，馈电电压常量 1 V，端口加载使用 75 Ω |
| 双极化 | 两个滚转角按振子轴 180° 周期折算后至少相差 30°，同位置两根振子的深度差为 $0.01\lambda$ |
| 空间环境 | 未显式建模地板反射板、介质基板、馈电网络、天线罩或机壳 |
| 数据输出 | 每个阵元一个方向图对象，可导出 AODT 面板 CSV |

3.75 GHz 对应自由空间波长约 79.945 mm，半波振子长约 39.972 mm，两组交叉振子的深度差约 0.799 mm。程序的“同一位置双极化”指同一个面板格点，建模时仍把导线在法线方向上错开，避免导体体积重叠。

这类模型很适合研究有限阵列的边缘效应、不同间距的互耦趋势和数字孪生中的面板替换。对于实际 n78 商用 O-RU，还需要确认辐射单元究竟是振子、贴片还是子阵，是否带反射板，天线端口如何映射到射频链。仅把频率和阵元数设成相同，尚不足以重建某款商用面板的方向图。

## 3. 源码怎样从电流算到方向图？

从 [aerial_mutual_coupling.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/aerial_mutual_coupling.cpp) 进入，CPU 计算可以概括为三步。先构造 `ArrayWire`，再根据单极化或双极化组装阻抗矩阵，最后生成所有端口的 EEP。实际计算中有两层不同的矩阵，分别描述一根导线内部的电流分布和整块面板的端口耦合。

### 3.1 第一层矩阵描述一根导线上的电流

细线电偶极子的电流沿振子长度变化，在馈电点和端点附近有不同特征。[wire.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/wire.cpp) 将导线电流展开到三角形基函数上，把电场积分方程离散为矩量法（Method of Moments，MoM）线性系统。用简化符号可以写成

$$
\mathbf Z_{\rm wire}\,\mathbf a=\mathbf v_{\rm exc}.
$$

这里 $\mathbf a$ 是一根导线沿长度方向的电流展开系数。代码利用 Toeplitz 结构组织这层矩阵，通过带列主元的 Householder QR 求解电流，再取出馈点电流和自阻抗。

当前实现使用 127 个电流采样点，互阻抗反应积分使用 181 个采样点。这些是沿导线的数值计算参数。以后看到 `181 × 361` 的方向图网格时，要注意那是观察角的采样数量。

同一面板使用相同规格的振子。程序先求解一个参考振子，再复制其模型并设置各自的位置和滚转角，避免重复求解完全相同的孤立振子。

### 3.2 第二层矩阵描述不同端口间的作用

把端口数记为 $N$，阵列阻抗矩阵为 $\mathbf Z\in\mathbb C^{N\times N}$。对角线 $Z_{nn}$ 是自阻抗，非对角线 $Z_{mn}$ 是互阻抗，均以 Ω 为单位。互易条件下有 $Z_{mn}=Z_{nm}$，因此要检查的是普通转置对称性 $\mathbf Z=\mathbf Z^T$，一般不能把它当作厄米矩阵。

[mutual_impedance_pair](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/array_wire.cpp#L558-L637) 计算激励振子产生的近场，把场投影到被动振子的导线方向，再与假设的半波正弦电流分布做反应积分。它同时考虑两根振子的相对位置、倾斜角以及轴向和径向场分量。相同的中心距，平行并排、首尾共线和斜向错位会给出不同的结果。

这一点也限定了对“全波”的理解。源码在导线自电流求解中使用 MoM，在阵元对互阻抗计算中采用半波近场与假设电流的感应电动势方法，最后解端口网络。它针对半波细线阵列做了专门设计，无法通过更换几个尺寸参数就求解任意三维介质与金属结构。

![两根平行振子随横向距离变化的互阻抗实部和虚部](https://raw.githubusercontent.com/NVIDIA/aerial-sample-apps/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/documentation/assets/verification/t01_sliding_curve.svg)

*图 2　NVIDIA 官方 T01 测试。固定一根振子，沿水平方向平移另一根。实部与虚部随间距振荡，单看互阻抗模值会丢掉相位变化。*

![两根共线振子沿轴线分开时的互阻抗变化](https://raw.githubusercontent.com/NVIDIA/aerial-sample-apps/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/documentation/assets/verification/t02_sliding_curve.svg)

*图 3　NVIDIA 官方 T02 测试。两根振子共享轴线，几何关系和允许的最近距离都与图 2 不同。*

### 3.3 规则阵列怎样减少重复积分？

以 8 阵元单极化线阵为例，阻抗矩阵有 64 个元素。但阵元 0 与 1、阵元 2 与 3、阵元 6 与 7 之间的相对位移相同，平移后求得的互阻抗可以复用。

[矩阵填充代码](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/array_wire.cpp#L647-L728)把这一规律扩展到二维阵列，按行差与列差缓存互阻抗，利用分块 Toeplitz 结构填充矩阵。交叉极化时，位移的正负号可能影响结果，所以实现会保留两个方向的水平偏移信息。双极化的两个同极化块和一个交叉极化块分别计算，另一个交叉块由互易性转置得到。

这里有个看似矛盾的地方。相同相对位移可以给出相同互阻抗，为什么边缘阵元和中心阵元的方向图还会不同？因为**一对阵元的互阻抗可以平移复用，一个端口面对的全部邻居却随位置变化**。有限阵列两端没有继续延伸的振子，求解完整网络后，每个端口的电流组合自然不同。

### 3.4 端口加载决定了邻居怎样重新辐射

当前实现给每个端口加上 75 Ω 的生成器阻抗，形成

$$
\mathbf Q=\mathbf Z+75\,\mathbf I.
$$

令 $\mathbf e_p$ 表示仅在端口 $p$ 施加单位激励的向量，则端口电流满足

$$
\mathbf i^{(p)}=\mathbf Q^{-1}\mathbf e_p.
$$

也就是说，$\mathbf Q^{-1}$ 的第 $p$ 列就包含这次单端口激励引起的整组端口电流。把它和每个观察方向对应的空间相位项结合，就能得到嵌入式阵元的辐射响应。对单极化阵列，可以用下式理解这一计算

$$
F_p(\theta,\phi)=g(\theta)\sum_n i_n^{(p)}
\exp\!\left(jk\hat{\mathbf u}\cdot\mathbf r_n\right).
$$

双极化计算先对完整的加载矩阵求逆，再按各自极化的局部坐标和同极化子块计算方向响应。交叉互阻抗会影响整个逆矩阵，但输出文件中的两个场分量仍需按这一版的局部坐标定义解释。

如果实验室使用 50 Ω 参考阻抗的矢量网络分析仪，不能把测得的 $S_{21}$ 数字和这里的 $Z_{21}$ 直接对照。前者是散射参数，后者是以 Ω 表示的互阻抗。要对比同一个物理量，需要对齐端口参考面、负载条件、参考阻抗和其他端口的终接方式。当前公开 `AntennaPanel` 没有逐端口可调负载字段。

### 3.5 导出的复数数组保留了哪些信息？

这是使用这一版输出时最值得查看的几十行源码。[CPU 方向图实现](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/array_wire.cpp#L925-L1046)先求复数叠加场，再取模平方，按立体角做功率归一化，最后开平方。概念上可以写成

$$
D_p(\theta,\phi)=
\frac{4\pi |F_p(\theta,\phi)|^2}
{\int_0^{2\pi}\int_0^\pi |F_p|^2\sin\theta\,d\theta\,d\phi}.
$$

写入 `AntennaPattern` 时，当前实现将归一化幅度放到 `ampls_theta` 的虚部，实部为零，局部 `ampls_phi` 保持为零。[GPU 写回路径](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/array_wire.cpp#L1089-L1117)采用相同约定。由此得到三个工程结论。

- 每个端口的方向性可以按角度比较。方向性归一化消去了整体功率尺度，无法仅凭它恢复辐射效率、端口失配损耗或实际 EIRP。
- 两个极化的方向图都在各自局部坐标中表达。识别极化要结合阵元索引与滚转角，不能因为局部 $E_\phi$ 为零就判定阵元之间没有交叉耦合。
- 文件的四个场分量列可以存复数，但本版求解器在取模平方后已经丢失原始随角度变化的复相位。若研究需要未经归一化的相干嵌入场、完整交叉极化矢量或逐端口相位校准，应在求解器取模之前取得相应信息，并核对场参考点和坐标变换。

这也解释了为什么把所有 CSV 的 `EThetaImag` 直接相加，再称为真实阵列波束，会跳过关键的相位和激励条件。

## 4. 从源码构建，CPU 和 CUDA 两条路径如何选择？

### 4.1 先进入正确的工程目录

`aerial-sample-apps` 包含多个独立项目。真正带有这份 [CMakeLists.txt](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/CMakeLists.txt) 的目录是 `asim-mc/`。如果直接在仓库顶层执行 `cmake -S .`，就没有选中该工程。

已有完整仓库的读者直接进入自己的 `aerial-sample-apps/asim-mc` 目录即可。下列命令适用于新建的独立副本，固定版本是为了复现本文结果。仅编译这个子项目时，无需先初始化其他示例的大型子模块。

```bash
git clone https://github.com/NVIDIA/aerial-sample-apps.git
cd aerial-sample-apps
git checkout 0f3d1f3144de53cc039e7bed20d54202592ec096
cd asim-mc
```

以 Ubuntu 开发环境为例，准备 C++17 编译器、CMake 3.24 或更新版本、Git、Python 开发头文件和虚拟环境。

```bash
sudo apt-get update
sudo apt-get install -y build-essential git cmake python3-dev python3-venv
cmake --version
g++ --version

python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install "numpy>=1.24.4" "matplotlib>=3.7.5"
python3 -c 'import sys; print(sys.executable, sys.version)'
```

如果发行版提供的 CMake 低于 3.24，需先升级再配置。建议在运行 CMake 前激活虚拟环境，确保编译扩展和运行脚本使用同一个 Python。官方列出的测试版本为 Python 3.8、3.9 和 3.10。本文在 Python 3.12 的手工编译环境中也通过了绑定测试，这只覆盖本次依赖组合。

### 4.2 CPU 版本适合先验证算法和文件

```bash
cmake -S . -B build-cpu \
  -DCMAKE_BUILD_TYPE=Release \
  -DASIM_MC_ENABLE_CUDA=OFF \
  -DPython_EXECUTABLE="$(command -v python3)"

cmake --build build-cpu --parallel 4
ctest --test-dir build-cpu --output-on-failure
PYTHONPATH="$PWD/build-cpu" python3 -c 'import asim_mc; print(asim_mc.__file__)'
```

CMake 项目使用 `FetchContent` 获取三个依赖。即便选择 CPU 构建，配置阶段也会处理这三项。

| 依赖 | 当前配置 | 用途 |
|---|---|---|
| Eigen | GitLab 上的 `3.4` | 复矩阵、线性方程组和数值运算 |
| pybind11 | `v2.13.6` | 将 C++ 数据结构和接口提供给 Python |
| RapidCheck | 提交 `6e8dadfdafa3a74eabb52ead87f8787f72eccd0b` | 随机配置与属性测试 |

如果实验环境不允许直接访问 GitHub 或 GitLab，可以事先准备对应版本的源码目录，在首次配置时通过 `-DFETCHCONTENT_SOURCE_DIR_EIGEN=...`、`-DFETCHCONTENT_SOURCE_DIR_PYBIND11=...` 和 `-DFETCHCONTENT_SOURCE_DIR_RAPIDCHECK=...` 指向本地副本。每个路径应指向各依赖的源码根目录。只给系统安装一个 Eigen 头文件包，并不会自动改写工程中的下载声明。

主要产物包括 `libasim_mc.a`、`asim_mc.cpython-*.so`、`export_panel_csv` 以及若干测试程序。项目不会自动把扩展安装进当前 Python 环境。官方示例会自行追加工程下的 `build/`，本文把 CPU 和 GPU 分成两个构建目录，因此运行脚本时显式指定 `PYTHONPATH`。

### 4.3 DGX Spark 与 GH200 上的 CUDA 配置

默认开启 `ASIM_MC_ENABLE_CUDA`。CMake 文件先尝试 `native`，如果配置阶段架构变量仍为空或为 `native`，当前代码会把它设为 `89`。这在容器内探测不到设备，或构建机与目标机不同的情况下尤其值得检查。

根据 [NVIDIA CUDA GPU 计算能力表](https://developer.nvidia.com/cuda/gpus)，DGX Spark 上的 GB10 为 12.1，GH200 为 9.0。先确认安装的 CUDA Toolkit 能生成相应架构的代码。

```bash
nvidia-smi
nvcc --version
nvcc --list-gpu-code
```

以下以 DGX Spark 为例。GH200 上将 `ARCH=121` 改成 `ARCH=90`，并使用支持目标架构的编译器。

```bash
ARCH=121
cmake -S . -B "build-sm${ARCH}" \
  -DCMAKE_BUILD_TYPE=Release \
  -DASIM_MC_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER="$(command -v nvcc)" \
  -DCMAKE_CUDA_ARCHITECTURES="$ARCH" \
  -DPython_EXECUTABLE="$(command -v python3)"

cmake --build "build-sm${ARCH}" --parallel 4
ctest --test-dir "build-sm${ARCH}" --output-on-failure
ctest --test-dir "build-sm${ARCH}" -R 'prove_equivalence|mc_equivalence' \
  --output-on-failure
```

若 `nvcc` 安装在 `/usr/local/cuda/bin/` 且不在 PATH 中，可把编译器参数直接写成 `-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc`。在容器内构建时还要区分 CUDA 运行时和开发工具链。容器能调用 GPU，并不保证其中安装了 `nvcc` 和编译头文件。

### 4.4 GPU 加速了哪一部分？

[CUDA 源码](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/eep_cuda.cu)把方向图计算拆成三个主要内核。先按激励端口和观察方向累加场、计算功率，再对每个端口按 $\sin\theta$ 权重积分，最后归一化和开平方。阻抗矩阵的组装、加载矩阵求逆仍由 CPU 与 Eigen 完成。

| 计算阶段 | CPU 构建 | CUDA 构建的标准入口 |
|---|---|---|
| 输入校验、振子放置、自阻抗和互阻抗 | CPU | CPU |
| 加载矩阵与求逆 | CPU / Eigen | CPU / Eigen |
| 各激励端口、各角度的场叠加与功率 | CPU / Eigen | CUDA `power_kernel` |
| 辐射功率积分与归一化 | CPU | CUDA `prad_kernel` 和 `normalize_kernel` |
| 输出重排、Python 数据访问、CSV 写盘 | 主机侧 | 主机侧 |

令端口数为 $N$，观察角样本数为 $M=N_\theta N_\phi$。稠密求逆的计算量通常随 $N^3$ 增长，逐方向的多端口叠加约随 $N^2M$ 增长，输出数据量则随 $NM$ 增长。大面板细角度扫描很适合利用 GPU 的并行能力，写 CSV 的时间却不会随 CUDA 核函数一起缩短。

官方 README 在 8×4 双极化、181×360 网格条件下给出过约 486 倍的加速示例。这个数字缺少足以移植到当前主机的完整基准条件。评估自己的 DGX Spark 或 GH200 时，建议把首次 CUDA 初始化、重复求解、复制到 NumPy、写文件和绘图分别计时。尤其不要把一项示例速度直接当成 AODT 整个场景的加速比。

## 5. 用官方示例生成第一块面板

### 5.1 单极化线阵与双极化矩形阵

以下命令从 `asim-mc/` 执行，使用前文的 CPU 构建目录。

```bash
PYTHONPATH="$PWD/build-cpu" python3 examples/panel_ula.py
PYTHONPATH="$PWD/build-cpu" python3 examples/panel_ura.py
PYTHONPATH="$PWD/build-cpu" python3 examples/panel_ura.py \
  --horizontal 4 --vertical 2 \
  --spacing-h-lambda 0.5 --spacing-v-lambda 0.5 \
  --dual-polarized --cpu
```

本次运行的三个示例都生成了 CSV 文件。它们在 `examples/output/` 下，均使用 3.6 GHz 和 91×180 角度网格。

| 脚本与参数 | 阵列位置 | EEP 数量 | 输出文件 |
|---|---:|---:|---|
| `panel_ula.py` 默认值 | 4×1 | 4 | `ula_h4_0p25lam.csv` |
| `panel_ura.py` 默认值 | 4×2 | 8 | `ura_4x2_single_h0p25_v0p50lam.csv` |
| 上述双极化 URA | 4×2 | 16 | `ura_4x2_dual_h0p50_v0p50lam.csv` |

[线阵脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/examples/panel_ula.py)直接调用 `compute_mutual_coupling_patterns_cpu`。即便它导入的是 CUDA 版模块，这个示例也会走 CPU 参考路径。[矩形阵脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/examples/panel_ura.py)默认调用标准入口，可用 `--cpu` 强制选择 CPU。如果准备观察 GPU 负载，应当导入 CUDA 版扩展，并且不要给 URA 脚本加 `--cpu`。

```bash
PYTHONPATH="$PWD/build-sm${ARCH}" python3 examples/panel_ura.py \
  --horizontal 8 --vertical 4 \
  --spacing-h-lambda 0.5 --spacing-v-lambda 0.5 \
  --dual-polarized --verbose
```

两个脚本的默认频率都是代码中的 `FREQUENCY_HZ = 3.6e9`，没有 `--frequency` 参数。要使用 3.75 GHz、3.49 GHz 或其他目标频点，可以直接调用下一节的 Python API。

### 5.2 为什么加上双极化就可能报间距错误？

默认 URA 的水平间距为 $0.25\lambda$，垂直间距为 $0.5\lambda$。对竖直的单极化振子，水平方向的邻居并排放置，$0.25\lambda$ 是可接受的。一旦增加一组水平振子，水平方向也出现首尾共线的振子对，原来的水平间距会让两根半波振子相互穿过。

| 几何关系 | 当前示例使用的间距下限 |
|---|---:|
| 单极化竖直振子，水平并排 | $0.02\lambda$ |
| 单极化竖直振子，上下共线 | $0.5\lambda$ |
| 0° / 90° 交叉双极化，水平或垂直相邻 | $0.5\lambda$ |

这是面向示例几何的输入约束。一般滚转角组合还需通过实际线段重叠检查。允许恰好端点接触是求解器的兼容性规则，不代表实际天线可以忽略导体厚度、馈电和装配公差。

### 5.3 快速导出与 Python 示例的差别

C++ 工具适合做导出测试，命令行参数依次是输出路径、水平位置数、垂直位置数、极化方式、θ 样本数、φ 样本数。

```bash
mkdir -p examples/output
./build-cpu/export_panel_csv examples/output/demo_4x2.csv 4 2 dual 181 361
```

这里要特别看 [export_panel_csv.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/tools/export_panel_csv.cpp)。它把频率固定为 3.6 GHz，水平和垂直间距都固定为 **5 cm**。而刚才的 Python 双极化示例使用半波长间距，在 3.6 GHz 下约为 **4.164 cm**。即使两边都写成 `4 2 dual`，也不是同一套几何参数。若要对比 C++ 与 Python 结果，先把尺寸、网格和极化全部对齐。

### 5.4 怎样看方向图切面？

```bash
CSV=examples/output/ura_4x2_dual_h0p50_v0p50lam.csv
python3 tools/visualize_panel.py "$CSV" --element 0
python3 tools/visualize_panel.py "$CSV" \
  --pol 0 --db --floor-db -30 --stride 2 \
  --out-dir examples/output/pol0
```

[visualize_panel.py](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/tools/visualize_panel.py)生成 `_cuts.svg` 和 `_3d.svg`。前者显示极坐标方向性切面，后者将每个阵元的归一化方向图放到其面板位置。默认垂直切面取 $\phi=0°$ 和 $180°$，水平切面取 $\theta=90°$。

- `--element 0` 选择第一个导出阵元，编号从 0 开始。
- `--phi-cut-deg` 与 `--theta-cut-deg` 设置切面。这里 $\theta$ 从局部 $+z$ 轴起算，水平面对应 90°。
- `--pol 0` 或 `--pol 1` 只筛选双极化面板的三维视图。`--pol-offset` 只是为了分开显示重叠图形，不会改变电磁模型。
- `--stride` 调整绘图网格的抽样步幅。改变这个值能减轻 SVG 渲染负担，CSV 中的方向图样本保持不变。

若要看正前方是否损失了方向性，优先读固定方向的 dBi 数值。三维图把各自的峰值归一化后，两个峰值方向性不同的阵元也可能看起来一样大。

## 6. 实验一，在 3.75 GHz 比较边缘阵元和中心阵元

### 6.1 控制变量

选用水平放置的 8 阵元 ULA，每个振子沿局部 z 轴，使用单极化，先单独计算一根孤立振子作为参考。三组线阵只改变水平间距，其他参数不变。

| 参数 | 取值 |
|---|---|
| 目标频率 | 3.75 GHz |
| 激励端口 | 0 号边缘阵元、3 号近中心阵元，均从零开始计数 |
| 水平间距 | 0.25λ、0.50λ、0.75λ，分别约为 19.986、39.972、59.958 mm |
| θ 网格 | 0° 到 180°，181 点，含两端 |
| φ 网格 | 0° 到 360°，361 点，含两端 |
| 观测方向 | θ 固定在 90°，φ 取 0°、30°、330° |
| 计算方法 | CPU 参考接口，按球面积分将输出换算为方向性 |

偶数阵列有两个靠近中心的位置，因此这里选 3 号，不把它称为唯一中心。阵列沿 y 方向排列，面板正前方为 $+x$，对应 $\theta=90°$、$\phi=0°$。330° 与 −30° 表示同一方位。

### 6.2 可以直接运行的 Python 程序

将下列代码保存为 `asim-mc/lab.py`。程序先计算单振子与三组线阵，再导出下一节要用的 4×2 双极化面板。方向性采用与官方绘图工具相同的球面积分思路，角度积分使用弧度。

```python
from pathlib import Path
import numpy as np
import asim_mc as mc

FC = 3.75e9
LAMBDA_CM = 100 * 299_792_458 / FC
THETA = np.linspace(0, np.pi, 181)
PHI = np.linspace(0, 2 * np.pi, 361)

def solve(nh, nv, dh, dv, dual=False):
    panel = mc.AntennaPanel()
    panel.panel_name = f"panel_{nh}x{nv}"
    panel.frequencies = [FC]
    panel.reference_freq = FC
    panel.num_loc_antenna_horz = nh
    panel.num_loc_antenna_vert = nv
    panel.antenna_spacing_horz = dh * LAMBDA_CM
    panel.antenna_spacing_vert = dv * LAMBDA_CM
    panel.dual_polarized = dual
    panel.antenna_roll_angle_first_polz = 0.0
    panel.antenna_roll_angle_second_polz = np.pi / 2
    panel.thetas = THETA.tolist()
    panel.phis = PHI.tolist()
    eeps = mc.compute_mutual_coupling_patterns_cpu(panel)
    assert len(eeps) == nh * nv * (2 if dual else 1)
    return panel, eeps

def directivity(e):
    shape = (THETA.size, PHI.size)
    et = e.ampls_theta[0].reshape(shape).astype(np.complex128)
    ep = e.ampls_phi[0].reshape(shape).astype(np.complex128)
    u = np.abs(et)**2 + np.abs(ep)**2
    assert np.isfinite(u).all() and u.max() > 0
    integ = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    total = integ(integ(u, PHI, axis=1) * np.sin(THETA), THETA)
    return 10 * np.log10(np.maximum(4 * np.pi * u / total, 1e-30))

_, isolated = solve(1, 1, 0.5, 0.5)
print("isolated", round(float(directivity(isolated[0]).max()), 3))

for pitch in (0.25, 0.50, 0.75):
    _, e = solve(8, 1, pitch, 0.5)
    for k in (0, 3):
        d = directivity(e[k])
        print(f"{pitch:.2f} {k} {d[90,0]:.3f} {d[90,30]:.3f} "
              f"{d[90,330]:.3f} {d.max():.3f}")

panel, eeps = solve(4, 2, 0.5, 0.5, dual=True)
out = Path("examples/output/panel_3750_4x2_dual.csv")
out.parent.mkdir(parents=True, exist_ok=True)
mc.write_panel_csv(str(out), panel, eeps)
print(out, out.stat().st_size, len(eeps), eeps[0].ampls_theta.shape)
```

从工程目录运行。

```bash
PYTHONPATH="$PWD/build-cpu" python3 lab.py
```

这里有两个 Python 绑定细节。第一，`frequencies`、`thetas`、`phis` 等序列字段通过值复制传递。应像代码里那样整体赋值，调用 `panel.thetas.append(...)` 只会修改 Python 取回的副本。第二，`ampls_theta` 和 `ampls_phi` 也会从 C++ 容器复制到 NumPy。处理很多角度切面时，先取出数组保存到变量，再做切片。

### 6.3 本次运行结果

孤立振子的峰值方向性为 **2.163 dBi**。三组 8 阵元线阵输出如下。最后一列取整个球面网格的最大值，不限定在正前方。

| 间距 | 激励阵元 | 正前方 0° | +30° | −30° | 全空间峰值 |
|---|---|---:|---:|---:|---:|
| 0.25λ | 0，边缘 | 2.351 | −0.012 | 3.749 | 4.589 |
| 0.25λ | 3，近中心 | 3.728 | 2.626 | 2.394 | 3.785 |
| 0.50λ | 0，边缘 | 3.031 | 1.705 | 3.476 | 3.545 |
| 0.50λ | 3，近中心 | 3.863 | 2.961 | 3.032 | 3.933 |
| 0.75λ | 0，边缘 | 3.608 | 2.468 | 1.050 | 3.770 |
| 0.75λ | 3，近中心 | 4.817 | 0.706 | 0.733 | 5.177 |

*表中方向性单位均为 dBi。最后几位会受到角度采样、浮点精度和积分方式影响。*

**第一，边缘阵元的左右差异最容易观察。** 在 0.25λ 间距时，边缘阵元两个方向相差 3.761 dB，近中心阵元只有 0.232 dB。若在系统仿真中给 8 个位置都复制同一张孤立振子图，这种端口间差异就完全消失了。

**第二，半波长间距仍有可见互耦。** 在 0.50λ 时，边缘阵元的 +30° 方向比 −30° 方向低 1.771 dB。近中心阵元的双侧差值约 0.071 dB。对于需要比较左右扫描覆盖的研究，分别保存每个端口的方向图很有价值。

**第三，间距更大并不保证每个方向都更强。** 从 0.50λ 增至 0.75λ，近中心阵元正前方的方向性从 3.863 dBi 增至 4.817 dBi，+30° 方向却从 2.961 dBi 降至 0.706 dBi。只比较全空间峰值会错过这类方向上的变化。阵列物理孔径也随间距一起改变，所以这组实验不宜直接用来宣布哪一种间距最适合基站。

### 6.4 从 C++ 读取互阻抗矩阵

公开 API 返回方向图。若研究对象是 $Z_{mn}$ 本身，可以在同一源码工程内使用 [ArrayWire 内部接口](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/array_wire.h)。下面的例子与前面的 8 阵元几何对应，分别打印自阻抗、相邻互阻抗、互阻抗模值和矩阵最大转置残差。这段代码依赖 `src/` 内部头文件，升级后应重新核对接口。

```cpp
#include "array_wire.h"
#include <cmath>
#include <iostream>
int main() {
    emsolver::AntennaPanel p;
    p.frequencies = {3.75e9f};
    p.reference_freq = 3.75e9;
    p.num_loc_antenna_horz = 8;
    p.num_loc_antenna_vert = 1;
    p.antenna_spacing_vert = 100.0 * 299792458.0 / 3.75e9 * 0.5;
    for (int i = 0; i <= 180; ++i) p.thetas.push_back(i * M_PI / 180);
    for (int i = 0; i <= 360; ++i) p.phis.push_back(i * M_PI / 180);
    for (double d : {0.25, 0.50, 0.75}) {
        p.antenna_spacing_horz = 100.0 * 299792458.0 / 3.75e9 * d;
        array_wire::ArrayWire a(p, 0);
        a.mutual_impedance_matrix();
        auto z = a.get_mutual_impedance_matrix();
        std::cout << d << "  " << z(0,0) << "  " << z(0,1)
                  << "  " << std::abs(z(0,1)) << "  "
                  << (z-z.transpose()).cwiseAbs().maxCoeff() << '\n';
    }
}
```

将其保存为 `check_z.cpp`。对于前述默认的 CMake CPU 构建，若使用 FetchContent 默认的 Eigen 源码目录，可以这样编译。

```bash
g++ -O2 -std=c++17 -Iapi -Isrc -Ibuild-cpu/_deps/eigen-src \
  check_z.cpp build-cpu/libasim_mc.a -o build-cpu/check_z
./build-cpu/check_z
```

如果配置时指定了本地 Eigen 目录，把第三个 include 路径换成包含 `Eigen/Dense` 的目录。示例使用源码内部类，工程集成时也可以仿照 `geometry_tests` 添加一个链接 `asim_mc` 的 CMake 目标。

| 水平间距 | 自阻抗 $Z_{00}$（Ω） | 相邻互阻抗 $Z_{01}$（Ω） | 互阻抗模值（Ω） |
|---|---:|---:|---:|
| 0.25λ | 76.408 + j42.984 | 40.755 − j28.331 | 49.635 |
| 0.50λ | 76.408 + j42.984 | −12.524 − j29.907 | 32.424 |
| 0.75λ | 76.408 + j42.984 | −22.481 + j6.628 | 23.438 |

本次三个矩阵的最大转置残差均为 0。这是对矩阵填充与互易关系的检查。由于实现本身就利用了对称性，零残差不能独立证明所有积分结果都准确。

把表中的数值与上一节对照，现象就容易理解了。三个采样点的相邻互阻抗模值依次减小，但实部和虚部分别改变了符号。每个观察方向的响应由多根振子的复电流和空间相位共同决定。**只报一个相邻端口隔离度或互阻抗模值，无法预言某个阵元在哪个方向变化最大。**

还有一个常见疑问，为什么表中的自阻抗保持不变？这里读取的是矩阵对角项，表示参考振子的自阻抗。阵列中其他端口的终接会改变实际馈点电流。若要研究输入匹配，应结合对应的激励和负载求端口电压、电流，不能直接把矩阵对角项当作所有扫描角下的有源输入阻抗。

## 7. 实验二，检查 4×2 双极化面板的每一列数据

### 7.1 面板位置、阵元数和射频通道数

程序最后的 `solve(4, 2, 0.5, 0.5, dual=True)` 创建 8 个空间格点，每个格点有两个极化，因此输出 16 个 EEP。每个 EEP 有 $181\times361=65\,341$ 个方向样本。两个极化已经计入 EEP 数量，后面的 $E_\theta$ 与 $E_\phi$ 则是同一个方向上的两个球面场分量。

| 数据项 | 本次实际结果 |
|---|---:|
| 空间位置数 | 8 |
| 方向图对象与 CSV 阵元块数 | 16 |
| 单个 `ampls_theta` 的形状 | `(1, 65341)` |
| 角度数据行总数 | 1,045,456 |
| CSV 文件大小 | 25,782,791 字节，约 24.59 MiB |
| 水平、垂直间距 | 39.9723277 mm |
| 第一、第二极化滚转角 | 0°、90° |

如果要模拟 4T4R 或 32T32R 基站，仍需知道射频链与辐射单元之间的对应关系。例如 2×1 双极化模型有 4 个端口，4×4 双极化模型有 32 个端口。商用产品可能在一个射频通道后连接多个辐射单元或子阵。端口数量吻合只是开始，水平与垂直布局、极化、子阵合成和码本权重也要吻合。

### 7.2 README 与当前实际输出的编号差异

这是本文核对源码时发现的一个容易影响波束赋权的问题。1.0.0 README 对外部结果的解释采用先极化分块、再按行排列的规则。查看实现可以发现，这种顺序确实用于内部放置导线，但写入返回数组前还有一次 `idx_save` 重排。

证据可以从四处交叉核对。

1. [内部导线放置](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/array_wire.cpp#L529-L552)在双极化时先放第一组极化，再放第二组。
2. [CPU 写回](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/array_wire.cpp#L1022-L1045)与 [CUDA 写回](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/array_wire.cpp#L1091-L1115)都按列、行、极化重新计算输出索引。
3. [CSV 写入函数](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/panel_csv.cpp)按返回数组的现有顺序写出，块标题从 1 开始编号。
4. [可视化脚本](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/tools/visualize_panel.py)中的 `element_rowcolpol` 用相邻的偶数和奇数索引表示同一位置的两种极化。

对当前版本的**返回数组和 CSV**，设垂直位置数为 $N_v$，每个位置的极化数为 $P$。行、列、极化和 Python 索引全部从 0 开始，则

$$
i_{\rm out}=(\mathrm{col}\cdot N_v+\mathrm{row})P+\mathrm{pol}.
$$

CSV 块号为 $i_{\rm out}+1$。以 2×2 双极化面板为例，实际映射为

| Python 索引 | CSV 块 | 行 | 列 | 极化 |
|---:|---|---:|---:|---|
| 0 | `[Antenna 1]` | 0 | 0 | 第一组 |
| 1 | `[Antenna 2]` | 0 | 0 | 第二组 |
| 2 | `[Antenna 3]` | 1 | 0 | 第一组 |
| 3 | `[Antenna 4]` | 1 | 0 | 第二组 |
| 4 | `[Antenna 5]` | 0 | 1 | 第一组 |
| 5 | `[Antenna 6]` | 0 | 1 | 第二组 |
| 6 | `[Antenna 7]` | 1 | 1 | 第一组 |
| 7 | `[Antenna 8]` | 1 | 1 | 第二组 |

因此，当前版本中同一格点的交叉极化对是 `eeps[0]` 与 `eeps[1]`。如果依据内部阻抗矩阵行号去匹配外部图样，先要转换索引。特别要避免先按 README 手工重排一次 CSV，又让下游码本再重排一次。

### 7.3 角度、频率和间距有三种表达方式

| 物理量 | asim_mc Python / C++ | CSV | AODT 面板配置或读取结果 |
|---|---|---|---|
| 频率 | Hz，`frequencies` 只有一个值 | 每块 `Frequency`，Hz | `reference_freq_mhz`，MHz |
| 水平、垂直间距 | cm | mm | mm |
| 极化滚转角 | rad | 度 | 配置使用度 |
| θ、φ 网格 | rad | 首末角度用度，另有点数 | 读取端重建弧度网格 |
| 方向图 | `complex64`，θ 为外层、φ 为内层 | 两个复分量拆成四列线性量 | 按文件顺序读取 |

下面摘取本次生成文件中的关键行，省略注释和后续数据。

```text
[Antenna panel parameters]
HorizontalElements 4
VerticalElements 2
DualPolarized True
HorizontalSpacing 39.9723277
VerticalSpacing 39.9723277
RollAngleFirstPolarization 0
RollAngleSecondPolarization 90
Thetas 0 180.000005 181
Phis 0 360.00001 361
Frequencies 1

[Antenna 1]
Frequency 3750000128
Theta,Phi,EThetaReal,EThetaImag,EPhiReal,EPhiImag
0,0,0,0,0,0
0,1,0,0,0,0
```

要注意数据行的前两列。虽然列名叫 `Theta,Phi`，这里实际写入的是**网格索引**。角度要根据元数据中的起点、终点和样本数重建。1° 步长时数值看上去与角度碰巧一致，换成默认 91×180 网格就容易出错。默认 θ 步长为 2°，φ 则为 360° ÷ 179，约 2.011°。

当前求解器要求 θ 至少 3 个样本、φ 至少 2 个样本，并检查均匀性、有限性和角度步长。平均步长不能小于 0.5°。这个下限限制了过密的网格。对全空间 1° 采样，含首末端点时应取 181×361。若做自己的功率积分，要正确处理方位角 0° 与 360° 所代表的同一方向。

## 8. 接入 AODT 1.6.0，最容易忽略的 128 Hz

### 8.1 为什么设置了 3.75 GHz，CSV 却写成 3750000128 Hz？

上一节的频率行是程序实际生成的。追踪 [AntennaPanel 数据类型](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/api/aerial_mc_api.h)、[CSV 导出器](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/panel_csv.cpp)和 [AODT 面板读取代码](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/e72ae62228969976775ef045d92fda1627a31428/sim/src_py/aodt/fetcher/antenna_prim.py)，就能还原这个现象。

1. `panel.frequencies` 在 C++ 中是 `std::vector<float>`。3,750,000,000 Hz 写入单精度浮点数后变成 3,750,000,128 Hz。
2. 求解器使用 `frequencies[0]` 取得实际频率。另一个字段 `reference_freq` 虽然是 double，也不能消除前者的舍入。
3. CSV 写入器对该 float 值取整，写出 `Frequency 3750000128`。
4. AODT 读取时将 Hz 除以 $10^6$，面板参考频率就变成了 3750.000128 MHz。
5. [多面板频率校验函数](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/e72ae62228969976775ef045d92fda1627a31428/sim/src_py/aodt/fetcher/antenna_prim.py#L904-L922)直接比较各面板的参考频率。若 UE 面板使用 3750.0 MHz，这两个值并不相等。

128 Hz 相对 3.75 GHz 约为 0.034 ppm。在这项实验中，更直接的后果是程序的相等性检查。本文单独运行 AODT 源码中的 CSV 加载和频率校验函数，把文件面板与另一个标称整数 MHz 的面板进行比较，得到下表。

| 输入文件 | 解析到的参考频率 | 对照面板 | 频率一致性检查 |
|---|---:|---:|---|
| 官方 3.6 GHz、4×2 双极化示例 | 3600.0 MHz | 3600.0 MHz | 通过 |
| 自定义 3.75 GHz 原始文件 | 3750.000128 MHz | 3750.0 MHz | 未通过 |
| 自定义 3.75 GHz 标称频率副本 | 3750.0 MHz | 3750.0 MHz | 通过 |

这里测试的是读取器和指定校验函数。两个文件均能被读取，差异出现在多面板对比时。只加载一块面板时，该函数会跳过跨面板比较。正式场景还要检查 RU、UE 的载频、面板分配、信道配置和仿真服务的其他约束。

### 8.2 怎样处理单精度舍入？

先把求解使用的值和仿真要求的标称值记录下来。如果其他面板和场景配置允许共同使用文件实际解析到的频率，可以统一到那个值。若整套实验明确以 3750.0 MHz 为标称值，并确认差别仅来自单精度表示，可以生成一个单独副本，只将频率元数据归一到标称值。

下面的程序仅处理前一节生成的特定文件。它要求全部 16 个块的频率都等于已知的单精度舍入值，并使用独占创建模式保护已有文件。若再次运行时副本已经存在，会报 `FileExistsError`。

```python
from pathlib import Path
import numpy as np

src = Path("examples/output/panel_3750_4x2_dual.csv")
dst = src.with_name(src.stem + "_nominal.csv")
nominal = 3_750_000_000
stored = int(np.float32(nominal))
rows = src.read_text(encoding="utf-8").splitlines(keepends=True)
ids = [i for i, line in enumerate(rows) if line.startswith("Frequency ")]
if len(ids) != 16 or any(int(rows[i].split()[1]) != stored for i in ids):
    raise ValueError("文件与本例的 16 个单频方向图不匹配")
for i in ids:
    rows[i] = f"Frequency {nominal}\n"
with dst.open("x", encoding="utf-8") as f:
    f.writelines(rows)
print(dst)
```

本次重新解析后，副本包含 16 个阵元，每个阵元 65,341 条采样，参考频率为 3750.0 MHz。逐字节对照确认变化只发生在 16 条 `Frequency` 记录上。**该副本沿用原始计算的方向图，未重新求解电磁场。** 这种做法只适合已知的微小数值舍入，不能用来把 3.6 GHz 的图样变成 3.75 GHz 的图样。

### 8.3 已经使用 example_client.py，在哪里指定面板？

在 AODT 仓库中，[example_client_assets.yml](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/e72ae62228969976775ef045d92fda1627a31428/client/examples/example_client_assets.yml)存放默认资产位置，[example_client_yaml_config.py](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/e72ae62228969976775ef045d92fda1627a31428/client/examples/example_client_yaml_config.py)负责用 Python 构造仿真配置，[example_client.py](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/e72ae62228969976775ef045d92fda1627a31428/client/examples/example_client.py)负责读取或生成 YAML 并提交给服务端。把面板 CSV 放进资产目录后，还需在场景里把对应的 RU 指向它。

**方法一，沿用 Python 生成配置。** 建议第一次接入先选 3.6 GHz 官方面板文件，减少载频变化这个额外变量。在 `example_client_yaml_config.py` 的创建面板部分，用下面的两行替换原来的 RU 面板创建与默认面板注册。此处假定 `Panel` 和 `config` 已由示例初始化。

```python
ru_panel = Panel.create_panel_from_file("panels/ura_4x2_dual_h0p50_v0p50lam.csv")
config.set_default_panel_ru(ru_panel)
```

同一个配置里只注册一次默认 RU 面板。保留 UE 面板及其他必要配置，确认所有相关面板采用同一参考频率。若只想替换其中一个 RU，可以参考示例中的 `config.add_panel(...)` 与 `ru1.assign_panel(...)`，并在生成的 YAML 里复核关联的 ID。

原版 Python 示例中的 RU 默认使用 3.6 GHz、2×1 双极化、3GPP 方向图，共 4 个端口。上述 4×2 双极化文件有 16 个端口。直接替换后需要复查码本和收发维度。如果只想验证 4 端口的导入路径，先在 asim-mc 工程下运行

```bash
PYTHONPATH="$PWD/build-cpu" python3 examples/panel_ura.py \
  --horizontal 2 --vertical 1 --dual-polarized \
  --spacing-h-lambda 0.5 --spacing-v-lambda 0.5 --cpu
```

随后将面板路径换为 `panels/ura_2x1_dual_h0p50_v0p50lam.csv`。这能保持端口数量一致，但仍然改变了 3GPP 单元模型。做严格的互耦对照时，基准组也要换成同样的半波振子。

**方法二，使用完整 YAML 中的文件面板。** 下面是 3.75 GHz 实验的局部配置，假定现有 RU 的 ID 为 1，面板 ID 7 尚未占用，其他面板和节点已统一到相应频率。应将片段合并到完整场景同名的 `sim.Panels` 与 `sim.RUs` 下，保留场景、UE、材质、仿真参数等原有配置。

```yaml
sim:
  Panels:
    add:
      - id: 7
        panel_file: panels/panel_3750_4x2_dual_nominal.csv
  RUs:
    update:
      - ids: [1]
        attributes:
          aerial_gnb_panel_type: 7
          aerial_gnb_carrier_freq: 3750.0
```

这里的 `aerial_gnb_panel_type: 7` 指向刚才添加的面板 ID。官方示例写 1 是因为该示例选了面板 ID 1。它没有“只要使用互耦就固定写 1”的含义。可以从 [SimConfig 读取代码](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/e72ae62228969976775ef045d92fda1627a31428/client/config/sim_config.hpp)看到这一字段被写入 RU 的面板 ID。

文件面板的几何和方向图来自 `panel_file`，不应再给同一个面板 ID 配一套互相冲突的 `Panels.update` 属性。`antenna_names` 用于描述阵元方向图，若把整块面板 CSV 作为单阵元文件传入，AODT 读取器会拒绝。

如果使用完整 YAML 文件启动，`example_client.py` 需要选择文件导入模式。下列调用从 **AODT 的 client 目录**执行，假定 AODT 服务已启动，且完整 YAML 在客户端容器内可见。

```bash
./container/run.sh python3 client/examples/example_client.py \
  --import_option file \
  --yaml_file /path/in/client/simulation.yaml \
  --s3_provider s3compatible
```

把命令中的 YAML 路径替换成实际容器路径。文件模式直接读取现有 YAML，已有文件中的对象存储配置也应完整。默认的 `--import_option string` 则调用 Python 生成配置。若修改了 YAML 却仍走默认模式，就可能一直运行旧的面板设置。

### 8.4 客户端能看到文件，仿真端也能看到吗？

[AODT 的 S3 资产处理逻辑](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/e72ae62228969976775ef045d92fda1627a31428/sim/src_py/aodt/fetcher/s3_handler.py#L1027-L1045)会检查面板路径在仿真端是否为可读取的本地文件。如果本地找不到，就按所配置的对象存储路径获取并写入缓存。使用 Versity Gateway 等 S3 兼容存储时，应该分别检查这两条路径。

| 传递方式 | 需要确认的事情 |
|---|---|
| 本地文件或共享挂载 | 运行仿真的进程能够从它自己的工作目录解析路径，或者能够访问指定绝对路径 |
| S3 兼容对象存储 | 面板文件已放到正确的 bucket 与对象键下，仿真服务具备读取权限，配置里的路径与对象键一致 |

客户端容器能看到 `simulation.yaml`，只能证明它能够提交配置。定位 `Failed to download antenna file` 一类错误时，先在仿真端检查 CSV 路径和对象存储，再排查 CSV 内容。不同面板文件最好使用不同的文件名，便于区分缓存和实验配置。

## 9. 怎样判断结果可信？

### 9.1 四个层次的验证各自解决什么问题？

一个求解器能生成数百万行有限数值，只说明输出数据存在。更有用的检查应分别覆盖物理模型、代码实现和对外接口。

| 验证层次 | 主要证据 | 能够支持的结论 |
|---|---|---|
| 电磁数值 | 两振子参考曲线、解析解、不同频率下按波长缩放的几何 | 测试范围内的互阻抗与参考值吻合 |
| 软件实现 | 互易性、几何边界、数值有限性、CPU 与 GPU 一致性 | 特定实现路径是否按预期工作 |
| 数据接口 | Python 形状与 dtype、CSV 索引与块数、AODT 解析和频率检查 | 方向图是否能按约定传给下一阶段 |
| 真实硬件 | 天线暗室方向图、校准后的多端口测量、实际罩体与馈电条件 | 模型能否代表具体设备，仍需额外测量 |

[官方测试目录](https://github.com/NVIDIA/aerial-sample-apps/tree/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/tests)在 CPU 构建下注册 17 项，CUDA 构建增加 `prove_equivalence` 和 `mc_equivalence` 两项。想快速筛选关键用例，可以执行

```bash
ctest --test-dir build-cpu --output-on-failure \
  -R 'mutual_impedance_reference_tests|frequency_scaling|python_bindings|export_panel_csv_smoke'

ctest --test-dir build-cpu --output-on-failure -L stress
```

本次环境使用 GCC 14.2、Eigen 3.4.0、pybind11 2.13.6、Python 3.12 和 NumPy 2.3.5，直接用 g++ 编译原始 CPU 源文件、Python 扩展及测试程序。逐项执行了 CMake 注册的 17 个 CPU 入口中的 16 个，全部返回成功。未运行依赖 RapidCheck 的 `property_configuration_tests`。其中 `branch_check` 是冒烟检查，本身不提供独立的误差判定。

| 本次执行的项目 | 结果 |
|---|---|
| Python 绑定测试 | 9 / 9 个子用例通过 |
| 互阻抗参考测试 | 12 / 12 组通过 |
| 频率缩放 | 1、2、3、3.6、4.5、6 GHz 六个频点，失败频点为 0 |
| 随机面板配置 | 400 次，26 个接受、374 个拒绝，测试通过 |
| 大面板与异常输入 | 包括 16×16 单极化、8×4 双极化、非法间距、重叠导线等检查 |
| Python 示例与绘图 | 生成 ULA、单极化 URA、双极化 URA 文件，完成两种绘图调用 |

随机测试会主动生成非法输入，因此 374 次拒绝不能解读为求解器有 93.5% 的失败率。同样，CPU 与 GPU 即使逐位一致，也不能排除两条实现共同使用的模型假设存在偏差。

### 9.2 四条参考曲线怎样读？

前文展示了平行、共线两种基本情况。再把一个振子沿两个轴错开，就得到另外两组更接近矩形面板斜向邻居的几何。

![水平滑动与固定垂直偏移下的互阻抗](https://raw.githubusercontent.com/NVIDIA/aerial-sample-apps/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/documentation/assets/verification/t03_sliding_curve.svg)

*图 4　NVIDIA 官方 T03 测试。垂直偏移固定为半波长，改变水平间距。*

![垂直滑动与固定水平偏移下的互阻抗](https://raw.githubusercontent.com/NVIDIA/aerial-sample-apps/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/documentation/assets/verification/t04_sliding_curve.svg)

*图 5　NVIDIA 官方 T04 测试。水平偏移固定为半波长，改变垂直间距。*

本次执行 `mutual_impedance_reference_tests`，日志给出以下四个用例各自最差采样点的相对误差。表中采用 MoM 分支，未混入闭式计算分支的数字。

| 用例 | 最大相对误差所在滑动量 | 参考互阻抗（Ω） | 本次求解（Ω） | 最大相对误差 |
|---|---:|---:|---:|---:|
| T01 平行 | 0.95λ | −1.540 + j18.980 | −1.545 + j18.978 | 0.0257% |
| T02 共线 | 0.55λ | 20.278 + j2.546 | 20.270 + j2.523 | 0.1198% |
| T03 水平滑动 | 0.05λ | 25.668 + j11.153 | 25.659 + j11.129 | 0.0907% |
| T04 垂直滑动 | 1.35λ | 2.186 − j0.218 | 2.186 − j0.219 | 0.0288% |

这些数值针对源码内置的指定几何、参考表和离散采样范围。不能由此推出所有角度的 EEP、任意负载下的输入阻抗或真实基站覆盖图也具有相同百分比的误差。

## 10. 把它变成一项有说服力的 AI-RAN 实验

### 10.1 先分清要测的是互耦，还是天线模型整体差异

如果把 AODT 默认 3GPP 天线换成半波振子 EEP，看到小区边缘接收功率变化，很难仅凭这一项对比回答互耦贡献了多少。两个模型的孤立单元方向图、几何、极化甚至总端口数都可能已经变化。

更有用的实验是设计三组面板，保持场景、收发坐标、载波、节点姿态、波束权重和总功率约定一致。

| 实验组 | 阵元方向图 | 想回答的问题 |
|---|---|---|
| A，统一孤立振子 | 同一求解器生成的 1×1 振子图复制到所有同类端口，空间位置与极化保持一致 | 基准条件下的覆盖和波束怎样？ |
| B，逐阵元 EEP | 对完整阵列求解，每个端口使用对应 EEP | 仅改变方向图分配后，互耦模型带来多大差异？ |
| C，真实设备数据 | 在具备合适测量数据时，使用同一参考条件下的实测面板方向图 | 简化模型与设备之间还有多大差距？ |

对于单极化阵列，A 组可以用单振子结果填充完整面板的图样列表，再用 `write_panel_csv` 写出。以下片段接在第 6 节的 Python 程序之后运行。示例保持面板与角度网格完全一致，两个文件只改变方向图列表。

```python
panel8, coupled = solve(8, 1, 0.5, 0.5)
_, one = solve(1, 1, 0.5, 0.5)
mc.write_panel_csv(str(out.parent / "ula8_isolated.csv"), panel8, [one[0]] * 8)
mc.write_panel_csv(str(out.parent / "ula8_coupled.csv"), panel8, coupled)
```

两份文件的面板参数完全相同。用第 8 节的 AODT 读取函数分别加载，能看到一个有用的区别。

| 文件 | 面板中的端口数 | 去重后的方向图数 | 每张图的角度样本数 |
|---|---:|---:|---:|
| `ula8_isolated.csv` | 8 | 1 | 65,341 |
| `ula8_coupled.csv` | 8 | 8 | 65,341 |

AODT 的 [方向图去重函数](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/e72ae62228969976775ef045d92fda1627a31428/sim/src_py/aodt/fetcher/antenna_prim.py)会比较场分量数据，并让多个端口引用同一张图。因此，看到 A 组只加载一张独立方向图时，可以先检查面板的 `antenna_names`。这里仍有 8 项，说明 8 个位置都保留了。B 组中，左右镜像的两条曲线在相同角度索引下通常有不同的值，因而会保留为不同的方向图。

如果这两组面板与其他标称 3750 MHz 的面板混合使用，仍要按第 8 节确认所有面板的参考频率。第 8 节的校正程序专为 16 个块设计，不能原样拿去处理 8 个块。两组 EEP 的幅度归一化规则相同，这项对照主要反映模型中的方向性变化，尚未包含真实硬件额外的失配与馈电损耗。

### 10.2 建议观察的指标

- **先看单端口。** 比较边缘和中心的正前方方向性、左右扫描角差值、峰值所在角度。若曲线整体镜像或极化互换，优先检查列、行和极化映射。
- **再看波束。** 固定码本、权重归一化和功率定义，记录不同扫描角的主瓣方向、半功率波束宽度和最大旁瓣。先核对系统的相位与坐标处理，避免重复加入空间相位。
- **然后看传播。** 在相同位置记录两组的接收功率差、最佳波束编号和覆盖分位数。把视距和非视距位置分开，能看出变化来自哪些入射角或出射角。
- **最后看 RAN。** 如果接入 asim-ran，再固定业务、调度策略、噪声与干扰配置，比较 SINR、BLER 和吞吐率。一次只改变一个环节，保留配置与面板文件的版本记录。

### 10.3 用于 100 MHz 带宽的 n78 仿真时，怎样做频率扫描？

以 3.75 GHz 为中心，100 MHz 带宽可以先取 3.70、3.75、3.80 GHz 三个频点，分别计算和比较方向图。这里存在两种物理含义不同的实验。

一是保持间距的波长比例不变。例如每次都按 $0.5\lambda$ 生成间距。频率改变时，阵列的物理尺寸也随之改变，适合观察归一化几何的一致性。

二是保持安装位置不变。例如把水平间距固定为 39.972 mm，在三个频点重复求解。这样更接近同一块面板在带内工作的情况，但当前求解器依然会根据每个频点重新设置半波振子的长度。**固定中心距还不等于固定整根振子的物理尺寸。** 如果研究目标是同一实物天线的宽带阻抗、谐振漂移或带边失配，需要支持固定几何扫频的电磁模型或真实测量数据。

## 11. 源码阅读与排错索引

| 遇到的问题 | 优先阅读的文件 | 检查重点 |
|---|---|---|
| CMake 找不到 CUDA、依赖拉取失败 | [CMakeLists.txt](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/CMakeLists.txt) | 编译器路径、目标架构、FetchContent 目录 |
| Python 找不到 `asim_mc` | [bindings.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/python/bindings.cpp) | Python ABI、扩展所在目录、是否导入旧构建 |
| 配置合法性、极化和导线重叠 | [array_wire.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/array_wire.cpp)、[mom_constants.h](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/mom_constants.h) | 单位、频率、滚转角、最小间距、网格 |
| 想追踪自阻抗与电流求解 | [wire.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/wire.cpp)、[library_mom.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/library_mom.cpp) | 基函数、近场积分、激励和馈点电流 |
| GPU 利用率偏低 | [aerial_mutual_coupling.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/aerial_mutual_coupling.cpp)、[eep_cuda.cu](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/eep_cuda.cu) | 是否使用 CPU 入口、角度网格规模、CSV 时间 |
| 方向图排列或极化异常 | [panel_csv.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/src/panel_csv.cpp)、[visualize_panel.py](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/tools/visualize_panel.py) | `idx_save`、块号、极化交错、θ 与 φ 次序 |
| AODT 读不到文件或报频率冲突 | [s3_handler.py](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/e72ae62228969976775ef045d92fda1627a31428/sim/src_py/aodt/fetcher/s3_handler.py)、[antenna_prim.py](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/e72ae62228969976775ef045d92fda1627a31428/sim/src_py/aodt/fetcher/antenna_prim.py) | 服务端路径、块数、数据行数、频率精度 |
| 想复核电磁模型 | [geometry_tests.cpp](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/tests/geometry_tests.cpp)、[理论参考文献](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/documentation/REFERENCES.md) | 参考表、几何定义、不同分支的误差容限 |

## 12. 回到最初的问题

半波长间距仍然值得计算互耦。在本文的 8 阵元线阵中，相邻振子的互阻抗模值约为 **32.42 Ω**。同一组网络参数下，边缘和近中心端口在正前方相差 **0.832 dB**，边缘端口左右 30° 的方向性相差 **1.771 dB**。这些结果从端口网络和空间辐射两个角度说明了同一件事，有限阵列中的每个位置都值得单独建模。

对已经搭好 AODT 的团队，一个实用的起点是先生成两份几何完全相同的面板文件。一份复制孤立振子方向图，一份使用逐阵元 EEP。确认端口顺序、极化和频率后，在相同场景中逐点比较。这样才能回答互耦模型是否足以改变当前实验的波束选择和覆盖判断，以及哪些场景值得进一步引入真实面板测量。

---

### 版本与资料

- [NVIDIA Aerial Sample Applications · asim-mc 1.0.0](https://github.com/NVIDIA/aerial-sample-apps/tree/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc) · [变更记录与已知限制](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/CHANGELOG.md)
- [NVIDIA Aerial Omniverse Digital Twin 源码快照](https://github.com/NVIDIA/aerial-omniverse-digital-twin/tree/e72ae62228969976775ef045d92fda1627a31428) · [Python 面板接口](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/e72ae62228969976775ef045d92fda1627a31428/client/config/aodt_config_bindings.cpp) · [面板文件测试](https://github.com/NVIDIA/aerial-omniverse-digital-twin/blob/e72ae62228969976775ef045d92fda1627a31428/sim/src_py/aodt/fetcher/test_antenna_prim.py)
- [NVIDIA CUDA GPU 计算能力表](https://developer.nvidia.com/cuda/gpus) · [asim-mc 电磁学与天线阵列参考书目](https://github.com/NVIDIA/aerial-sample-apps/blob/0f3d1f3144de53cc039e7bed20d54202592ec096/asim-mc/documentation/REFERENCES.md)

文中的互阻抗曲线以外链引用 NVIDIA 官方仓库 SVG。其他实验表格为本文按所述 CPU 环境运行和整理的结果。离线阅读时，代码、公式和表格都保留在 Markdown 文件内。
