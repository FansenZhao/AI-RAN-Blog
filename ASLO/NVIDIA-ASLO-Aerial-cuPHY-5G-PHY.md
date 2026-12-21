# 让 AI 改写 5G 基带代码，谁来验收？深入 NVIDIA ASLO 与 Aerial cuPHY

**从一次 2.66 倍加速背后的基线问题，看懂 AI 智能体怎样优化 CUDA 内核、验证无线性能，并交付一份可审查的补丁。**

2026 年 12 月 22 日 · AI-RAN / 5G NR / GPU 性能工程

一次 LDPC 译码器优化实验中，AI 在第 0 代就交出了 **2.66 倍加速**。代码能编译，译码也能通过测试。要是只看看板，这项实验似乎可以提前结束了。

工程师打开补丁后发现，AI 做了一件很聪明的事。任务要求它加速编号为 56 的译码器，源码树里恰好已经有一套更快的实现，编号为 103。于是它把后者的实现放到了前者的名字下面。

计时器没有出错。出错的是实验设计。团队想知道的是，**在这台 GPU 上，能否比现有最好的实现再快一点？** 原来的测试只要求超过一个较慢的版本。NVIDIA 在 [LDPC 任务记录](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/ldpc/README.md)中披露了这段经历。现在公开的任务把算法固定在 103，直接挑战已有的快实现。

这也是读懂 NVIDIA ASLO 最好的入口。让模型写出一段更快的 CUDA 代码，只完成了工作的一部分。接下来还得证明它处理了本时隙的数据，按时交付了早期 HARQ 结果，没有牺牲译码性能，而且换一批输入依然成立。

> **阅读路线**　想了解原理，可先读前两节。做物理层研发，建议重点看第 3～5 节的源码和判分规则。要上机，可从第 6 节的无模型 FFT 测试开始，再按第 7 节接入 Aerial。
>
> **版本与数据**　本文以 [ASLO 0.2，提交 9a8dfa0](https://github.com/NVIDIA/aslo/commit/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988) 和 [Aerial 26-3，提交 8881528](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/commit/888152835be4081e691553474600cd1f060fde9f) 为准。硬件性能数字来自 NVIDIA 的公开记录，推算和假设示例单独标明。文中配置已用该版加载器检查，未在本地执行 GPU 跑分或完整智能体实验。

## 1. ASLO 在 AI-RAN 里做什么

ASLO 全称 **Agentic System Level Optimizer**，可以译作“智能体驱动的系统级优化器”。NVIDIA 于 2026 年 12 月 16 日提交了 0.2 版，这是首个以 Apache 2.0 许可公开的研究预览版。它用 Python 编排 Claude Code 或 Codex，在 Docker 容器里对 C、C++ 和 CUDA 程序做多轮性能优化。模型、编译器、分析工具和评测程序各自承担不同的工作。

拿 5G 上行接收举例。空口运行时，基站要完成信道估计、均衡、软解调和译码。ASLO 运行在**开发和测试阶段**。它可以修改这些计算所依赖的实现，在测试向量上重放工作负载，最后给出源文件或补丁。完成代码审查、回归和部署后，基站才会用到新实现。空口处理每个时隙时，无需请求大语言模型。

这一区别也决定了怎么搭实验台。先做离线 cuPHY 评测时，可以暂时不接 O-RU、前传交换机、PTP 主时钟和手机。等补丁进入整站验证，前传到达时间、时钟同步和 CPU 调度抖动又都得纳入测量。

### 两个仓库，五个可以直接研究的任务

只下载 [NVIDIA/aslo](https://github.com/NVIDIA/aslo)，会看到两个 FFT 示例。真正针对 5G 物理层的三个任务放在 [Aerial CUDA-Accelerated RAN，简称 ACAR](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/README.md) 中，随 26.3 的 cuPHY 源码一起交付。这样，评测脚本、源文件和基线能跟着 SDK 同步演进。

| 仓库与任务 | 修改对象 | 计分指标 | 更优方向 |
|---|---|---|---|
| ASLO · `fft_cpu` | 单线程 C++ 复数 FFT | 平均执行时间，µs | 低 |
| ASLO · `fft_gpu` | 单 GPU CUDA 复数 FFT | 平均 GPU 时间，µs | 低 |
| ACAR · `pusch_gpu_run` | 上行接收前端及其执行流程 | 各入选场景三个 Run 阶段的平均耗时之和，µs | 低 |
| ACAR · `pdsch_cpu_setup` | 下行发射的 CPU 参数准备 | 各入选时隙场景的平均 CPU Setup 耗时之和，µs | 低 |
| ACAR · `ldpc` | GH200 上的 ALGO 103 译码器 | 相对冻结基线的加速比 | 高 |

FFT 使用 **Extracted** 模式。评测器拿到独立的 `solution.cu` 或 `solution.cpp` 以及 `build.sh`，编译后用固定接口测试。适合边界清晰、输入输出容易表达的计算问题。

三个 Aerial 任务使用 **Inplace** 模式。镜像里有预编译的 `/opt/nvidia/cuBB` 源码树和独立的 Git 基线。智能体可以修改相互依赖的头文件、CUDA 内核和调用代码，评测端按需增量构建，最终导出 `solution.patch`。独立复评时，再把补丁应用到干净的源码树上。这样就能检查修改是否依赖某个工作目录里碰巧存在的中间产物。

## 2. 从性能分析到提交补丁，一代实验如何运转

假设上行某个场景慢了 20 微秒。直接让模型“优化均衡器”，相当于提前指定了嫌疑人。ASLO 的管理智能体先定位值得检查的环节，描述可能的瓶颈、相关文件和剩余空间，把具体实现留给不同的工作智能体。即使两个智能体拿到同一个目标，也可以分别从数据布局和计算顺序入手。

```mermaid
flowchart TD
    A["任务、基线和正确性约束"] --> B["管理智能体提出优化方向"]
    B --> C["工作智能体并行分析、修改和编译"]
    C --> D["在独立环境重放候选并计时"]
    D --> E{"功能与精度通过？"}
    E -->|否| F["记录错误与失败原因"]
    E -->|是| G{"代码符合任务约束？"}
    G -->|否| F
    G -->|是| H["按优化方向记录有效成绩"]
    F --> I["总结证据与剩余瓶颈"]
    H --> I
    I -->|还有下一代| B
    I -->|实验结束| J["审查候选并做独立回归"]
```

### 谁在写程序，谁在给分

[编排器](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/orchestrator.py)负责安排各个阶段。工作智能体通过模型上下文协议（MCP）调用任务提供的工具。例如，先用 `get_metric_info` 确认当前到底在测哪组配置，再用 `run_evaluation` 构建和运行，必要时调用分析工具。

| 遇到的问题 | 优先查看 | 它能回答什么 |
|---|---|---|
| 相邻 GPU 内核之间有一段空白 | Nsight Systems，`nsys` | CPU 提交、内存复制、流依赖与 GPU 运行在时间线上如何交错 |
| 某个内核很长 | Nsight Compute，`ncu` | 带宽、访存效率、寄存器压力和线程束停顿中，哪些值得深挖 |
| GPU 很快，CPU 准备阶段很慢 | Linux `perf` | 热点函数、调用路径和缓存行为 |
| 改了 CUDA 写法，时间几乎不变 | 反汇编与源码关联工具 | 编译器实际生成的指令有何变化，是否出现额外访存 |

工具由任务自行暴露。例如 PDSCH 提供 `run_perf_hotspots` 与 `run_perf_cache_misses`，GPU FFT 则提供 `run_cuda_disasm` 和 `run_ncu_source`。分析器运行时可能采样、重放内核或使用较短的测试循环，**正式成绩以独立评测为准**。

工作智能体写下的 `result.json` 只是过程记录。编排器另起评测容器取得成绩，约束审查智能体再阅读源码或差异，查找硬编码输入、跨次复用结果、削弱校验等行为。审查结果无法解析时，候选也会被拒绝。语言模型审查仍会漏判，所以能用程序验证的条件，最好直接写进评测器。

### 为什么并行写代码，却要排队跑分

两份候选同时占用一张 GPU，较慢的那个有可能只是碰上了另一份任务在搬数据。ASLO 的 `serialize_evaluation` 通过共享目录中的文件锁，让遵守同一把锁的评测轮流执行。独立工作区里的另一轮实验、外部推理服务或正在运行的基站，都可能照常占用 GPU。

[任务配置](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/tasks/fft_gpu/task_config.json)里还有一个容易看错的数字。假设管理端实际返回了 `K` 个方向，`population_size` 为 `P`，源码按下面的规则安排候选。

```text
每个方向的实现数 = max(1, floor(P / K))
当代候选总数     = K × 每个方向的实现数
```

例如 `P=16`、`K=8`，每个方向有两份实现。若实际只返回 6 个方向，当代就有 12 份实现。默认 FFT 跑 4 代，三个 ACAR 任务各跑 2 代。在每代都拿到 8 个方向的前提下，分别是 64 和 32 个候选。一次候选又可能触发多轮编译和测试。

因此，只把 `max_parallel` 从 16 改成 1，主要改变的是同时运行的数量。要压低首次实验的总开销，还需要一起调整方向数、种群规模和代数。

下一代能读到前一代的经验。比如某个内核已接近当前模型估计的带宽上限，继续调线程块可能收益很小，此时值得看看能否减少整次数据写回。[下一代提示词](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/prompts/ideas_from_results.md)会使用这些分析信息。它们是提出新假设的依据，最终仍要回到计时器上验证。

## 3. LDPC 案例里，三个加速数字分别说明了什么

NVIDIA Aerial 性能团队的 Curtis Rhodes 在 [GTC DC 2026 演讲](https://www.nvidia.com/en-us/on-demand/session/gtcdc26-dc61182/?playlistId=playList-42305739-5405-484b-a3eb-1d93ab525015)中介绍了 ASLO。约 07:03 处提到，部分配置下 LDPC 译码吞吐量最高提升到原来的 3 倍。约 13:49 处，他说明这些成绩是相对 ACAR 26.1 的译码器测得的。

把这个说法与仓库中的记录放在一起，可以分清三个问题。

| 数字 | 比较对象与条件 | 可得出的结论 |
|---|---|---|
| 最高约 3 倍 | GTC 披露的部分 LDPC 配置，相对 ACAR 26.1 | 一组既往优化工作的译码吞吐收益，不能外推到整站 |
| 2.66 倍 | 旧实验在 ALGO 56 的入口复用了已有 ALGO 103 | 当时的任务允许重新发现已有代码 |
| 57.5 µs | ACAR 26.3 随附的 ALGO 103 冻结基线 | 本次公开任务要挑战的参考延迟，可据此算新的加速比 |

### 先确定测量的是哪一批数据

[官方冻结文件](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/ldpc/eval/baseline_ref.json)给出的 GPU 有 132 个 SM，计时批量为 1,056 个码字，计时运行 100 次。硬件目标为 GH200 上的 Hopper GPU，计算能力为 9.0。任务选择基图 BG1、提升因子 Z=384、校验节点数 mb=4、QPSK、FP16 对数似然比（LLR）输入，使用打孔模式，固定执行 10 次置信传播迭代。

`57.5 µs` 是这个批量的基准延迟。用文件里的数据可以做一次量纲检查。按每个码字 `22 × 384` 个信息位计算，

```text
1,056 × 22 × 384 ÷ (57.5 × 10⁻⁶) ≈ 155.15 × 10⁹ bit/s
```

这个推算接近文件记录的 **155.13 Gbit/s**，差异可由公开时间值的显示精度解释。它描述的是批量译码处理能力，不能当成单个 UE 的空口速率，也不能把 57.5 µs 当作单码字时延。

### 译码快了，还要跨过五个信噪比点

测试程序自己生成码字、加入加性白高斯噪声（AWGN），再用原始比特检查译码结果。因此独立 LDPC 任务不需要外部 HDF5 测试向量。它在基线误块率（BLER）接近 10% 的工作点测时间，同时在多个信噪比点检查质量。

| SNR | 冻结基线 BLER | 允许的候选 BLER 上限，按 1.2 倍推算 |
|---:|---:|---:|
| 6.673 dB | 0.591146 | 0.7093752 |
| **6.861 dB** | **0.100962** | **0.1211544** |
| 7.002 dB | 0.00800422 | 0.009605064 |
| 7.084 dB | 0.00103917 | 0.001247004 |
| 7.166 dB | 0.000106171 | 0.0001274052 |

[评测器](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/ldpc/eval/mcp_server.py)使用相对容差 20%，每个点都要满足。误比特率（BER）会被记录，质量判定看 BLER。这里的“通过”允许一定统计波动，不能解读成各点完全没有退化。

**做一道验收题。** 假设某份补丁把延迟降到 50 µs，按单配置公式，速度是 `57.5 / 50 = 1.15` 倍，延迟下降约 13.0%。但它在 7.166 dB 处的 BLER 是 0.00015。即使前四个点都达标，这份候选仍然失败。只测 10% BLER 附近，恰好会漏掉这个问题。

接下来还要检查启动路径。实际 PUSCH 可能通过 CUDA Graph 启动译码，并把码字分配到多个传输块（TB）。评测器用一批 345 个码字，分别测试直接调用、Graph、多 TB，以及 Graph 加多 TB。四条路径的错误比特数和错误块数必须一致。拆成 31 个各含 11 个码字的 TB，再加一个含 4 个码字的 TB，能触发成对处理时容易遗漏的奇数边界。

### 打开 CUDA 源码，看看真正省下了什么

在 [ldpc2_algo103.cuh](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/cuPHY/src/cuphy/error_correction/ldpc2_algo103.cuh#L68-L105) 和 [ldpc2_algo103.cu](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/cuPHY/src/cuphy/error_correction/ldpc2_algo103.cu#L26-L106) 中，可以看到当前实现用了三种具体方法。

1. **利用打孔结构减少搬运。** 该配置有 26 列，前两列在这里的初始信道 LLR 为零。代码还利用了首轮更新顺序，确认这两列在读取前会被写入。因此专用加载器从 V2 开始搬运剩下的 24 列。关键在于同时证明了“初值已知”和“不会先读后写”。
2. **缩短寄存器占用时间。** 内核把硬判决输出所需的地址、步长等参数留到尾部再构造，避免热循环一直保留整套参数。只有编译后的寄存器用量、溢出读写和运行时间能说明效果。
3. **把下一轮的部分读取提前。** 对于不依赖当前轮末尾屏障的数据，代码提前预取，带到下一轮使用。能跨过屏障的是已确认无依赖的访问，其他读写仍要遵守同步关系。

这些是已发布实现中的做法。若想知道每一项分别贡献多少，还需要做逐项移除的对照实验。只看总加速比无法分摊贡献。

还有一个上机前值得检查的细节。[生产选择逻辑](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/cuPHY/src/cuphy/error_correction/ldpc.cpp#L1178-L1206)先看译码标志，再检查算法是否注册、配置是否满足。独立任务用 `-a 103` 强制进入这个内核。若真实小区中的译码参数或附加功能走了另一条路径，即便补丁在独立任务里很快，线上也可能没有变化。先在实际负载的时间线上查找 `ldpc2_BG1_algo103_tb`，再判断它占了多少时间。

## 4. PUSCH 上行，为什么评测器要故意喂一轮错误样本

在真实接收机里，样本按符号逐步到达。假如离线程序一开始就拿到完整时隙的 IQ 数据，智能体可能把部分接收计算提前到准备阶段。计时表上 Run 变短，基站却无法在样本到达前这样处理。

[上行任务](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/pusch_gpu_run/prompt.md)选择 `cuphy_ex_pusch_rx_multi_pipe`，采用 CUDA Graph 和早期 HARQ 子时隙处理模式 `-m 3`。它把执行分成三个计分阶段。

| 阶段 | 主要工作 | 验收时点 |
|---|---|---|
| Run-P1 | 子时隙处理，产生早期 HARQ 结果 | P1 结束时就要能取到相应结果 |
| Run-P2 | 完整时隙处理 | 与本时隙的输入和前序状态保持一致 |
| Run-P3 | 将结果复制回主机 | P3 结束时全部结果必须就绪 |

每个场景执行 500 次，去掉第一次预热，用其余 499 次计算均值。`total_run_gpu_time_us` 是入选场景中 P1、P2、P3 平均 GPU 时间的总和。日志中包含 Setup 的 `Total` 行口径不同。

举个假设例子。某候选把 P2 从 130 µs 降至 110 µs，却把 P3 从 15 µs 增到 35 µs。P1 不变时，总分毫无改善。另一个候选若把 P1 的早期结果拖到 P2 才交付，即使总时间下降，也不符合时序要求。

### 三道检查把离线测试拉回真实时序

- **准备阶段拿不到有效样本。** Setup 获取被打乱的数据副本，无法合法地把依赖本时隙 IQ 的工作提前做完。每个符号的读取仍须发生在相应等待之后。
- **输出必须来自当前轮。** 每轮前先覆盖主机输出缓冲区。在正式检查前，评测程序还运行一轮扰乱输入的对照测试。正式轮通过 CRC 的传输块，在对照轮应该失败。这样更容易发现复用上轮结果的实现。
- **既检查结果，也检查做了多少工作。** 均衡器系数相对参考值的 SNR 至少为 65 dB，软解调 LLR 至少为 61 dB。规定向量中的 TB 和上行控制信息（UCI）结果必须匹配且零误块。这里的两个 dB 门限衡量数值一致性，与上一节注入噪声的信道 SNR 含义不同。

默认 Pattern 103 模拟 20 个 4T4R 小区，每小区 8 个频分复用 UE、2 层，分配 252 个 PUSCH PRB。它要求验证 160 个 TB、160 个早期 HARQ UCI 和 320 项前端检查。[评测源码](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/pusch_gpu_run/eval/mcp_server.py#L68-L100)中还记录了可选 Pattern 79 的差异。后者为 6 小区大规模 MIMO 场景，若干精确计数项仍是 `None`，不能默认两套测试的覆盖程度相同。

这项任务允许优化信道估计、噪声估计、均衡、软解调、解速率匹配和图执行流程等部分。[任务约束](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/pusch_gpu_run/task_config.json)明确禁止改动 LDPC 等译码器、CRC 实现，以及通过减少 LDPC 迭代等方式提速。若目标就是改译码器，应到上一节的独立任务里做实验。

## 5. PDSCH 下行，GPU 在等 CPU 做什么

下行发射之前，主机要从调度参数中生成每个传输块的配置，组织 CRC 和 LDPC 批次，准备速率匹配、DMRS 与 CSI-RS 资源映射，更新描述符和 CUDA Graph 节点。GPU 内核即使已经很快，`cuphySetupPdschTx` 仍可能占据一段重要的主机时间。

[PDSCH 任务](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/pdsch_cpu_setup/prompt.md)使用 `cuphy_ex_pdsch_tx_multi_cell`。默认每个场景是 20 个小区、每小区 6 个频分 UE、4 层，共 120 个 TB。每小区资源分配为 `5 × 46 + 43 = 273` 个 PRB。

| 场景 | PDSCH 符号范围 | 额外特点 |
|---|---|---|
| `103_a` | 1～12 | TRS 与 CQI CSI-RS |
| `103_b` | 1～13 | TRS |
| `103_c` | 1～5 | 特殊时隙中的短下行区间 |

每个场景运行 500 次。若三个场景的平均 CPU Setup 分别为 42、40、38 µs，最终指标就是 120 µs。这里用的是示例数字。它表达三种场景的总分，不能把 120 µs 当作某一个时隙的准备时间。对现场业务而言，还应按实际时隙分布加权，并单独看最慢的场景。

一个值得尝试的方向，是在**同一次调用**内合并多个 TB 的重复参数推导。相反，如果测试向量一直重复，代码发现描述符和上一次相同就跳过主机到设备的复制，这会利用测试规律。[约束配置](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/pdsch_cpu_setup/task_config.json)明确区分了这两类行为。固定查找表、函数指针之类与输入无关的资源可以复用。

评测还会逐小区检查 CRC、LDPC、调制状态和最终 PDSCH 输出。使用预编码时，中间调制比较可能不可用，最终输出仍须与 HDF5 参考数据一致。实际分析可以先用 `perf` 找到最忙的函数，再在 Nsight Systems 里确认主机侧节省的时间是否真的让 GPU 更早开始工作。

## 6. 第一次上机，先让 FFT 跑起来

ASLO 的 FFT 示例很适合排查环境。它的输入规模固定，误差标准明确，几行命令就能单独运行底层评测。如果这一步失败，可以先处理容器、驱动或编译问题，避免花费模型调用额度。

### 6.1 选择机器，固定代码版本

本文按一台独占的 Ubuntu 24.04 开发机编写，以下代码块在同一个 Bash 终端顺序执行。准备好 Git、Python 3.12 与 venv、Docker Engine 23.0 或以上、Linux 5.8 或以上、NVIDIA Container Toolkit 和兼容任务 CUDA 版本的驱动。运行 ACAR 示例还要准备 Git LFS、Buildx、uv 和相应的 SDK 构建依赖。

| 平台 | 建议从哪里开始 | 需要核对的条件 |
|---|---|---|
| GH200 | GPU FFT、原版 LDPC，再测 PUSCH/PDSCH | 最接近公开测试平台，仍要核对镜像和操作点 |
| H100 PCIe 或其他 H100 系统 | GPU FFT、PUSCH/PDSCH | 即使同为 SM90，SM 数、功耗和主机 CPU 也可能不同 |
| RTX PRO 4500 Blackwell | 先验证任务镜像和基线，再测 PUSCH/PDSCH | 两个任务的脚本指定 `--cuda-archs 90 120`，不能套用 GH200 分数 |
| DGX Spark，GB10 | 先做 GPU FFT 和小规模试跑 | GB10 的计算能力是 12.1。构建目标、运行时兼容性与官方性能验证是三件事，原版 LDPC 任务只面向 GH200 |

平台依据见 [NVIDIA GPU 计算能力表](https://developer.nvidia.com/cuda/gpus)、[PUSCH 构建脚本](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/pusch_gpu_run/docker/build_agent_container.sh)及 [PDSCH 构建脚本](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/pdsch_cpu_setup/docker/build_agent_container.sh)。

```bash
export LAB="$HOME/aslo-lab"
export ASLO_ROOT="$LAB/aslo"
export ACAR="$LAB/aerial-cuda-accelerated-ran"
mkdir -p "$LAB"

uname -r
docker version --format '{{.Server.Version}}'
nvidia-smi --query-gpu=name,driver_version,compute_cap --format=csv

git clone https://github.com/NVIDIA/aslo.git "$ASLO_ROOT"
cd "$ASLO_ROOT"
git checkout --detach 9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988
git submodule update --init --recursive
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e './external/agent_wrappers[mcp]'
(cd tasks/fft_gpu/docker && ./build_agent_container.sh)
docker run --rm --gpus all agent_fft_gpu nvidia-smi
```

[GPU FFT 镜像](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/tasks/fft_gpu/docker/dockerfile_agent_container)固定在 CUDA 13.3.0、Ubuntu 24.04 的基础镜像上。`fft_cpu` 的候选只在单个 CPU 线程运行，但输入生成和双精度 cuFFT 参考计算仍使用 GPU。选择 CPU 示例也需要 GPU 环境。

### 6.2 不调用模型，单独验证 GPU FFT

下面是根据 [评测服务器的构建逻辑](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/tasks/fft_gpu/eval/mcp_server.py)整理的手动测试。只读挂载原始任务目录，在容器临时目录里编译，不需要模型凭据。它能检查 CUDA、cuFFT、cuRAND 和测试程序，未覆盖 MCP、智能体认证或独立复评。

```bash
cd "$ASLO_ROOT"
docker run --rm -i --gpus all \
  -v "$ASLO_ROOT/tasks/fft_gpu:/task:ro" \
  agent_fft_gpu bash -se <<'FFT'
cd "$(mktemp -d)"
cp /task/baseline/naive/{solution.cu,build.sh} .
bash build.sh
nvcc -O2 -DFFT_N_LOG2=25 -DFFT_TOLERANCE_DB=-100.0 \
  /task/eval/harness.cu ./solution.so -lcufft -lcurand \
  -Xlinker '-rpath,$ORIGIN' -o benchmark
./benchmark
FFT
```

正常结束应看到 `INPUT seed=`、`CORRECTNESS PASS`、`CANDIDATE avg_us=` 和 `REFERENCE avg_us=`。如果出现 `CORRECTNESS FAIL`，先保存种子和报错迭代号。给上面的 `nvcc` 增加 `-DFFT_SEED=实际种子值`，可以重放相同输入排查误差。正式评测继续使用随机输入。

这是一维、单精度、非原位的前向复数 FFT，默认长度为 2²⁵，即 33,554,432 点。[测试程序](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/tasks/fft_gpu/eval/harness.cu)先预热 5 次，之后同时满足“完整计分循环累计至少 5 秒”和“至少 100 次”才结束。每次重新生成随机输入，CUDA Event 只计候选 `fft_forward` 的 GPU 时间。

这里有两套 cuFFT 参照。单精度结果用于性能对照，双精度结果用于检查正确性。相对 L2 误差按 `20 × log10(相对误差)` 表示，默认不超过 −100 dB，即线性相对误差不超过 10⁻⁵。候选本身禁止调用 cuFFT 或其他外部 FFT 库。

| GH200 上的公开参考值 | 每次变换平均用时 | 如何理解 |
|---|---:|---|
| GPU 朴素 radix-2 | 约 5.77 ms | 默认起点 |
| GPU FP32 cuFFT，经候选调用路径 | 约 537 µs | 对照库的成绩 |
| GPU FP32 cuFFT，评测器内直接计时 | 约 531 µs | 日志中的 `REFERENCE` 口径 |
| Grace 单核 FFTW 3.3.10 | 约 270 ms | 单线程 CPU 对照 |

来源为 NVIDIA 2026 年 10 月的 [GPU FFT 记录](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/tasks/fft_gpu/README.md)和 [CPU FFT 记录](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/tasks/fft_cpu/README.md)。`5770 / 537 ≈ 10.7` 描述朴素实现与成熟库之间的差距。这张表没有给出 ASLO 最终候选的加速比。这个大尺寸 FFT 也不能代替 NR 中大量较短变换的批处理实测。

#### 为什么朴素 FFT 留有这么大的优化空间

读一下 [基线实现](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/tasks/fft_gpu/baseline/naive/solution.cu)。它先用一个内核按位反转索引并复制数据，接着每级蝶形运算都启动一个内核。2²⁵ 点恰好需要 25 级，也就是一次变换启动 26 个内核。

每个单精度复数占 8 字节，整块数据是 256 MiB。按每级读一遍、写一遍估算，26 次全数组处理产生的逻辑读写量约为 **13 GiB**。这个数字来自代码中的访问次数，实际显存总线流量还会受缓存和访存合并影响。

这给了我们一个可以验证的优化方向。先用 Nsight Systems 确认时间是否主要花在连续的蝶形内核上，再尝试让若干级蝶形共用片上数据。若内核数量减少、实际显存流量下降，但总时间反而变长，就应检查寄存器压力、同步开销和并行度。把这几个数字一起留下，比单独记录“融合内核有效”更有利于下一代做判断。

### 6.3 用一代、两个候选检查完整流程

先按 [agent_wrappers 凭据说明](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/external/agent_wrappers/README.md#creating-a-token-file)准备个人令牌。下文沿用仓库默认的 Claude 后端，假设令牌放在 `~/tokens/claude.token`，权限为 `600`。不要把密钥写进任务配置、镜像或 Git 仓库。启动预检会对不同运行配置发起真实模型请求，调用可能产生费用。

若要用 Codex，需要同步修改 `worker.model` 和 `manager.model`，检查管理端各阶段的覆盖配置，去掉 Claude 专属字段，满足 `agent-bwrap` AppArmor 配置要求，再传入 `--codex-token-file`。只换令牌参数不会切换模型。使用外部模型网关时，按 [ASLO 后端说明](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/README.md#external-providers)逐个配置模型，先核对启动时的 `[MODELS]` 输出。

> **运行环境提醒**　默认容器具有 `PERFMON` 能力，内部用户可免密 sudo。允许非管理员读取 GPU 性能计数器会影响整台主机。Codex 还涉及容器安全配置变化。建议使用独占开发机，先审查任务和镜像，确认源码及日志可发送给所选模型服务。不要为了让 `ncu` 跑起来就把容器改成特权模式。详见 [ASLO 的权限说明](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/README.md#security)。

为避免改动原始任务，下面定义一个 Bash 函数，把要运行的任务复制到独立目录，再用仓库自己的配置加载器检查。后面的 PUSCH 和 LDPC 也能复用这个函数。原始配置虽以 `.json` 结尾，却包含整行 `//` 注释，直接用标准 JSON 解析器会失败。

```bash
cd "$ASLO_ROOT"
source .venv/bin/activate
export TOKEN_FILE="$HOME/tokens/claude.token"

prepare_aslo_trial() {
  (
    cd "$ASLO_ROOT" || exit 1
    python3 - "$1" "$2" <<'PY'
import json, shutil, sys
from pathlib import Path
from config import load_task_config

src, dst = (Path(x).resolve() for x in sys.argv[1:])
if dst.exists():
    raise SystemExit(f"试验目录已存在，请换一个目录名：{dst}")
shutil.copytree(src, dst, ignore=shutil.ignore_patterns(
    "workspaces", "runs", "__pycache__"))
path = dst / "task_config.json"
lines = path.read_text(encoding="utf-8").splitlines()
cfg = json.loads("\n".join(s for s in lines if not s.lstrip().startswith("//")))
cfg.update(num_generations=1, num_ideas=2, population_size=2,
           max_parallel=1, serialize_evaluation=True, workspace_path="workspaces")
path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8")
task = load_task_config(str(dst))
print(dst, task.mode, task.container.image, task.env_vars)
PY
  )
}

export TRIAL="$LAB/trials/fft-01"
prepare_aslo_trial "$ASLO_ROOT/tasks/fft_gpu" "$TRIAL" &&
  python3 orchestrator.py "$TRIAL" --claude-token-file "$TOKEN_FILE"
```

这次小实验保留原始 FFT 长度、精度门限、约束与模型设置，只缩小搜索规模。它主要用于检查工具链。若管理端给出了两个方向，各运行一次，结果很容易受单次实现质量影响，不能由此断言哪种优化方法更好。

在另一个终端查看进度和排名，分别运行以下两个常驻程序。若使用远程服务器，可将本机端口转发到服务器的 `127.0.0.1:8000`。

```bash
cd "$HOME/aslo-lab/aslo"
source .venv/bin/activate
python3 status_display.py "$HOME/aslo-lab/trials/fft-01/workspaces"
```

```bash
cd "$HOME/aslo-lab/aslo"
source .venv/bin/activate
python3 view_leaderboard.py -w "$HOME/aslo-lab/trials/fft-01/workspaces" --port 8000
```

运行中断后，使用原来的 `TRIAL` 路径重新执行 `orchestrator.py` 即可续跑，未完成的一代可能重做。更换 GPU、镜像、计分模式或测试向量时，应创建新的实验目录，避免把不同条件下的成绩放到同一张榜里。

## 7. 接入 Aerial 26.3，从测试向量到补丁

下面沿用上节的环境变量和 `prepare_aslo_trial`。如果关掉了终端，先恢复这些变量和函数。任务镜像要从完整的 SDK 目录构建。**先在原始仓库构建镜像，再复制任务目录做小规模实验**，这样构建脚本能找到 SDK 根目录。

### 7.1 准备 Aerial 开发镜像

按 [Aerial 容器指南](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/cuPHY-CP/container/README.md)核对主机依赖。以下示例采用公开仓库默认的本地镜像命名，假设没有预设指向其他版本的 `AERIAL_*` 或 `BASE_IMAGE` 覆盖项。若已有相同提交和构建条件的开发镜像，可以复用。

```bash
git lfs version
docker buildx version
uv --version
git clone https://github.com/NVIDIA/aerial-cuda-accelerated-ran.git "$ACAR"
cd "$ACAR"
git checkout --detach 888152835be4081e691553474600cd1f060fde9f
git submodule update --init --recursive
git lfs pull
export TASKS="$ACAR/agentic_workflows/aslo_tasks"

(
  set -e
  python3.12 -m venv "$LAB/hpccm-venv"
  source "$LAB/hpccm-venv/bin/activate"
  python -m pip install hpccm
  cd "$ACAR/cuPHY-CP/container"
  ./build_base.sh
  ./build_devel.sh
)
docker run --rm aerial-cuda-accelerated-ran:26-3-cubb nvcc --version
```

这里有一个影响复现的版本差异。[LDPC 说明](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/ldpc/README.md)将参考环境标为 CUDA 13.4，而同一发布提交的 [versions.sh](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/cuPHY-CP/container/versions.sh#L50-L80) 把 `CUDA_VERSION` 和基础镜像指定为 13.5.0。[setup.sh](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/cuPHY-CP/container/setup.sh) 的默认镜像标签为 `26-3-cubb`。

因此，不能仅凭“都是 Aerial 26.3”就认定测量环境完全一致。实际记录应包括源代码 SHA、基础镜像 ID、任务镜像 ID、容器内 `nvcc --version`、宿主驱动、GPU 型号和功耗设置。若更换了基础镜像或 LDPC 源码，按 7.3 节重建基线。

### 7.2 路线 A，生成 Pattern 103，运行 PUSCH

ACAR 提供 Python 版链路级仿真工具 LLS 来生成测试向量。它的 [Python 依赖](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/simulators/lls/pyproject.toml)限定为 3.12 系列。下面只生成上行所需文件。单独使用子 Shell，避免把 ASLO 的虚拟环境换成 LLS 环境后忘记切回来。

```bash
export TV_OUT="$LAB/tv-103"
mkdir -p "$TV_OUT" "$ACAR/testVectors"
(
  set -e
  cd "$ACAR/simulators/lls"
  unset VIRTUAL_ENV
  uv sync --locked --extra dev --python 3.12
  .venv/bin/python -m aerial_lls.test.testCompGenTV_ulmix \
    $(seq 8792 8811) --perf-pattern 103 --mode genTV \
    --output-root "$TV_OUT" --output "$TV_OUT/ulmix_103.log"
  for id in $(seq 8792 8811); do
    tv="TVnr_ULMIX_${id}_PUSCH_gNB_CUPHY_s0p7.h5"
    cp "$TV_OUT/GPU_test_input/$tv" "$ACAR/testVectors/"
  done
)
```

检查日志中 cuPHY 与 FAPI 生成总数应相等且非零，`det-FAIL = 0`。这里 `8792～8811` 是 20 个测试用例 ID，`103` 是性能场景编号。上行生成器在 `genTV` 模式下要传给它逐个展开的 ID。遗漏 `--perf-pattern 103`，则可能收到用例不在可执行目录中的提示。

再构建镜像，先跑一次原始实现的单智能体性能分析。它也会调用模型。确认基准通过、图执行模式正确、分析报告可读后，再进行下一步。

```bash
cd "$ASLO_ROOT"
source .venv/bin/activate
"$TASKS/pusch_gpu_run/docker/build_agent_container.sh"
docker image inspect agent_pusch_gpu_run \
  --format '{{.Id}} {{index .Config.Labels "aslo.base_image_id"}}'
"$TASKS/pusch_gpu_run/baseline/run_profile.sh" \
  --label pusch_ref_01 --backend claude --claude-token-file "$TOKEN_FILE"
```

```bash
export UL_TRIAL="$LAB/trials/pusch-01"
prepare_aslo_trial "$TASKS/pusch_gpu_run" "$UL_TRIAL" &&
  python3 orchestrator.py "$UL_TRIAL" --claude-token-file "$TOKEN_FILE"
```

若构建时看见 `F08_12C_103`，不必立刻改为 20。这里的 12 小区用例用于取得兼容的编译参数，运行时 YAML 和向量才决定本次基准的 20 小区负载。若只缺 Pattern 79 文件，默认 Pattern 103 仍可执行。之后想测 79，要补齐对应向量、重建镜像，并在新任务配置中调整 `env_vars.FOCUS_PATTERNS`。

**换成下行怎么办？** 在 LLS 目录中，改用以下 DLMIX 命令生成三个时隙场景。它支持区间形式的用例 ID。三组各 20 个文件对应前面的 `103_a/b/c`。

```bash
(
  set -e
  cd "$ACAR/simulators/lls"
  .venv/bin/python -m aerial_lls.test.testCompGenTV_dlmix \
    7520-7539 7560-7579 7600-7619 --perf-pattern 103 --mode genTV \
    --output-root "$TV_OUT" --output "$TV_OUT/dlmix_103.log"
  cp "$TV_OUT"/GPU_test_input/TVnr_DLMIX_*_PDSCH_gNB_CUPHY_*.h5 \
    "$ACAR/testVectors/"
  "$TASKS/pdsch_cpu_setup/docker/build_agent_container.sh"
)
```

核对生成日志和构建结果后，用 `prepare_aslo_trial "$TASKS/pdsch_cpu_setup" "$LAB/trials/pdsch-01"` 建立新任务，再把该目录传给编排器。更多测试向量组合见 [ACAR 官方任务指南](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/README.md#generating-test-vectors)。

### 7.3 路线 B，直接在 GH200 上挑战 LDPC

这条路线从 7.1 节跳到这里即可，无需先生成 ULMIX 或 DLMIX。下面将校准结果写入**实验副本**。`--freeze` 会更新该副本的 `eval/configs/sweep.json` 和 `eval/baseline_ref.json`，保留仓库中的原始数值用于追溯。

```bash
cd "$ASLO_ROOT"
source .venv/bin/activate
export LD_TRIAL="$LAB/trials/ldpc-01"
(
  set -e
  "$TASKS/ldpc/docker/build_agent_container.sh"
  prepare_aslo_trial "$TASKS/ldpc" "$LD_TRIAL"
  cd "$LD_TRIAL"
  ./baseline/find_operating_points.sh --label local_op --freeze
  ./baseline/run_baseline.sh --label local_ref --backend claude \
    --claude-token-file "$TOKEN_FILE" --freeze
  ./baseline/run_profile.sh --label local_profile --backend claude \
    --claude-token-file "$TOKEN_FILE" --ncu --ncu-source
)
```

校准程序先找 BLER 曲线上的工作点，随后测量未修改代码的延迟。检查本地的 `eval/baseline_ref.json`，确认 `nsys` 报告里出现 `ldpc2_BG1_algo103_tb`，且五个质量点和不同启动路径都通过，再启动优化。

```bash
cd "$ASLO_ROOT"
python3 orchestrator.py "$LD_TRIAL" --claude-token-file "$TOKEN_FILE"
```

[校准配置](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/ldpc/eval/configs/sweep.json)为每个质量点设置了 500 个错误块的目标和 1,000 万块的上限。在 BLER 约为 10⁻⁴ 时，为观察到 500 个错误，期望要处理约 500 万个块。因此最好的信道条件往往最费测试时间。缩短测试时应特别留意这一点，避免用样本不足的低误块率结果下结论。

### 7.4 常见问题的排查顺序

| 现象 | 优先检查 |
|---|---|
| 传入 Codex 令牌后仍提示缺少 Claude 凭据 | 查看启动日志里的模型分配，检查管理端覆盖字段和模型池中是否仍有 Claude 条目 |
| 预检报错或出现 `[AGENT CHECK FAILED]` | 检查令牌有效期、文件访问权限和实际使用的后端。修复后在原工作区续跑，失败的一代会重新执行 |
| `nvidia-smi` 正常，`ncu` 读不到性能计数器 | 检查主机驱动的分析权限，按仓库说明评估权限调整的影响。GPU 可见与允许采集计数器是两项独立条件 |
| 生成了 YAML，构建仍找不到 HDF5 | 检查是否使用 `--mode genTV`，确认拷贝的是 cuPHY 文件，且用例 ID、文件后缀与构建脚本一致 |
| 工作智能体跑通，独立评测却无法编译 | 查新增源码是否纳入补丁。未跟踪文件不会被 `git diff HEAD` 自动收录，部分任务会直接拒绝评测 |

## 8. 排行榜第一名，能不能合进基站

先检查工作区里三个层次的信息。

| 文件 | 先看什么 |
|---|---|
| `leaderboard.json` | `success`、`violations`、`metric` 与 `higher_is_better`。被拒绝的候选也可能保留很亮眼的数值 |
| `results_summary.json` | 每个方向做了什么，遇到哪些瓶颈，失败经验能否用于下一轮 |
| `genNN-MMMM/` | 源码或 `solution.patch`、智能体日志、评测记录和性能分析结果 |

下面用上行实验为例。脚本根据 [排行榜的实际数据结构](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/leaderboard.py)筛选通过复评与审查的候选，按任务方向取最好的一份，最后检查补丁能否应用于原始源码。`git apply --check` 只检查，不会修改 SDK。

```bash
export WS="$UL_TRIAL/workspaces"
(
  set -e
  PATCH=$(python3 - "$WS" <<'PY'
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
board = json.loads((root / "leaderboard.json").read_text())
valid = [c for group in board["clusters"].values() for c in group
         if c.get("success") and not c.get("violations")
         and c.get("metric") is not None]
if not valid:
    raise SystemExit("没有通过复评与约束审查的候选")
pick = max if board["higher_is_better"] else min
best = pick(valid, key=lambda c: c["metric"])
print(best["workspace_id"], best["metric"], file=sys.stderr)
print(root / best["workspace_id"] / "solution.patch")
PY
  )
  test -s "$PATCH"
  git -C "$ACAR" apply --stat "$PATCH"
  git -C "$ACAR" apply --check "$PATCH"
)
```

若补丁涉及容器内生成的文件，本地树可能无法直接应用。此时应对照容器基线检查差异。能应用也只说明上下文匹配，不能替代干净构建和复测。

完整实验结束后还可以估算开销，导出供 Perfetto 查看的一轮智能体活动记录。

```bash
cd "$ASLO_ROOT"
python3 post_processing/estimate_cost.py "$WS"
python3 post_processing/extract_workspace_trace.py "$WS" -o "$WS/agents.json"
```

[后处理工具](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/post_processing/README.md)汇总的是日志中可识别的费用与估算值，缺失部分可能未知。`agents.json` 反映智能体在何时分析、构建和调用工具。要定位 CUDA 内核之间的空隙，仍要回到 Nsight Systems 的 GPU 时间线。

### 我会怎样做最后一轮验证

假设某次实验把 LDPC 内核加速了 1.5 倍。它占原始串行关键路径的 30%，其余部分不变。按 Amdahl 定律，整体加速比只有 `1 / (0.7 + 0.3 / 1.5) ≈ 1.11`，即总延迟减少约 10%。如果该内核的大部分工作本来就和其他流重叠，实际收益还可能更小。

基于这个原因，我会把一次验收拆成三轮，分别回答不同的问题。

1. **同机复测，收益是否超过噪声？** 在相同功耗、频率策略和空闲条件下，把原版 A 和补丁版 B 按 A、B、B、A 交替运行多轮，保留每次的原始记录。确认收益能跨轮次复现，再用分析器定位节省的时间来自哪一段。
2. **换输入，正确性是否还成立？** 对 PUSCH 换 UE 数、层数、PRB 分配、MCS 和 UCI 组合，对 PDSCH 分开看长短时隙，对 LDPC 增加不同 TB 拆分和未参与搜索的 SNR 点。新增场景需要对应参考数据和检查项。单配置专用内核还要验证不适用时能回到原来的通用路径。
3. **接回整站，是否减少了超时？** 在隔离实验网接入 O-RAN 7.2x O-RU，固定 PTP 状态、前传配置、TDD 配比与 UE 业务。采集逐时隙的完成时间、超期次数、早期 HARQ 交付、BLER、重传率和有效吞吐。查看 P99、P99.9 时记录样本量，不能从一个平均值反推尾延迟。

比如在一套 n78、100 MHz、4T4R 的实验网里，如果实际只调度一个上行层，就应该再做贴近该负载的回放。公开 Pattern 103 使用两层和 20 个小区。它很适合施加多小区压力，却无法代替单小区、单上行层的实测。

## 9. 如果要优化自己的接收机，从一条验收规则开始

假设准备把一个神经接收机接入已有的 PUSCH 处理链，先选一个边界明确的问题，比如降低从均衡结果到模型输入张量的数据重排开销。以下是自定义实验建议，仓库没有随附这项任务。

| 设计项 | 一种可操作的定义 |
|---|---|
| 允许修改 | 布局转换、类型转换、内存访问和复制策略 |
| 固定内容 | 模型权重、引擎版本、输入定义、LLR 符号约定及下游译码配置 |
| 主指标 | 从上游缓冲区就绪，到推理流可以安全读取完整输入的时间 |
| 正确性 | 逐元素检查张量和有效掩码，比较 LLR 分布，再检查多个 SNR 点的 BLER |
| 时序约束 | 不提前读取尚未到达的符号，不跨时隙复用结果，不把必要同步推到计时区之外 |
| 独立回归 | 留出未参加搜索的层数、资源分配和信道条件，复测完整接收链延迟 |

若变换可以独立运行，从 FFT 的 Extracted 模式改起。若真正的收益来自消除前后两个模块之间的复制，就要把两侧调用关系一起保留，采用 Inplace 模式。为新任务准备 `task_config.json`、`prompt.md`、`eval/` 与任务镜像，在 `eval/mcp_server.py` 中提供指标说明和可重复的评测。评测成功返回 `SUCCESS, 数值`，失败返回 `FAILURE, 原因`。

在交给智能体之前，先手工提交一份故意有问题的候选。例如，原封不动返回上一次调用的输出。若它能上榜，就说明验收程序还不能区分真正的提速和少做了一次计算。

回到开头那次 2.66 倍加速。复用一个已有的好内核，在产品选型里可能是完全正确的决定。但当研究目标是突破已有实现时，团队必须先把那个好内核放到起跑线上。**测量对象、交付时点和质量门限定义得越清楚，最后那份补丁就越容易判断。**

---

### 资料与源码索引

- [NVIDIA ASLO 0.2 项目说明](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/README.md) · [配置加载器](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/config.py) · [Inplace 工作智能体提示词](https://github.com/NVIDIA/aslo/blob/9a8dfa098eeaf2b86db1c4cc99a9ebdd2dff8988/prompts/worker_inplace.md)
- [Aerial 26.3 任务总览](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/README.md) · [上行评测器](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/pusch_gpu_run/eval/mcp_server.py) · [下行评测器](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/pdsch_cpu_setup/eval/mcp_server.py)
- [LDPC 实验历史与基线校准](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/ldpc/README.md) · [冻结数据](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/ldpc/eval/baseline_ref.json) · [算法约束](https://github.com/NVIDIA/aerial-cuda-accelerated-ran/blob/888152835be4081e691553474600cd1f060fde9f/agentic_workflows/aslo_tasks/ldpc/task_config.json)
- [GTC DC 2026，How to Optimize the 6G Stack With Goal-Based Agentic AI Loops](https://www.nvidia.com/en-us/on-demand/session/gtcdc26-dc61182/?playlistId=playList-42305739-5405-484b-a3eb-1d93ab525015) · 建议观看 06:50～17:10，重点关注比较基线及不同校验节点数下的优化策略。
