# 决策 0004 附属证据：重构性能验证

本文件归属[决策 0004](../0004-model-compute-boundary.md)，保存该重构的性能验证依据、测量过程和复现条件。当前项目能力与验收状态见[仓库现状](../../docs/status.md)及[当前快照](../../evidence/current.json)。

## 代码变更范围

主体重构提交为 `ce262c1`（`refactor: isolate model compute and storage boundaries`），性能比较使用重构前 `5adc015` 为基线。模型从直接使用 MLX 数组和算子改为调用项目 Tensor API，MLX 实现集中到 `src/compute/mlx/`；同时分离模型配置、制品加载与请求状态，将写入会话归入 storage。模型数学顺序、固定权重与独立参考路径保持不变。

下面前两项是针对同一次重构的重复测量。

## 已执行的测量

所有测量使用 Apple M4、固定 SDK 与 Qwen3.5-4B 制品、22-token 输入，分块为 0/1/3；无详细中间观测，每个进程预热两次、测量五次。先取进程内中位数，再跨独立进程汇总；AB/BA 交替执行。

| 测量 | 比较对象 | 规模 | prefill 中位数比值变化，按分块 0/1/3 |
| --- | --- | --- | --- |
| 初次比较（2026-11-13） | 重构前与重构后 | 42 个进程、210 次测量 | −1.86%、+6.75%、+32.26% |
| 重复比较（2026-11-14） | 同一重构前后代码，在较低观测负载下复测 | 42 个进程、210 次测量 | −0.74%、+1.74%、−0.23% |
| 同版本控制（2026-11-14） | 两个位置均运行同一重构后二进制 | 24 个进程、120 次测量 | +4.73%、+24.10%、−4.21% |

三项测量的输出 token 均为 `[17, 248046]`，最终 offset 为 23。两次版本比较的资源中位数变化小于 0.24%，同版本控制小于 0.15%。这些结果限于该短负载。

初次比较的分块 3，按执行顺序分层后的逐对 prefill 比值中位数为 AB 0.984、BA 1.338；重复比较为 AB 0.951、BA 1.041。同版本控制的逐对 prefill 比值范围为 0.641–3.020。数据没有删点；这些观察提示测量存在较大波动，不能证明其根因、解释历史差异或排除实现回归，也不能用来设定验收容差。

## 证据与复现边界

[归档证据 JSON](performance-evidence.json) 保留迁移时的原始验证时间、源码清单、环境、构建与二进制身份、测量协议、分布和逐对统计、失败记录及审查结果；未重新标记为本次验证。归档来源包括提交 `9cb498b` 的测量记录及其后的未提交同版本控制结果。

原始大产物仍在 `runs/boundary-benchmark/`、`runs/boundary-benchmark-rerun-metal-20261114/` 和 `runs/boundary-control-after/`。可清理的 runs 日志不是唯一小型证据来源。测量后工具说明的文档整理改变了工作区文件摘要；冻结来源收据仍描述当时的文件，复测须按工具要求准备新目录，不修改旧收据来适配当前工作区。

本附件不改变性能验收标准或 D5 前置要求。实测表明耗时差异受测量波动影响；“尚未对重构耗时影响形成可靠结论”属于验收判断，不等同于已发现性能回归，也不要求解释所有系统波动。通用计时原理见[学习笔记](../../learning/topics/fixed-model-numerical-validation.html#performance-measurement)。

## 复现工具与测量协议

[benchmark.cpp](../../tools/numerical_validation/qwen35/benchmark.cpp) 是无中间观测、无张量导出的原生 worker，直接调用模型主路径。[benchmark.py](../../tools/numerical_validation/qwen35/benchmark.py) 冻结重构前 `5adc015` 和当前工作区的构建输入，生成来源收据，分别构建后串行交替运行。历史副本仅增加测量目标，并将同一 worker 中的 Tensor、切片、宿主读取和峰值查询改写成当时的 API 拼写；不修改历史模型、算子或正式工作区，不复制权重，不导入 research 或 tests。

准备和两份 Release 构建按 512 MiB 新增峰值预检；完整模型运行按 64 MiB 小型报告峰值预检，每个 worker 再调用正式资源模块检查。任何阶段不满足卷空间安全线时拒绝。该估算不包括新下载模型或新建工具环境，本流程要求固定 SDK 与活动制品已经存在；仍需阶段性盘点项目总占用。

空间满足规则后，从项目根依次执行：

```sh
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py prepare
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py build
.venv/bin/python -c 'import json; from pathlib import Path; d=json.loads(Path("evidence/current.json").read_text()); Path("runs/boundary-benchmark/d4-input.json").write_text(json.dumps({"tokens": d["d4_model_validation"]["input"]["token_ids"]}))'
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py run \
  --input runs/boundary-benchmark/d4-input.json
```

`prepare` 要求输出目录不存在；已有结果不会覆盖。源码变化后必须使用新的 `--directory runs/其他目录`，并对三个阶段使用同一目录；冻结源码、已构建二进制或 SDK 身份变化均拒绝继续。`build` 只构建测量目标，关闭测试，固定 Release、Apple Clang、SDK 和 Python 路径；配置不改变日常构建目录及根编译数据库链接。输入是显式准备的 1–128 个 token IDs，上面的示例沿用 D4 已验收输入，不读取评估候选 test。运行不会重新分词或下载模型。

默认三种分块 0/1/3，各运行七对独立进程，每对按 AB/BA 交替顺序执行。每个 worker 加载一份模型，先执行两次完整请求预热，再测五次；每次请求都重建空缓存。分块结束和每步解码后显式求值 logits 与全部混合缓存；最后预测位置的物化属于 prefill。最多生成八个 token，遇 EOS 停止；末个预测 token 不再送入模型。生成 IDs 和最终 offset 必须在相同分块的版本及重复间一致，不能据此替代 D4 张量数值对照。

报告为 `runs/boundary-benchmark/report.json`，包含每次加载、prefill、decode、请求耗时、MLX 峰值与 RSS、进程启动前系统负载、来源、构建命令和身份。时间先取每个进程五次请求的中位数，再跨独立进程报告中位数、最小值、最大值和 after/before 比值，避免把进程内部重复当独立样本。MLX 稳态峰值在预热请求销毁后重置，包含驻留权重与 allocator 缓存；另外保留初始化/预热阶段峰值和两个阶段的总体峰值，避免忽略启动开销；macOS RSS 是进程生命周期高水位，包含加载及预热。加载时间包含制品校验和加载调用，不承诺冷文件缓存；短 EOS 输入的 decode 也不代表长生成吞吐。

每个 worker 有 90 秒超时，异常或中断时终止并回收；已完成进程的记录逐次原子写入。中断报告标为 interrupted，失败标为 failed，均无成功汇总；重跑需要新目录，不把部分结果当完整对照。完整测量只产生 `measurement_complete_review_required`，须结合重复数据评估耗时、内存差异及其不确定性，再判断决策 0004 的验收状态。当前验收结论与适用边界见[仓库现状](../../docs/status.md)和[证据快照](../../evidence/current.json)。


### 同版本测量对照

若逐对结果受执行顺序影响，可在新的准备目录使用 `run --comparison after-after`
或 `run --comparison before-before`，使两个测量位置调用同一份已核验的二进制。
默认 `before-after` 保持重构对照主路径。报告记录 `binary_assignments`，仍核验冻结源码、
构建、SDK、输入和生成一致性；`before`/`after` 在同版本对照中仅表示 A/B 测量位置，
不能解释为两个代码版本。每种分块的 `paired_timing` 保留全部逐对比值，并按 AB/BA
顺序分别汇总，不删点；比值先取每个 worker 的请求中位数再配对。

例如，完成上面的 prepare/build 并准备输入后，在尚无 report.json 的同一新目录运行：

```sh
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py run \
  --directory runs/boundary-control-after --comparison after-after --repetitions 4 \
  --input runs/boundary-benchmark/d4-input.json
```

四对使两种顺序各有两对，三种分块共 24 个独立进程、120 次测量。
同版本对照用于观察当前测量方法的波动，不能单独解释历史波动成因，也不能替代重构前后验收。

## 前向调用与显式求值的诊断计时

`run --timing-breakdown` 显式开启诊断，默认关闭。在每条 prefill 中分别累计每个 `model.forward` 调用和紧随其后的 `compute::eval(logits + caches)` 的墙钟时间与进程 CPU 时间，并保存调用次数及整个 prefill 的进程 CPU 时间。最终 logits 拼接、切片与求值仍属于原有 prefill 总时间，但不计入这两项累计；缓存枚举、计时开销等也位于剩余部分。解码协议不变。

进程 CPU 时间由 `getrusage(RUSAGE_SELF)` 的 user+system 累计值求差，包含进程所有线程。前向调用区段反映模型调用侧开销，显式求值区段包含调度、执行与等待；这些字段不能分解出纯 GPU kernel 时间，也不能由墙钟减 CPU 直接得到 GPU 时间。诊断本身增加计时开销，结果不充当无观测性能验收基线。

源码、SDK 与制品固定后，在新目录依次准备、构建并运行，例如：

```sh
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py prepare --directory runs/boundary-timing-breakdown
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py build --directory runs/boundary-timing-breakdown
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py run \
  --directory runs/boundary-timing-breakdown --timing-breakdown --repetitions 4 \
  --input runs/boundary-benchmark/d4-input.json
```

示例输入沿用前面已准备的固定 D4 token 文件。四对覆盖三个分块，共 24 个独立进程、120 次测量；AB/BA 各两对。Python 驱动核验诊断模式、调用数和非负有限计时，仍执行来源、输出及进度核对。开始前沿用相同空间预检，每个 worker 仍有超时并在退出时释放资源。

### 分段计时实测

2026-11-14，以上命令完成两份隔离 Release 构建与四对重复测量，24 个进程、120 次测量全部完成；输出均为 `[17, 248046]`、offset 23。另用六个独立进程检查两版本、三种分块的默认模式，每个进程一次预热、一次测量；默认关闭分段计时，输出/进度一致且没有分段结果字段。该检查不承担数值张量对照或性能基线职责。

下表先取各进程内部五次请求的中位数，再跨四个独立进程取中位数。各指标分别汇总，不要求这些中位数相加恰等于总计。

| 分块 | 前向调用 CPU，旧/新（ms） | 显式求值墙钟，旧/新（ms） | 整个 prefill 墙钟，旧/新（ms） |
| --- | --- | --- | --- |
| 完整输入 | 0.619 / 0.698 | 94.738 / 94.454 | 95.400 / 95.210 |
| 逐 token | 13.267 / 24.509 | 644.260 / 641.322 | 666.368 / 662.628 |
| 每 3 token | 7.274 / 4.991 | 237.926 / 236.726 | 245.465 / 241.986 |

显式求值区段占主要 prefill 耗时。逐 token 模式的前向 CPU 时间在新版本上增加，但四个进程分别约为旧版 `[12.861, 13.232, 20.084, 13.302]` ms、新版 `[15.172, 35.267, 13.631, 33.846]` ms；每 3 token 的方向又相反。完整输入的新版本前向 CPU 增量约 0.079 ms。这里既保留额外 CPU 开销的观察，也保留进程间离散，尚未量化稳定的接口开销；整个 prefill 墙钟的接近不能抵消 CPU 观察，也不能解释过去的大幅波动。

[分段计时证据](timing-breakdown-evidence.json) 保存冻结来源与构建身份、全部 120 次分段测量、每进程汇总、默认模式检查和报告摘要。正式模型、计算实现及数值判据未变，沿用原 GPU/D4 验证身份。本轮没有得到纯 GPU 时间，没有找到历史波动的根因，也不作为无观测性能验收通过的依据。

下一项有界问题是：前向调用侧的 CPU 差异能否在重复构图中稳定复现，是否值得对 Tensor 句柄和元数据访问做针对性修改；显式求值的框架调度/GPU 执行需独立观测。先形成可复现假设，再选择优化，不因启用诊断或本轮墙钟接近而结束验收。

## 固定 seed 的重复构图诊断

`run --graph-repeats 100` 与分段计时选项互斥，默认关闭，接受每批 10–200 次。在原有预热与普通请求测量之后，额外建立固定 seed：完整输入使用空缓存、22-token 段；逐 token 使用空缓存和 21-token 已物化前缀、每次构建 1 token；每 3 token 使用空缓存和 18-token 已物化前缀、每次构建 3 token。一般短输入按相同整块规则选择前缀，不足一整块时只测空缓存。

每个 seed 的前缀先求值 logits 与全部缓存，再复制 seed 求值一次目标段作为参考。随后采五批，每批重复复制同一 seed、前向构图、检查 offset 并销毁图；批内不调用显式 eval 或宿主读取，计时包括状态复制和图销毁。批末每次都释放未求值图，不累计 100 份图。计时后再复制 seed 求值一次，要求输出 token 与参考相同、seed offset 不变；驱动还核对跨版本/进程的参考 token、样本数、正有限计时和前缀身份。只核对最后位置 argmax 不等于逐张量数值验证。

该诊断压低显式求值等待对调用侧计时的影响，但不等于精确分离 Tensor 包装开销：它也包含模型数学表达、算子构图、输入张量创建、状态复制与生命周期管理。没有显式 eval 也不承诺框架内部绝无设备活动。它不替代带实际缓存推进的推理性能验收。

从项目根使用新目录依次运行：

```sh
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py prepare --directory runs/boundary-graph-construction
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py build --directory runs/boundary-graph-construction
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py run \
  --directory runs/boundary-graph-construction --graph-repeats 100 --repetitions 4 \
  --input runs/boundary-benchmark/d4-input.json
```

固定 D4 输入下，四对、三个分块共 24 个独立进程，增加 20,000 次有界构图，原有请求协议保留。资源预检、来源冻结、逐进程超时与清理机制沿用；输出含 `graph_repeats` 和逐 seed 的 `graph_construction`，普通模式不执行此诊断。

### 重复构图实测

2026-11-14，以上四对测量完成 24 个独立进程、20,000 次构图，原有 120 次请求的输出/进度、各 seed 的前后参考输出及 seed offset 均通过。已物化前缀由一次完整前缀前向建立，并非复用逐 token/三 token 实际推进得到的状态，因此本实验只隔离固定 seed 下的构图工作。

每个进程先取五批计时中位数并除以每批 100 次，再跨四个独立进程取中位数；单位为每次构图的进程 CPU 微秒。保留全部批次，不把批内重复当独立进程。

| 目标段 token 数 / 前缀 token 数 | 旧版 CPU（μs） | 新版 CPU（μs） | 中位数变化 | 四对新版/旧版 CPU 比值 |
| --- | --- | --- | --- | --- |
| 22 / 0 | 1890.13 | 2158.42 | +14.19% | 1.313、1.048、1.288、1.184 |
| 1 / 0 | 1768.61 | 1929.50 | +9.10% | 1.042、1.142、1.079、1.081 |
| 1 / 21 | 1598.73 | 1910.87 | +19.52% | 1.008、1.072、1.447、1.230 |
| 3 / 0 | 1813.54 | 1883.23 | +3.84% | 1.066、0.967、0.990、1.310 |
| 3 / 18 | 1709.64 | 1704.06 | −0.33% | 0.914、1.155、1.113、0.941 |

完整输入与两个逐 token seed 场景的 CPU 差异在本轮四对中均为增加，支持部分固定负载存在调用侧额外 CPU 成本；三 token 场景方向混合。墙钟时间更离散，详见[重复构图证据](graph-construction-evidence.json)，不选取其中有利的一项替代 CPU 结果。此处尚不能区分状态复制、模型构图、句柄分配与图销毁的贡献，更不能将 9%–20% 的构图 CPU 增幅当作整条推理的耗时增幅。

两版本各用一个完整输入 worker（一次预热、一次测量）检查普通模式，均返回正常输出且构图诊断为空；另有四项原生 CLI 次数越界拒绝在资源/模型初始化前完成。诊断 worker 的峰值内存和 RSS 覆盖额外构图阶段，不作为无观测资源基线。该证据保留来源清单、构建与二进制身份、全部批次和各进程汇总，未修改原有数值验收身份。

下一步对调用构图、状态复制/分配和图销毁做进一步分段或热点采样，定位可复现 CPU 成本后再选择局部修改；端到端的无详细观测验收仍须单独判断。

## 构图生命周期分段诊断

`run --graph-repeats 100 --graph-phase-timing` 在固定 seed 诊断上显式增加三段墙钟与进程 CPU 计时：`state_copy` 复制 seed 到请求状态，`forward` 调用正式前向并取得 logits，`destroy` 先释放 logits 再释放请求状态。每批仍执行 100 次，每段调用数必须匹配；每次都销毁图，批内不显式求值。原有不分段构图与普通请求路径保持默认行为。

三段只描述 C++ 调用边界：前向内部的临时张量分配、状态覆盖与释放属于 `forward`；`destroy` 只包含返回后仍由 logits/状态持有的图的释放，不能理解为所有张量析构成本。已物化 seed 与模型仍存活，计时不包括权重释放。计时使用 optional 显式控制生命周期，并为每段增加 CPU/时钟读取，因此分段批次的总耗时不能直接当作原有不分段构图耗时或纯 Tensor 包装开销。另行执行不分段构图控制，保留全部样本，检查计时干预及方向是否一致。

从仓库根使用新目录准备两份 Release 构建后执行：

```sh
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py prepare --directory runs/boundary-graph-phases
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py build --directory runs/boundary-graph-phases
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py run \
  --directory runs/boundary-graph-phases --graph-repeats 100 --graph-phase-timing \
  --repetitions 4 --input runs/boundary-benchmark/d4-input.json
```

该选项必须和 `--graph-repeats` 一起使用，不能与 prefill 分段计时混用。来源冻结、AB/BA 顺序、资源预检、进程超时、seed/output 检查及失败报告协议沿用。完整输入与缓存前缀的定义沿用上一节；不读取候选评估 test，不改变正式模型和计算实现。

### 生命周期分段实测

2026-11-14，分段与未分段控制各完成四对、三个分块的 24 个独立进程，合计 40,000 次构图和 240 次原有请求。全部请求输出 `[17, 248046]`、offset 23；seed offset 和前后参考 token 检查均通过。另有两版本共四个普通/未分段 worker 核对分段默认关闭，以及六项原生非法选项拒绝检查。沙箱首次运行因不能访问 Metal 而失败，完成 worker 数为 0；该失败保留在证据中，完整实验在可访问本机 GPU 的环境用新目录执行。

下表单位为每次构图的进程 CPU 微秒：每进程先取五批中位数，再汇总四个独立进程；两版本分别统计各列，不要求列中位数相加等于总计。状态复制读数约 0.39–0.50 μs，接近此类计时边界的尺度，不据此量化纯复制成本。

| 目标段 / 前缀 token 数 | 前向，旧/新（μs） | 返回后图释放，旧/新（μs） | 分段总计，旧/新（μs） | 未分段控制总计，旧/新（μs） |
| --- | --- | --- | --- | --- |
| 22 / 0 | 484.37 / 534.64 | 501.59 / 444.34 | 989.65 / 979.84 | 906.92 / 951.03 |
| 1 / 0 | 417.71 / 477.61 | 442.46 / 398.78 | 861.88 / 877.96 | 851.78 / 861.46 |
| 1 / 21 | 403.26 / 475.68 | 415.64 / 378.80 | 818.67 / 855.05 | 803.58 / 846.80 |
| 3 / 0 | 440.19 / 487.89 | 467.92 / 409.16 | 909.74 / 898.70 | 859.19 / 871.63 |
| 3 / 18 | 416.62 / 472.84 | 429.40 / 382.42 | 847.61 / 856.81 | 805.42 / 845.67 |

分段前向的五种场景中位数均增加，20 对比较有 19 对增加；返回后图释放的五种场景中位数均降低，20 对中有 18 对降低。观测将进一步定位的重点缩小到前向内部，未将差异归因于某个包装函数、分配器或状态检查。图释放与前向方向相反，不能只用前向的增幅推断整体推理回归。状态复制在本轮读数中远小于这两个区段，不应优先重构请求状态复制来追求收益。

未分段控制的五种场景 CPU 中位数约增加 1.1%–5.4%，逐对比值仍有离散；逐 token 空 seed 的一对约为 0.679。分段与未分段采用不同进程，部分场景总计变化方向不同，因此不将两组相减当作计时探针成本，也不以本轮结果解释历史测量幅度变化。新增计时仍包含全部线程、显式生命周期与框架内部行为，不提供纯 GPU 时间或端到端性能验收。

完整来源、两组构建/二进制身份、全部原始批次、逐进程汇总、逐对比值、模式检查和失败记录见[生命周期分段证据](graph-phase-evidence.json)。成功测量目录分别为 `runs/boundary-graph-phases-metal/` 与 `runs/boundary-graph-phases-control/`。未分段控制的复现命令为：

```sh
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py prepare --directory runs/boundary-graph-phases-control
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py build --directory runs/boundary-graph-phases-control
.venv/bin/python tools/numerical_validation/qwen35/benchmark.py run \
  --directory runs/boundary-graph-phases-control --graph-repeats 100 --repetitions 4 \
  --input runs/boundary-benchmark/d4-input.json
```

下一项有界工作是对前向内部做热点采样，区分张量包装分配、元数据读取、状态校验及原生算子构图；这些只是待检验候选。选择局部修改后须同时复验前向与图释放的合计、D4 数值和无详细观测的真实请求，不能用分段收益替代决策 0004 的验收。

## D4 固定短负载的最终收口

2026-11-14，在保留上述历史测量的基础上完成以下验证。当前结论以本节及[D4 收口证据](d4-closure-evidence.json)为准，旧记录中的待审结论保留其原始适用版本与时间。

### 修改与行为基线

对原生旧版与重构版各采样 8 秒 CPU 栈；采样覆盖加载、实际请求和重复构图，不能从样本计数推算纯包装成本。栈中可见包装/析构的分配与释放，以及轴元数据查询；结合代码确认，原接口每次包装额外分配 `shared_ptr<Impl>`，单轴/rank 查询还复制完整 shape。局部修改让不透明 Tensor 内联保存原生共享图句柄，静态核验大小、对齐和不抛异常的复制/移动；复制、赋值、销毁仍通过原生所有权规则，赋值先保留新节点以保护多输出 sibling。轴/rank 查询直接读取元数据，全 shape 仍返回独立副本。

模型数学、权重、dtype、GDN 两条路径、混合状态语义、observer 与显式求值边界均保持。新增别名替换、移动后赋值、容器搬迁、多输出存活及轴越界检查；完整 Tensor 契约与 ASan/UBSan 构建的同一小型 GPU 测试通过。局部修改前后四对构图比较保留 20,000 次构图：五种 seed 的 CPU 中位数变化依次约为 +0.5%、−0.4%、−5.0%、−4.0%、−2.7%，不宣称获得一致的大幅提速。该实验不替代实际请求计时。

### 无详细观测的实际请求

固定来源 `5adc015`、当前源码、SDK、活动制品和 D4 输入；仍采用相同缓存起点、两次预热、EOS/求值边界与串行 worker。先执行 12 对版本比较（72 个进程、360 次测量），再执行 6 对当前版本同版本控制（36 个进程、180 次测量）。每进程五次请求取中位数，所有样本保留。

| 分块 | prefill 进程中位数比值变化 | 请求进程中位数比值变化 | 配对 prefill 几何均值的 95% 区间 |
| --- | --- | --- | --- |
| 完整输入 | −0.05% | +0.06% | 0.9953–1.0174 |
| 逐 token | +0.59% | +0.37% | 0.9972–1.0357 |
| 每 3 token | +1.12% | +1.05% | 0.9944–1.0657 |

同版本控制的 prefill 进程中位数变化依次约为 +0.07%、−0.46%、+0.12%。版本比较中保留了约 1.254 的三 token 单对比值；不能因总体中位数接近而删除该尾部，也不能从同版本对照直接减去“噪声”或临时设定通过容差。

为避免控制实验分在另一时段，进一步执行相邻 ABBA/BAAB 四进程块：每种分块六块、每块两版各两个独立进程，共 72 个进程、720 次请求测量。每进程两次预热、十次测量取中位数，每块分别平均两版各自的两个进程中位数后取比值；偶数块 ABBA、奇数块 BAAB。该比较包含局部同版本先后对照，仍不假定系统漂移必定线性。

| 分块 | prefill 块内比值中位数变化 | 配对几何均值变化及 95% 区间 | 请求块内比值中位数变化 |
| --- | --- | --- | --- |
| 完整输入 | −0.14% | −0.89%；0.9770–1.0012 | −0.31% |
| 逐 token | +0.18% | +0.74%；0.9967–1.0207 | +0.28% |
| 每 3 token | −0.21% | −0.87%；0.9783–1.0045 | −0.07% |

置信区间由 10,000 次完整进程对/块 bootstrap 得到，按 AB/BA 或 ABBA/BAAB 分层，固定随机 seed；只描述该次运行，未校正所有潜在时间相关性，不是等价性证明。每个独立单位及全部内部测量均随证据保存。两轮比较的 MLX 峰值差异很小；相邻块的 RSS 配对几何均值变化约为 +0.001%、+0.068%、−0.007%，不把高水位当即时驻留量。

### 验收判断与边界

额外的包装堆分配与元数据副本已去除，图所有权和数值契约保持。两种无详细观测协议未显示跨顺序可重复的耗时恶化，资源无实质膨胀，当前固定短负载的性能与资源验收通过。该判断结合了实际请求、局部结构改动、完整行为复验和局部同版本控制；没有以单次中位数、未检出显著差异或同版本最大噪声设定验收容差，也不宣称严格时间等价或任意输入零开销。历史系统波动的全部根因仍未识别，不据此否定历史数据。

当前完整构建及 CTest 30/30 通过，关闭测试的独立 Release 探针再完成 229 项对照；两次完整数值运行的同模式误差与跨模式漂移差均为 0，输出仍为 `[17, 248046]`。D4 的原始数值容差没有修改，目标训练/恢复仍属 D5。

收口证据保存全部来源、构建/二进制/SDK 身份、源码补丁、原始进程/块测量、两种分析脚本、四进程块与局部修改实验脚本、栈采样片段、当前完整测试和独立数值结果。常规版本比较与同版本控制仍用本文前述 `benchmark.py prepare/build/run`，本次目录分别为 `runs/d4-complete/performance/`、`runs/d4-complete/control/`，重复数为 12、6；额外协议的精确脚本随 JSON 的 `scripts` 保存，可提取到项目 `runs/` 下的新目录复现。脚本中的冻结构建路径须先按对应来源重建；不能从哈希自动恢复缺失的权重或 SDK。
