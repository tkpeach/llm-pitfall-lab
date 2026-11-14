# 仓库现状

本页描述当前代码，而非未来设计。规范与目录导航见 [总入口](README.md)，验证结果见 [当前快照](../evidence/current.json)，已学内容见 [学习索引](../learning/README.html)。维护要求见 [现状与证据审查](maintenance.md#现状与证据的对应审查)。

当前正式实现使用 C++23；固定 Qwen 模型通过项目 Tensor API 调用 MLX 计算实现。D0–D3 基础设施、合成安全暂停与恢复，以及 D4 固定 4B 语言模型短前向已验证。目标模型训练与恢复尚未验收；完整能力和限制见下表及当前证据快照。

## 当前能力与证据审查

D4 覆盖单条 22-token 输入、三种分块方式与独立参考对照；目标模型训练和恢复尚未验收。新增评估种子集仍待独立复核。模型目标和硬件见 [模型路线](model-plan.md)。

| 能力与状态 | 对应证据 | 覆盖与充分性边界 |
| --- | --- | --- |
| 原生构建、依赖与计算边界已验证 | 构建命令成功；`project.build_boundary`、`project.evidence`、`dependencies.sdk`、`dependencies.lock` | 正式源文件按 C++23 编译，SDK 固定，直接动态链接不含 Python；源码清单/哈希与快照核对，模型计算调用方通过项目 Tensor API 工作，静态检查不证明任意动态路径安全 |
| CLI 帮助、版本、错误用法已验证 | `cli.contract` | 从无关目录调用；尚无生成、训练、暂停或恢复命令 |
| 严格任务评估与离线命令已验证 | `task.contract`、`task.evaluate` | 62 项原生断言及六条合成契约样例；覆盖重复键、类型/日期、部分评分、空值分组、非法及缺失答案计错和输入拒绝；不证明模型效果或标注语义正确 |
| 候选评估数据自动检查已通过，独立复核待完成 | `task.dataset`、`checks.dataset_failure_cases` | 52 条、26 个改写组，dev/test 候选各 26 条、13 组；检查摘要、分组、字段证据与归一化，并以 6 项破坏用例验证拒绝行为；不证明全部标注语义正确或数据代表性 |
| 轻量只读资源预检已验证 | `resources.preflight`、`resources.cli` | 34 项原生断言及 CLI 检查通过；读取配置、路径元数据和卷可用空间，项目占用返回未知，不遍历文件 |
| 简化写入会话已验证 | `resources.writer`、`checkpoint.transactions` | 18 项原生断言及 37 项 CLI 检查通过；无跨进程租约和分块峰值记账，保留暂存、文件校验和不覆盖发布 |
| 检查点容器与 CLI 已验证 | `checkpoint.store`、`checkpoint.transactions` | 19 项原生断言及新进程核验通过，覆盖摘要/身份/版本、损坏和非普通文件、真实部分写入失败、旧版本保留；合成二进制材料不证明张量语义或训练状态完整 |
| GPU 微型数值链路已验证 | `gpu.smoke` | Apple M4 的 Metal 环境下，固定矩阵前向和自动微分最大绝对误差均为 0；测试需要 GPU 访问权限，不代表完整模型正确或性能达标 |
| D3 安全控制机制已验证 | `runner.control`、`training.driver_cleanup`、`training.lifecycle` | 正式 runner 在入口与每个完整更新后的安全边界处理 SIGINT/SIGTERM；已有暂停请求时不再执行更新，仅在请求暂停时调用检查点回调；保存失败返回错误，成功后运行循环返回暂停。驱动的 4 项真实子进程失败回归验证超时及异常时终止并回收 worker。8 步合成 LoRA/Adam 对照在第 3 步暂停，新进程恢复后参数、Adam、RNG、loss 与样本进度 9 类张量逐项匹配，worker 正常退出；暂停延迟记录在当前快照，仅适用于该合成负载。该结果不代表目标 LLM 训练或 D5 验收 |
| D4 执行制品与目标短前向已验证 | `model.config`、`checks.model_preparation`、`conversion.rules`、`compute.gated_delta`、`model.reference` | 固定官方源摘要通过，语言 affine 4-bit/group-64 产物约 2.23 GiB；单条 22-token 输入下，完整、逐 token、三 token 分块与各自独立参考的 229 项张量误差均为 0，覆盖全部层与混合状态，短生成均为 `2` 后结束。跨方式 BF16 logits 原始漂移约 1.66%–1.68%，与参考自身漂移完全一致，不宣称跨方式逐位相等。原生 MLX 峰值约 2.32–2.33 GiB、最大 RSS 约 2.30 GiB；单次带观测时间不是性能优化基线。BF16 递推仅前向，长上下文、批量、任务效果与训练尚未验收 |
| 正式文档导航与检查器拒绝行为已验证 | `project.docs`、`checks.failure_cases` | 后者包含 16 个单元测试，含证据清单/哈希失配的拒绝行为；不证明自然语言规范、状态或学习笔记的语义正确 |
| 项目 Tensor API 与模型计算隔离已验证 | `compute.tensor`、`compute.public_headers`、`project.build_boundary`、`checks.failure_cases` | 模型和通用调用方无 MLX 类型/调用；显式宿主读取覆盖转置、切片、类型转换与空张量；静态依赖检查核对真实编译数据库；仅 MLX 实现集中于 `src/compute/mlx/`，不代表支持其他硬件 |
| 项目 C++ 格式入口已验证 | `tools/format_cpp.py --check` | 固定 clang-format 22.1.8；格式化稳定且全构建/CTest 通过，人工审查不等于 formatter 证明数学语义 |
| Qwen 请求状态、配置、制品加载和计算边界已验证 | `model.config`、`model.state`、`compute.gated_delta`、`model.reference` | 有名状态和 GDN 结果字段；加载检查顺序保持，模型前向仅依赖项目 Tensor API，D4 三模式数值未变 |
| 性能与资源重复对照已执行，耗时验收仍待审 | `checks.benchmark`、`benchmark_tool_validation`、`compute_boundary_performance` | 两轮均使用重构前/后隔离 Release 构建、固定制品及 22-token 输入，各三种分块七对独立进程，共各 42 个进程/210 次测量，全部生成与 offset 一致。首轮 prefill 变化 −1.86%、+6.75%、+32.26%，波动较大；低负载窗口复测为 −0.74%、+1.74%、−0.23%，逐对方向混合，MLX 峰值及 RSS 中位数变化均小于 0.24%。两轮差异尚未解释，保留全部数据，不确认稳定回归或无回归，耗时验收待进一步审查 |
| 显式残差诊断接口已验证 | `model.diagnostics`、`model.reference` | 最终残差经共享读出与正式 logits 一致；两处无操作替换的 logits/缓存一致，7种非法干预被拒绝；独立 worker 可执行有界候选计分、逐层读出与单点替换。工具契约不证明完整解释能力，普通前向不启用干预 |

当前构建与完整 CTest 30/30 通过；重构前后隔离构建均关闭测试，测量 worker 均成功运行，当前隔离 Release 数值探针另与独立参考复验通过。完整性能测量及数值复验分开运行；资源结果未见明显膨胀；第二轮低负载复测的耗时差异接近零，但与首轮不一致且逐对仍有波动，耗时结论继续待审。固定 D4 三种分块共 229 项同模式比较误差均为 0，跨模式漂移差为 0。代码身份、命令、报告、二进制及适用范围统一记录在当前快照；沿用的制品转换证据保留原始验证身份。合成训练机制、目标短前向与诊断契约分别验证，不证明目标模型训练或完整解释能力已完成。

## 代码入口与真实调用关系

- [根构建](../CMakeLists.txt) 配置标准与 SDK，进入 [源码入口](../src/CMakeLists.txt) 和 [测试入口](../tests/CMakeLists.txt)；计算库由 [模块构建](../src/compute/CMakeLists.txt) 定义。
- [CLI](../src/main.cpp) 处理帮助、版本和离线评估；评估调用 [任务模块](../src/task/evaluator.cpp)，读取 gold 与原始预测文本，输出分阶段校验、准确率与逐样例诊断。该路径不调用 GPU 或 Python。
- [GPU 集成测试](../tests/integration/gpu_smoke.cpp) 通过 [项目计算接口](../src/compute/tensor.hpp) 执行固定矩阵运算与梯度断言；固定样例不属于产品接口。
- [模型制品工具](../tools/model_artifacts/qwen35/README.md) 独立维护官方源下载、转换规则、完整性审计和复现比较；工具不依赖测试，测试调用工具验证行为。实际转换仍沿用固定上游主路径。
- [固定模型模块](../src/model/qwen35.cpp) 使用项目 Tensor API 运行量化语言前向并维护独立请求的 KV、卷积和递推状态；[MLX GDN 实现](../src/compute/mlx/gated_delta.cpp) 保留原生 float32 路径并复用有 MIT 来源的混合精度前向内核。[目标探针](../tools/numerical_validation/qwen35/probe.cpp) 由独立数值对照工具调用，不是正式自然语言生成 CLI；Python 显式准备输入和运行独立参考，正式计算不调用 Python。
- [训练运行控制模块](../src/runner/control.cpp) 安装暂停信号处理，在完整更新边界调用保存回调；[生命周期集成测试](../tests/integration/training_lifecycle.cpp) 用合成 LoRA/Adam 步骤验证连续运行与新进程续接。
- [MLX SDK 定位器](../cmake/mlx/locate_sdk.py) 为 [SDK 集成](../cmake/mlx/MLXSDK.cmake) 提供定位及校验；[仓库检查器](../tests/checks/check_project.py) 由 CTest 调用。MLX 类型和头文件仅用于 `src/compute/mlx/` 实现，最终原生程序仍链接 MLX，不调用 MLX-LM。
- [评估种子入口](../fixtures/order-evaluation/v1/README.md) 说明数据身份、标注规则及复核/冻结流程；其检查器仅用于辅助数据审查，正式评分继续使用原有 C++ 实现。
- [资源模块](../src/resources/preflight.cpp) 从 TOML 加载策略，检查项目根/显式外部归属目录及卷空间；当前不遍历文件，项目用量报告为未知。
- [写入会话](../src/storage/writer.cpp) 提供暂存、文件写入和不覆盖发布；[检查点模块](../src/checkpoint/store.cpp) 在保存开始时做一次卷空间预检，再暂存、回读验证并原子发布。[文件原语](../src/storage/files.cpp) 提供描述符、同步、相对路径及 SHA-256，详见 [检查点专题](checkpoints.md)。

准备环境、配置、构建、执行 CLI 和 CTest 的当前命令统一见 [构建与检查](build.md)。活动语言执行制品及准备命令见 [固定目标模型短验证](model-validation.md)，当前验收报告与代码身份见 [证据快照](../evidence/current.json)。`runs/` 保存本机产物和报告，不作为代码依赖；候选数据复核与正式功能验收不依赖这些文件永久存在。

## 尚未实现与已知限制

- MLX 是当前唯一计算实现；项目接口隔离不表示已支持其他硬件。
- 模型计算边界的功能重构已实施，已有无详细观测的重构前后重复测量；本短输入未见明显资源膨胀，耗时结果受较大波动影响，不能声称接口无性能回归。验收要求与适用边界见 [决策 0004](../decisions/0004-model-compute-boundary.md#后果与重新评估条件)。
- 已有固定 4B 语言前向与短生成验收探针，尚无正式自然语言生成 CLI 或原生 tokenizer、LoRA、在线强化学习与可解释性正式运行成果。当前只验收一条短、无 padding 文本输入。
- [磁盘配置](../configs/resources.toml) 已接入轻量预检和检查点写入；预检只计算卷可用空间，项目总占用未知。`checkpoint-save` 开始时做一次峰值检查，无并发租约或写入中的空间复核。D4 显式准备程序和原生探针已按阶段调用同一预检；仍没有系统磁盘配额或并发写入预留。
- 目标模型训练尚未接入通用 runner；BF16 GDN 前向内核尚无反向定义，需 D5 单独实现与验证。当前 `resources` 命令只提供卷空间和指定峰值检查，不提供项目用量估算。
- 已实现的是通用训练运行控制和检查点容器；已有 4B 执行权重，尚无模型训练步骤或正式训练命令。没有自动选择“最新”版本、后台恢复或崩溃残留自动清理。未实测断电与所有存储硬件故障。
- 目标模型训练状态恢复属于 D5；目标模型状态、内存释放量和长训练均未验收。
- 原生计算绑定当前 SDK 路径，移动环境需要重新配置和构建；Metal 测试需要可访问本机 GPU 的执行环境，不支持 CPU 兜底。

## 下一步与接手检查点

数据方面先按种子集说明完成独立人工复核，修正歧义后再冻结 test；不得将候选测试用于提示、few-shot 或训练选择。现阶段保持严格匹配；新增诊断指标、语义裁判等仅为后续参考，不抢先实现。当前未建立训练集，尚不能验证与未来训练数据的隔离。

两轮完整测量及审查现已保留在各自 runs 目录；耗时结论仍待进一步审查，不将系统负载当作因果解释，也不开始 D5。满足决策 0004 的性能验收后，再继续 [D5 训练与恢复](design.md#首轮关口)：先验证混合精度递推反向、目标 loss 与可训练参数梯度，再对照一次 LoRA 更新、adapter 重载及完整检查点的新进程恢复。保留 [D4 短前向基线](model-validation.md)；接口试验不算 D5，长训练仍须等待 D5 验收，不能用 D3 合成链路代替。

接手时先核对工作区差异、快照身份与验证环境；受影响而未复验的条目标为待复验。
