# 仓库现状

本页描述当前代码，而非未来设计。规范与目录导航见 [总入口](README.md)，验证结果见 [当前快照](../evidence/current.json)，已学内容见 [学习索引](../learning/README.html)。维护要求见 [现状与证据审查](maintenance.md#现状与证据的对应审查)。

当前正式实现使用 C++23；固定 Qwen 模型通过项目 Tensor API 调用 MLX 计算实现。D0–D3 基础设施、合成安全暂停与恢复、D4 固定 4B 语言模型短验证，以及 D5 目标模型 LoRA/Adam 与完整新进程恢复短关口均已验收。D4 的性能与资源结论限于固定短负载；完整能力和限制见下表及当前证据快照。

## 当前能力与证据审查

D4 覆盖单条 22-token 输入、三种分块方式与独立参考对照；D5 覆盖两条 23-token 数字回答的短更新和恢复，不代表任务训练效果。候选 dev 已用固定 4B 模型完成零样本贪心生成，整条严格匹配 21/26，字段匹配 151/156；13 组中 9 组两个改写均匹配，3 组仅一条匹配，1 组均未匹配。标注仍待独立人工复核。模型目标和硬件见 [模型路线](model-plan.md)。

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
| D4 固定短链路已完整验收 | `model.config`、`checks.model_preparation`、`conversion.rules`、`compute.gated_delta`、`model.reference` | 固定官方源摘要通过，语言 affine 4-bit/group-64 产物约 2.23 GiB；单条 22-token 输入下，完整、逐 token、三 token 分块与各自独立参考的 229 项张量误差均为 0，覆盖全部层与混合状态，短生成均为 `2` 后结束。跨方式 BF16 logits 原始漂移约 1.66%–1.68%，与参考自身漂移完全一致，不宣称跨方式逐位相等。原生 MLX 峰值约 2.32–2.33 GiB、最大 RSS 约 2.30 GiB；单次带观测时间不是性能优化基线。D4 原始证据只验收前向，BF16 一阶反向与目标短训练另见 D5；长上下文、批量及任务效果未验收 |
| D5 目标 loss、梯度、更新与新进程恢复已验收 | `training.contracts`、`training.loss`、`compute.gated_delta_reference`、`training.worker_lease`、`training.target`、`d5_acceptance` | 保留 Metal 前向并定义 BF16 一阶 VJP；64 项 A/B 梯度、195 项一次 Adam 状态对照独立上游参考误差为 0，924 项基座不变；130 项 adapter 重载观测严格一致。连续三步与第一步真实 SIGINT 保存退出后新进程续接的 195 项状态严格相同，包含 moment/RNG/进度/历史；错误身份及八类语义损坏被拒绝。仅两条 23-token、末两 token 监督、rank=2 的短关口，不证明长训练或任务收益 |
| 正式文档导航与检查器拒绝行为已验证 | `project.docs`、`checks.failure_cases` | 后者包含 16 个单元测试，含证据清单/哈希失配的拒绝行为；不证明自然语言规范、状态或学习笔记的语义正确 |
| 项目 Tensor API 与模型计算隔离已验证 | `compute.tensor`、`compute.public_headers`、`project.build_boundary`、`checks.failure_cases` | 模型和通用调用方无 MLX 类型/调用；显式宿主读取覆盖转置、切片、类型转换与空张量；静态依赖检查核对真实编译数据库；仅 MLX 实现集中于 `src/compute/mlx/`，不代表支持其他硬件 |
| 项目 C++ 格式入口已验证 | `tools/format_cpp.py --check` | 固定 clang-format 22.1.8；格式化稳定且全构建/CTest 通过，人工审查不等于 formatter 证明数学语义 |
| Qwen 请求状态、配置、制品加载和计算边界已验证 | `model.config`、`model.state`、`compute.gated_delta`、`model.reference` | 有名状态和 GDN 结果字段；加载检查顺序保持，模型前向仅依赖项目 Tensor API，D4 三模式数值未变 |
| 性能工具及分段诊断已验证，固定 D4 负载耗时/资源已验收 | `checks.benchmark`、`benchmark_tool_validation`、`compute_boundary_performance` | 工具支持显式的 prefill 分段计时、固定 seed 重复构图及状态复制/前向/图释放分段诊断，默认关闭；这些诊断不提供纯 GPU 时间。优化后完成 12 对无详细观测比较、6 对同版本控制及 6 个相邻四进程块/分块的复核，未发现固定短负载可重复的耗时或资源恶化；保留逐进程/块分布和不确定性，不主张严格等价。此结论不推广为长上下文、批量或训练性能 |
| 显式残差诊断接口已验证 | `model.diagnostics`、`model.reference` | 最终残差经共享读出与正式 logits 一致；两处无操作替换的 logits/缓存一致，7种非法干预被拒绝；独立 worker 可执行有界候选计分、逐层读出与单点替换。工具契约不证明完整解释能力，普通前向不启用干预 |

完整构建与 CTest 35/35 通过（host 24、GPU 11）；关闭测试的独立 Release D5 已用 Python 优化模式复验，独立 Release D4 对照保留原验收版本身份。原 D4 Tensor 生命周期的 ASan/UBSan 证据保留原身份，不声称对新增训练模块完成 sanitizer 验收。固定 D4 三种分块共 229 项同模式比较误差均为 0，跨模式漂移差为 0。代码身份、命令、报告、二进制及适用范围见当前快照。性能测量与数值验证分别执行；性能与资源的完成判断只适用于固定 D4 短负载，D5 的数值与恢复通过不证明长训练、任务效果或完整解释能力已完成。

## 代码入口与真实调用关系

- [根构建](../CMakeLists.txt) 配置标准与 SDK，进入 [源码入口](../src/CMakeLists.txt) 和 [测试入口](../tests/CMakeLists.txt)；计算库由 [模块构建](../src/compute/CMakeLists.txt) 定义。
- [CLI](../src/main.cpp) 处理帮助、版本和离线评估；评估调用 [任务模块](../src/task/evaluator.cpp)，读取 gold 与原始预测文本，输出分阶段校验、准确率与逐样例诊断。该路径不调用 GPU 或 Python。
- [GPU 集成测试](../tests/integration/gpu_smoke.cpp) 通过 [项目计算接口](../src/compute/tensor.hpp) 执行固定矩阵运算与梯度断言；固定样例不属于产品接口。
- [模型制品工具](../tools/model_artifacts/qwen35/README.md) 独立维护官方源下载、转换规则、完整性审计和复现比较；工具不依赖测试，测试调用工具验证行为。实际转换仍沿用固定上游主路径。
- [固定模型模块](../src/model/qwen35.cpp) 使用项目 Tensor API 运行量化语言前向并维护独立请求的 KV、卷积和递推状态；[MLX GDN 实现](../src/compute/mlx/gated_delta.cpp) 保留原生 float32 路径并复用有 MIT 来源的混合精度前向内核。[目标探针](../tools/numerical_validation/qwen35/probe.cpp) 由独立数值对照工具调用，不是正式自然语言生成 CLI；Python 显式准备输入和运行独立参考，正式计算不调用 Python。
- [训练运行控制模块](../src/runner/control.cpp) 安装暂停信号处理，在完整更新边界调用保存回调；[生命周期集成测试](../tests/integration/training_lifecycle.cpp) 用合成 LoRA/Adam 步骤验证连续运行与新进程续接；[正式目标训练](../src/training/qwen35.cpp) 通过同一模型前向组织具名 LoRA、masked loss 与 Adam，完整状态由 [训练检查点](../src/training/checkpoint.cpp)解释语义并经原容器保存；[D5 工具](../tools/numerical_validation/qwen35/training.py) 驱动独立参考、正式 worker 与真实信号。
- [MLX SDK 定位器](../cmake/mlx/locate_sdk.py) 为 [SDK 集成](../cmake/mlx/MLXSDK.cmake) 提供定位及校验；[仓库检查器](../tests/checks/check_project.py) 由 CTest 调用。MLX 类型和头文件仅用于 `src/compute/mlx/` 实现，最终原生程序仍链接 MLX，不调用 MLX-LM。
- [评估种子入口](../fixtures/order-evaluation/v1/README.md) 说明数据身份、标注规则及复核/冻结流程；其检查器仅用于辅助数据审查，正式评分继续使用原有 C++ 实现。
- [资源模块](../src/resources/preflight.cpp) 从 TOML 加载策略，检查项目根/显式外部归属目录及卷空间；当前不遍历文件，项目用量报告为未知。
- [写入会话](../src/storage/writer.cpp) 提供暂存、文件写入和不覆盖发布；[检查点模块](../src/checkpoint/store.cpp) 在保存开始时做一次卷空间预检，再暂存、回读验证并原子发布。[文件原语](../src/storage/files.cpp) 提供描述符、同步、相对路径及 SHA-256，详见 [检查点专题](checkpoints.md)。

准备环境、配置、构建、执行 CLI 和 CTest 的当前命令统一见 [构建与检查](build.md)。活动语言执行制品及准备命令见 [固定目标模型短验证](model-validation.md)，当前验收报告与代码身份见 [证据快照](../evidence/current.json)。`runs/` 保存本机产物和报告，不作为代码依赖；候选数据复核与正式功能验收不依赖这些文件永久存在。

## 尚未实现与已知限制

- MLX 是当前唯一计算实现；项目接口隔离不表示已支持其他硬件。
- 模型通过项目 Tensor API 调用 MLX；接口性能与资源验收限于固定 D4 短负载，其他负载需要单独建立基线。验收要求与适用边界见 [决策 0004](../decisions/0004-model-compute-boundary.md#后果与重新评估条件)。
- 已有固定 4B 语言前向与短生成验收探针，已有目标 LoRA/Adam 短步骤和显式 worker，尚无正式自然语言生成/通用训练 CLI 或原生 tokenizer、在线强化学习与完整可解释性正式成果。D4 为一条短输入，D5 为两条短监督样本，均无 padding。
- [磁盘配置](../configs/resources.toml) 已接入轻量预检和检查点写入；预检只计算卷可用空间，项目总占用未知。`checkpoint-save` 开始时做一次峰值检查，无并发租约或写入中的空间复核。D4 显式准备程序和原生探针已按阶段调用同一预检；仍没有系统磁盘配额或并发写入预留。
- BF16 GDN 仅验收一阶 VJP，未验收高阶导数或任意批量变换。短训练使用单样本、常数学习率 Adam，无梯度累积/长序列适配。当前 `resources` 命令只提供卷空间和指定峰值检查，不提供项目用量估算。
- 目标训练已调用通用运行控制及语义检查点；显式 worker 的短训练不等于面向用户的通用训练 CLI。没有自动选择“最新”版本、后台恢复或崩溃残留自动清理。未实测断电与所有存储硬件故障。
- D5 已验证保存后 worker 正常退出与新进程完整恢复；进程退出释放其资源，不宣称已测量系统净回收字节。长训练、暂停延迟上限和任务效果需另行验收。
- 原生计算绑定当前 SDK 路径，移动环境需要重新配置和构建；Metal 测试需要可访问本机 GPU 的执行环境，不支持 CPU 兜底。

## 下一步与接手检查点

数据方面先按种子集说明完成独立人工复核，修正歧义后再冻结 test；不得将候选测试用于提示、few-shot 或训练选择。现阶段保持严格匹配；新增诊断指标、语义裁判等仅为后续参考，不抢先实现。当前未建立训练集，尚不能验证与未来训练数据的隔离。

D0–D5 的正式最小链路已完成；[D5 训练与恢复](training-validation.md)不等于一期全部完成。下一步按 [学习规格](learning-spec.md)独立人工复核候选标注，优先核对 dev 的 4 个商品名和 1 个订单号差异；标注更新后重跑固定提示基线，补齐训练数据与独立效果基线，再安排有预算和恢复保障的 SFT/LoRA 实验；长训练/RL 仍须单独明确负载、效果和资源验收。继续保留 [D4 短前向基线](model-validation.md)与 D5 短更新基线，不能把短合成回答的 loss 下降作为中文抽取收益。

接手时先核对工作区差异、快照身份与验证环境；受影响而未复验的条目标为待复验。
