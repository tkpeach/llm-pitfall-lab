# Qwen3.5 数值对照开发工具

本目录提供开发与运行诊断能力：对显式输入执行原生/参考前向，观测中间张量和状态，比较数值与分块漂移，输出报告。工具不是测试用例，不导入 `tests/`，也不由正式 C++ 推理路径隐式调用。

| 文件 | 职责 |
| --- | --- |
| [compare.py](compare.py) | 接受 `--input` 文本消息 JSON，组织资源预检、独立进程、三种分块方式及数值报告 |
| [reference.py](reference.py) | 固定 MLX-LM 参考执行和逐层观测，独立进程运行 |
| [probe.cpp](probe.cpp) | 调用正式 C++ 模型执行输入并导出中间张量、混合状态及短生成 |
| [process.py](process.py) | 有限超时的进程执行与失败时终止、回收 |

输入 JSON 包含非空 `messages` 列表，每项提供字符串 `role` 和 `content`；当前只接受无 padding 的短文本请求。原生探针的输入上限为 128 个渲染后 token。工具检查模型数值正确性，输出中的 passed/failed 是本次输入的诊断结论，不自动等于仓库全部设计目标已验收。

探针 `lab_qwen35_probe` 在 `BUILD_TESTING=OFF` 时仍构建。当前构建和调用命令、容差与参考身份统一见 [数值对照说明](../../../docs/model-validation.md#独立进程数值对照)。固定输入的验收测试位于 [test_qwen35_comparison.py](../../../tests/model/test_qwen35_comparison.py)：测试调用工具，核对场景、覆盖范围、判据与输出；不会在测试中重新实现对照算法。

参考 worker 退出后才启动原生 worker，异常时终止并回收子进程；大张量临时产物在退出作用域时清理，小型报告保存在调用者指定的位置。运行前仍须满足项目资源规则。工具可在开发过程中反复使用，不能把对某一短输入的结果推广为长上下文、任务效果或训练梯度均正确。

## 显式可解释性实验

`interpret.cpp` 构建为 `lab_qwen35_interpret`，调用正式模型与独立的 `Qwen35Diagnostics` 入口。worker 接受 `ROOT ARTIFACT REQUEST_JSON`，每次只运行一条 1–128 token 输入、最多三个 1–8 token 候选，以及最多 128 步贪心生成。候选按完整序列前向逐 token 计算条件对数概率；逐层读出保持正式输出投影的序列形状。可显式导出指定预测位置的残差，或从导出文件替换一层的一个位置；普通推理不会自动启用干预。形状/dtype、层号、位置及新请求条件由诊断入口检查。超时进程由 Python 驱动终止并回收。

`interpretability.py` 准备固定的原创数量观察集、串行运行 worker、保存每条结果并分析。实验问题、选择理由、判据与报告属于 [学习专题](../../../learning/topics/model-interpretability.html#initial-report-plan)，不作为项目主线验收要求。它只使用现有固定制品，不下载模型、不读取候选封存 test，也不调用 Python 模型计算。

从项目根依次执行（运行需要 Metal）：

```sh
.venv/bin/python tools/numerical_validation/qwen35/interpretability.py prepare
.venv/bin/python tools/numerical_validation/qwen35/interpretability.py baseline --split explore
.venv/bin/python tools/numerical_validation/qwen35/interpretability.py repeat
.venv/bin/python tools/numerical_validation/qwen35/interpretability.py analyze
.venv/bin/python tools/numerical_validation/qwen35/interpretability.py baseline --split confirm
.venv/bin/python tools/numerical_validation/qwen35/interpretability.py patch --split explore
.venv/bin/python tools/numerical_validation/qwen35/interpretability.py patch --split confirm
.venv/bin/python tools/numerical_validation/qwen35/interpretability.py analyze
```

结果放在 `runs/interpretability/v1/`。`prepare` 已有输入时保持冻结文件；每条成功结果带二进制、制品与请求身份，重复执行跳过同身份结果，身份变化或既有失败则明确拒绝。探索组分析后发布 `selection.json` 冻结候选层，之后才运行确认组；确认组不得用于重新选层。每条完成后是退出与恢复的安全边界，重启重复同一命令即可续接；中断的当前条目从头重做，不承诺生成缓存持久化。此版本是有界实验工具，不是通用解释平台。

## 计算边界重构的性能与资源对照

[benchmark.cpp](benchmark.cpp) 是无中间观测、无张量导出的原生 worker，直接调用模型主路径。[benchmark.py](benchmark.py) 冻结重构前 `5adc015` 和当前工作区的构建输入，生成来源收据，分别构建后串行交替运行。历史副本仅增加测量目标，并将同一 worker 中的 Tensor、切片、宿主读取和峰值查询改写成当时的 API 拼写；不修改历史模型、算子或正式工作区，不复制权重，不导入 research 或 tests。

准备和两份 Release 构建按 512 MiB 新增峰值预检；完整模型运行按 64 MiB 小型报告峰值预检，每个 worker 再调用正式资源模块检查。任何阶段不满足卷空间安全线时拒绝。该估算不包括新下载模型或新建工具环境，本流程要求固定 SDK 与活动制品已经存在；仍需阶段性盘点项目总占用。两轮隔离 Release 构建与真实模型七轮重复测量均已执行；当前 Release 数值探针另经独立参考复验通过。第二轮在较低观测负载下的计时中位数接近，但与首轮差异尚未解释、逐对仍有离散；两份完整报告及逐样本审查均保留在 runs/，耗时验收继续待审，不宣称无性能回归。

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

每个 worker 有 90 秒超时，异常或中断时终止并回收；已完成进程的记录逐次原子写入。中断报告标为 interrupted，失败标为 failed，均无成功汇总；重跑需要新目录，不把部分结果当完整对照。完整测量只产生 `measurement_complete_review_required`，须结合系统波动解释耗时和内存差异后，才更新决策 0004 的验收状态。准备、两份构建和完整模型运行成功路径均已实际执行，亦保留先前空间不足及 Metal 沙箱拒绝证据；当前结论及复测要求见[仓库现状](../../../docs/status.md)和[证据快照](../../../evidence/current.json)。
