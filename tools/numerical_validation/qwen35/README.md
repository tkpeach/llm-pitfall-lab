# Qwen3.5 数值对照开发工具

本目录提供开发与运行诊断能力：对显式输入执行原生/参考前向，观测中间张量和状态，比较数值与分块漂移，输出报告。工具不是测试用例，不导入 `tests/`，也不由正式 C++ 推理路径隐式调用。

| 文件 | 职责 |
| --- | --- |
| [compare.py](compare.py) | 接受 `--input` 文本消息 JSON，组织资源预检、独立进程、三种分块方式及数值报告 |
| [reference.py](reference.py) | 固定 MLX-LM 参考执行和逐层观测，独立进程运行 |
| [probe.cpp](probe.cpp) | 调用正式 C++ 模型执行输入并导出中间张量、混合状态及短生成 |
| [gdn_backward.cpp](gdn_backward.cpp)、[gdn_backward.py](gdn_backward.py) | 有界 GDN 六类梯度与独立上游运算参考的对照 |
| [training.cpp](training.cpp)、[training.py](training.py) | 显式准备 assistant mask；正式目标 loss/LoRA/Adam 的独立数值对照、adapter 重载及真实暂停后的新进程恢复 |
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

## 性能测量工具

[benchmark.cpp](benchmark.cpp) 提供无详细观测的原生测量 worker；[benchmark.py](benchmark.py) 提供来源冻结、隔离构建、交替测量、同版本控制及报告能力。重构比较的固定基线、测量协议、操作说明和实测证据由[决策 0004 附件](../../../decisions/0004-model-compute-boundary/performance.md)维护。工具运行结果不自动代表项目性能验收通过；当前能力与限制见[仓库现状](../../../docs/status.md)。

## 目标训练与完整恢复

训练 worker 调用正式 `src/training/`，保持同一模型前向与既有 BF16 GDN Metal 主路径；Python 只准备数据、运行独立参考和驱动进程。输入上限 128 token、16 条样本，短运行总目标步数 1–8；仅验收两条 23-token 数字回答，不读取候选封存 test。数据、配置和模型身份不符时拒绝，不自动从头训练。完整契约、命令、状态布局、当前证据与限制统一见 [D5 短验证](../../../docs/training-validation.md)。关闭测试仍构建 `lab_gdn_backward_probe` 与 `lab_qwen35_training_probe`；固定验收及状态破坏用例属于 [tests/training/](../../../tests/training/test_target.py)。

候选 dev 中文订单零样本生成、严格评分和订单分组报告见[任务基线](../../../docs/task-spec.md#候选开发集的固定-4b-基线)。
