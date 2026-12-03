# 固定目标模型训练与恢复短验证

本页维护 D5 的数值、状态与恢复契约。目标与边界见[一期设计](design.md#首轮关口)、[模型路线](model-plan.md)、[资源规则](resource-policy.md)，已完成程度见[仓库现状](status.md)。D5 是真实固定 4B 模型的短更新关口，不是长训练、任务效果或一期后训练全部验收。

## 数值与参数契约

- 基座沿用 D4 的固定语言 affine 4-bit/group-64 制品，普通前向、BF16 GDN Metal 内核和 FP32 GDN 原生主路径保持；BF16 一阶 VJP 在反向中使用 MLX 运算重放递推，状态和衰减保持 FP32，浮点输入梯度遵循输入 dtype。混合归一化门控的 FP32 SiLU、乘法与回转 BF16 位于同一编译边界；梯度对照不能只匹配代数公式。重放不是前向兜底，不宣称高阶导数或任意 vmap 已验收。
- 先对照小规模分组 head、非零初始状态的六类梯度（Q/K/V/decay/beta/初始状态），并检查输出与末状态两条 cotangent。解析例与分块反向验证独立于目标模型。Python 参考使用固定 MLX-LM 的 `gated_delta_ops` 自动微分；正式 C++ 不调用 Python。
- LoRA 作用于全部 32 层混合子层的输出投影：24 个 `linear_attn.out_proj`、8 个 `self_attn.o_proj`。首轮 rank=2、scale=1、dropout=0，A 为 FP32 随机初值、B 为零；64 个具名可训练张量，原量化参数及归一化参数冻结。跨层梯度覆盖完整模型，不能用只训练末层替代。
- 低秩分支采用 `base(x) + (scale * ((x @ A) @ B)).astype(x.dtype)`，与固定上游 LoRALinear 的计算顺序保持一致。FP32 adapter 值参与混合精度前向。
- 输入为显式准备的单条无 padding token 序列，labels 与输入等长，mask 只能为 0/1 且至少有一项有效；loss 为 FP32 token 交叉熵的有效位置均值。辅助准备将完整聊天序列右移一位，只监督 assistant 回答与结束标志，不监督 prompt。短合成数字回答用于数值/恢复验证，不作为中文抽取训练集或任务效果证据，不使用候选封存 test。
- 优化器为常数学习率 Adam，首轮学习率 0.0001、betas=(0.9,0.999)、epsilon=1e-8、bias correction=false、无 weight decay；显式与固定 MLX Python Adam 对照。当前 C++ SDK 没有原生 optimizer 接口，正式训练层组合项目张量运算实现该有限更新。

以下容差在目标对照前固定，失败先定位，不直接放宽：

| 对象 | 判据 |
| --- | --- |
| dtype、shape、可训练名称及标签/mask | 严格相同；输入非法、梯度或状态非有限必须拒绝 |
| 小型 GDN 梯度 | 每项 scaled RMSE ≤ 0.03，最大绝对误差 ≤ 0.01；另外通过解析读出及整段/分块梯度检查 |
| 目标 loss（含一步更新状态中的 loss 历史） | 绝对误差 ≤ 0.001；同一步的 RNG 与样本 ID 保持原整数类型、逐项严格相同 |
| 目标 adapter 梯度 | 每个张量 scaled RMSE ≤ 0.03，最大绝对误差 ≤ 0.01；预期零梯度单独检查，首步 B=0 时 A 梯度为零不算能力缺失 |
| 一次 Adam 更新及两个 moment | 每项 scaled RMSE ≤ 0.01，最大绝对误差 ≤ 0.00001 |
| adapter 保存后新进程重载 | 参数逐项严格相同，同输入 logits/状态及 loss 严格相同 |
| 连续训练与新进程恢复 | adapter、moment、RNG、损失历史、样本顺序、步数/数据进度和配置身份逐项严格相同 |

scaled RMSE 使用参考张量 RMS 作为尺度，零参考单独按绝对误差检查。数值一致不代表训练能提高任务效果，也不保证长序列的时间/内存适配。

## 完整恢复状态与运行边界

| 要验证的路径 | 操作阶段 | 判据 |
| --- | --- | --- |
| 完整续训 | 完成更新 → 响应暂停信号 → 发布检查点并退出 → 在新进程指定版本续训 | 与连续训练比较 adapter、Adam moment、RNG、损失历史、样本顺序及进度 |
| adapter 重载 | 保存 A/B → 在新进程加载 → 用同一输入执行 | 检查参数、logits、状态及 loss 一致 |
| 拒绝损坏或不匹配的状态 | 核验文件与可信运行身份 → 核对训练状态语义 | 错误身份或损坏在继续更新前被拒绝 |

训练状态包含 adapter 配置与全部 A/B、Adam 一阶/二阶 moment、optimizer/global step、常数学习率配置、项目显式 RNG key、样本选择/消费进度及历史、模型制品/模板/数据/运行配置身份。每条样本从空混合缓存开始，因此训练请求缓存不跨更新保存；只在完整 optimizer 更新并显式求值后保存，不发布未提交更新。

暂停和恢复复用正式 runner 与 checkpoint 容器：收到 SIGINT/SIGTERM 后在安全更新边界保存，退出 worker 并释放资源；恢复必须显式指定有效版本并核对可信输入身份。不自动挑选“最新”版本，不在恢复失败时从头训练，不覆盖已有发布版本。保存前为源张量文件、暂存副本与新旧检查点预检，使用生产写入会话与清单提交。

首轮生命周期用少量短更新比较连续与暂停后新进程续接，另在新进程只加载 adapter 检查前向一致性。检查错误数据/配置身份、进度与优化器布局缺失/损坏的拒绝行为。worker 必须有时间上限，失败时由驱动终止并回收；长训练/RL 仍须等待该关口完整验收。

## 显式准备、运行与恢复

先按 [构建说明](build.md) 准备固定环境与制品；以下命令从仓库根执行，需要 Metal。已有报告或检查点不覆盖，重新验证应换一个新目录。每个阶段为额外 1 GiB 预检卷安全线，worker 的 MLX 内存上限为 10 GiB；同一数据目录通过非阻塞文件租约禁止并发 worker。此租约不等于磁盘空间预留。

```sh
cmake --preset dev
cmake -S . -B runs/build -DLAB_QWEN35_ARTIFACT="$PWD/runs/models/qwen35-4b-text-4bit"
cmake --build --preset dev
.venv/bin/python tools/numerical_validation/qwen35/training.py prepare --directory runs/d5/manual
.venv/bin/python tools/numerical_validation/qwen35/training.py run --directory runs/d5/manual
ctest --test-dir runs/build -R '^(training\.|compute.gated_delta)' --output-on-failure --no-tests=error
```

`prepare` 只使用本地 tokenizer，不下载。它保存可审查的消息、渲染序列、token、labels、mask、配置与摘要；`run` 再核对这些冻结输入，串行运行独立参考和正式 C++ worker。输出 `report.json` 含命令、二进制身份、容差、逐张量指标、时间、MLX/RSS 峰值及实际检查点名称；大张量和日志仅存于 `runs/`。首次参考明确要求普通前向和微分中的前向 logits 严格相同，避免在不同数值点比较导数。参考因果 mask 使用上游接口的 `return_array=True`，与正式路径的布尔矩阵一致，不使用会在当前 SDK 的微分追踪下选择不同前向路径的字符串简写。

原生 worker 为 `runs/build/tools/numerical_validation/qwen35/lab_qwen35_training_probe`，直接链接正式训练模块，参数为 `ROOT ARTIFACT DATA CONFIG REQUEST`，不调用 Python 模型。请求示例（使用实际绝对输出路径与已发布版本名）：

```json
{"action":"train","steps":3,"resume":"已验证的完整检查点名称","checkpoint":"新的发布名称","output":"/absolute/project/runs/d5/manual/resumed-state.safetensors"}
```

`steps` 为包含既有进度的总目标步数，短 worker 限制 1–8；省略 `resume` 才新建状态。实际 SIGINT/SIGTERM 在完整更新后保存 `checkpoint` 并退出。自动验收的 `pause_after`/`ready` 只提供发送真实信号的有界协调点，不由它们模拟暂停。adapter-only 版本不能当作训练恢复版本。`restore` 动作只核验/导出完整状态，不开始更新；恢复错误直接退出。原生 tokenizer、通用训练 CLI、批量/梯度累积和长运行不属于此工具的当前能力。

关闭测试的构建也可使用同一工具：

```sh
cmake --preset dev -B runs/d5/release -DBUILD_TESTING=OFF
cmake --build runs/d5/release -j 2
.venv/bin/python tools/numerical_validation/qwen35/training.py prepare --directory runs/d5/standalone
.venv/bin/python tools/numerical_validation/qwen35/training.py run --directory runs/d5/standalone --binary runs/d5/release/tools/numerical_validation/qwen35/lab_qwen35_training_probe
```

这些独立 Release 命令已在本机执行；示例目录若已存在，请改用新目录。完成后执行 `cmake --preset dev` 恢复日常编译数据库指向。

## 自动检查与当前证据

- `training.contracts` 检查非法 tokens/labels/mask 与 Adam 参数；`training.loss` 对照均匀分布的解析 loss/梯度和零监督位置。
- `compute.gated_delta` 检查解析、六类梯度及分块；`compute.gated_delta_reference` 以两组分组 head、非零初态和双 cotangent 对照独立上游运算参考。
- 显式设置 `LAB_QWEN35_ARTIFACT` 后注册 `training.target`：64 项梯度、195 项一次更新状态、924 项冻结基座、130 项 adapter 重载观测、195 项连续/新进程恢复状态，以及错误身份和八类语义破坏的拒绝；三步后全部 A/B 均已改变。语义破坏用例重算容器摘要，确保由训练层拒绝，不以摘要失配代替。该用例的暂存目录在通过后删除，报告写到构建目录；失败时保留暂存目录供诊断，需人工清理。
- `training.worker_lease` 在不初始化 GPU 的情况下验证并发拒绝。worker 与 Python 子进程均有超时和失败回收；进程已退出才启动下一阶段。

当前固定 4B、两条 23-token 样本、每条最后两个 token 监督的 D5 短关口已通过目标行为验证。loss 与 64 项梯度、一次更新及 moment 的独立参考误差为 0；真实信号暂停后新进程续接与连续三步严格一致。实际代码身份、报告、全部检查结果和资源由 [当前快照](../evidence/current.json)维护。此结论不代表长序列、长训练、任务收益、完整 SFT/RL 或完整一期已完成。
