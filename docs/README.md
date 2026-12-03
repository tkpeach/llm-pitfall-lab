# 项目文档总入口

本文件是 `docs/` 的唯一总入口，负责按需导航和目录职责说明。仓库首页是 [根 README](../README.md)，协作约束见 [AGENTS.md](../AGENTS.md)。新对话接手项目时，从这三个入口读取当前仓库，不依赖之前的聊天记录推断项目结构或决策。

## 阅读顺序与内容归属

接手项目先读 [AGENTS.md](../AGENTS.md)，再到 [仓库现状](status.md) 核对已验证能力、证据和下一步。复习机制与实验从 [学习记录](../learning/README.html) 进入，模型相关笔记见 [模型知识导读](../learning/topics/model-knowledge-guide.html)。

| 要做的事 | 阅读入口 |
| --- | --- |
| 确认学习范围、模型和任务 | [学习规格](learning-spec.md) · [模型路线](model-plan.md) · [任务契约](task-spec.md) |
| 构建程序或执行日常检查 | [构建与检查](build.md) · [资源规则](resource-policy.md) |
| 修改模块或设计验证 | [一期设计](design.md) · [实现约定](implementation.md) · [重要决策](../decisions/README.md) |
| 准备语言模型制品并比对前向 | [固定目标模型短验证（D4）](model-validation.md) |
| 对照短训练、暂停和恢复 | [目标训练与恢复短验证（D5）](training-validation.md) · [受控写入与检查点](checkpoints.md) |
| 更新文档或审查验收证据 | [维护约定](maintenance.md) |

各文档分别维护所属领域的具体规则，本入口不重复定义。需求和约束决定设计，设计不能自行放宽需求。若文件间出现冲突，应核对用户已确认要求并修正文档，不从历史调研或旧代码中任选一个版本作为当前规范。

## 项目目录职责

| 位置 | 职责与使用边界 |
| --- | --- |
| 根 `README.md` | 项目目标、范围、实现方式、基本使用和文档入口 |
| 根 `AGENTS.md` | 长期工程原则、学习实践方式及接手项目的必读指引 |
| `docs/` | 当前有效的需求、约束、实现约定、任务规范和设计；不放选型讨论过程 |
| `configs/` | 正式机器可读配置；当前 `resources.toml` 定义磁盘规则，资源预检只保护明确接入的操作 |
| `fixtures/` | 小型可审查合成样例；契约样例与候选评估种子分开，数据状态及复核要求见任务规范 |
| `src/` | 正式 C++ 模块与共享文件原语；包含计算、任务、资源、检查点、训练运行控制、目标 LoRA/Adam 步骤和固定目标语言模型；入口与模块 `CMakeLists.txt` 管理目标和依赖；不依赖旧原型。模型通过项目 Tensor API 使用当前 MLX 实现，写入会话属于 storage；完整状态见 status.md |
| `tools/model_artifacts/` | 显式模型制品工具；[Qwen3.5 工具入口](../tools/model_artifacts/qwen35/README.md) 维护下载、转换规则、完整性审计与复现比较，不被正式 C++ 运行调用 |
| `tools/numerical_validation/` | [Qwen3.5 数值对照入口](../tools/numerical_validation/qwen35/README.md) 维护开发/运行诊断所需的参考执行、原生观测、显式残差读出/替换、无详细观测的性能对照、梯度/更新及新进程恢复对照和报告；实验问题与解释结论归学习专题；不依赖测试，关闭测试仍可构建原生探针 |
| `tests/` | 仅维护仓库设计目标的契约、集成与验收测试，以及仓库检查器；测试可调用制品或数值对照工具，但不拥有这些能力的实现；`CMakeLists.txt` 集中注册测试 |
| 根 `CMakeLists.txt`、`CMakePresets.json`、`cmake/` | C++23 构建、统一开发构建目录、SDK 集成和构建时信息 |
| `cmake/mlx/` | MLX 构建集成与 SDK 定位、版本及必要文件校验；不承担模型执行 |
| `third_party/` | 固定版本的原生依赖及其来源、许可证与校验信息；当前包括 JSON、TOML 库及混合精度 GDN 内核的来源与许可 |
| `docs/status.md` | 当前实现、验证边界、代码入口与下一步；逐项审查证据是否足以支持状态结论 |
| `evidence/current.json` | 唯一当前验收快照，记录当前结论、代码身份、环境和必要检查证据；决策相关的测量与复验过程随对应决策保存，普通版本历史由 Git 管理 |
| `learning/` | [HTML 学习笔记](../learning/README.html)、[按方法组织的观察报告](../learning/experiments/README.html)与有复习价值的真实问题案例；`assets/` 提供离线阅读样式和交互 |
| 根 `pyproject.toml`、`uv.lock`、`.python-version` | MLX C++ SDK 供应与 Python 辅助工具环境，不是正式 Python 应用 |
| `.venv/`、`.cache/` | 本机环境和缓存，不提交 Git，占用计入项目预算 |
| `decisions/` | 重要决策的理由、取舍、演变及其附属证据；组织与导航见[决策记录](../decisions/README.md) |
| `research/` | 历史调研、有限机制验证及旧原型；正式运行不得导入代码、读取运行时配置或隐式依赖其环境 |
| `runs/` | 本机构建文件、实验输入输出、报告与检查点，不提交 Git，占用计入项目预算 |

参考资料按用途分别存放：

- [模型选型归档](../research/model-selection/README.md)：候选评估和模型可行性探测。
- [C++ / MLX 机制验证](../research/cpp-feasibility/README.md)：原生计算、梯度、状态恢复等实验和证据。
- [旧 Python 原型](../research/python-prototype/README.md)：仅供阅读与局部对照，不是第二套正式实现。

历史实验可显式复现，但其结论不能自动计入正式 C++ 模块或完整目标模型的验收。

## 按需维护

入口保持简洁，详细规则只在对应专题维护；改变目录或文档归属时更新本索引。进行代码或验收变更时读取 [维护约定](maintenance.md)，整理学习内容时读取 [学习记录约定](../learning/README.html)。
