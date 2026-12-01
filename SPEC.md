# hermes-router — 多模型任务路由派发原型规格与验收基线（SPEC）

> **文档角色**：本文件是 `hermes-router` 原型的唯一权威范围约束与验收基线。所有里程碑实现与验收均须对照本文档执行；任何未获用户批准的重型框架引入、参数硬编码或安全红线放宽均视为偏航。

---

## 1. 目标与边界

### 1.1 系统总目标
构建一套**独立可运行、零重依赖、参数全外置、可闭环校验并推 GitHub** 的个人多 Agent 任务路由与并行派发引擎，解决“一个统一入口管理市面上多家可用模型”的成本与质量平衡问题：
1. **规模分流**：小任务直接单模型直通，避免过度编排放大 token 消耗；超过阈值的大型任务拆解为依赖有序的 DAG 子任务。
2. **特性与成本感知并行派发**：按模型能力标签、计费水平与历史实绩动态路由，并行在隔离 `git worktree` 中执行。
3. **混合验收与自动升级**：程序硬校验优先 + 独立评审模型复核；失败先带错自修，再自动升级（Escalate）至高一档模型，触发预算上限即熔断。
4. **Hermes 兼容记忆与路由自学习闭环**：内置 Hermes 风格双层记忆（字符受控静态快照保 Prompt Cache + SQLite WAL/FTS5 跨会话检索与模型实绩账本），把每次派发的通过率与真实返工成本回写至路由权重，并预留标准薄适配层对接 `NousResearch/hermes-agent`。

### 1.2 首期验证靶场
- **跨文件代码改造与代码审查**：具备天然的模块作用域边界、Git Worktree 并发隔离条件与确定性测试/Diff 验收门禁，便于客观量化“全顶配单模型 vs 分级路由并行”的真实成本与通过率 ROI。

### 1.3 明确非目标（反偏航清单）
严禁在原型中出现以下行为：
1. **禁止硬编码模型与参数**：代码中严禁写死具体模型名称、厂商 URL、token 单价、复杂度阈值、重试次数、预算上限或记忆字符预算；全部由外部配置文件注入。
2. **禁止重型框架与外部服务依赖**：不引入 LangGraph、CrewAI、AutoGen、Docker、Redis、PostgreSQL 或 Celery；核心运行依赖锁定为 **Python 3.11+ 标准库**（含 `tomllib`、`sqlite3`、`asyncio`、`urllib`、`decimal`）。
3. **禁止浮点数计费**：所有费用、单价、预算余额与 ROI 对比均使用 `Decimal` 精确计算。
4. **禁止静默改写目标仓库默认分支**：所有代码执行只在独立 `git worktree` 与临时集成分支中进行；绝不自动 `git push` 或修改用户 `main` 分支，交付物为已验证的集成分支或补丁。
5. **禁止密钥泄漏**：API Key、Token、Bearer 等凭据仅经环境变量或权限为 `0600` 的本地 `.env` 注入，严禁写入配置文件、SQLite、记忆文件、日志或 Git 历史。
6. **禁止做聊天软件多端 Gateway**：本原型专注核心路由与记忆引擎，消息平台接入留给外部入口（如 Hermes Agent）。

---

## 2. 技术栈与目录结构

- **运行环境**：Python 3.11+（本机已核实 `/opt/homebrew/bin/python3.12`），独立项目 `.venv`（`--without-pip` 可运行核心与标准库测试）。
- **配置格式**：TOML（由标准库 `tomllib` 读取，支持注释且零外部依赖），仓库仅提交 `*.example.toml` 模板，真实 `config/models.toml`、`config/routing.toml` 与 `.env` 列入 `.gitignore`。
- **持久化存储**：单文件 SQLite（WAL 模式 + FTS5 全文检索扩展），默认位于 `state/router.sqlite`。

```text
hermes-router/
├── SPEC.md                        # 本规格与验收基线
├── README.md                      # 安装、配置、运行与 ROI 核验说明（M3 补全）
├── .gitignore                     # 排除 .env、state/、真实配置与 worktree
├── config/
│   ├── models.example.toml        # 声明式模型注册表模板（能力/单价/限流/Fallback）
│   └── routing.example.toml       # 门槛/路由权重/升级/预算/记忆快照配置模板
├── memories/                      # 运行期静态快照目录（模板可入库，个人内容排除）
│   └── example/
│       ├── SOUL.md
│       ├── USER.md
│       └── MEMORY.md
├── hermes_router/
│   ├── config.py                  # TOML 加载、Schema 校验与环境变量解析
│   ├── models.py                  # ModelRegistry、Capability/Tier 抽象与 Decimal 计费
│   ├── gateway.py                 # 统一 OpenAI-compatible HTTP 网关 + 重试/Fallback
│   ├── gatekeeper.py              # 任务规模门槛判定（直通 vs DAG 拆解）
│   ├── planner.py                 # DAG 规划、JSON 校验、环检测与 write_scope 冲突检测
│   ├── router.py                  # 成本+能力+历史通过率路由器与 Escalation 状态机
│   ├── worktree.py                # Git Worktree 创建、作用域 Diff 审计、拓扑合并与清理
│   ├── verifier.py                # 混合验收（确定性命令 + 作用域/密钥扫描 + 独立模型复核）
│   ├── memory/
│   │   ├── provider.py            # Hermes 兼容 MemoryProvider 抽象协议
│   │   ├── scrubber.py            # 强制前置密钥/敏感信息脱敏拦截器
│   │   ├── snapshot.py            # 热层静态快照（字符预算截断 + 会话冻结保 Cache）
│   │   └── store.py               # 冷层 SQLite WAL + FTS5 索引与模型实绩账本
│   ├── adapters/
│   │   └── hermes.py              # 对接 NousResearch/hermes-agent 的薄适配桥接层
│   ├── report.py                  # 成本对比与 ROI 统计报表（路由实测 vs 全顶配基线）
│   └── cli.py                     # 统一 CLI 入口
└── tests/                         # 全量离线单元测试 + 临时 Git 仓库端到端验收测试
```

---

## 3. 核心机制与契约设计

### 3.1 声明式模型注册表（`models.toml`）
路由与调度逻辑**只引用抽象维度**，不耦合具体厂商或型号：
- `tier`：逻辑能力档位（如 `cheap` < `balanced` < `frontier`，档位顺序由配置文件声明，可扩展）；
- `traits`：能力标签集合（如 `planning`、`coding`、`code_review`、`long_context`、`fast_edit`、`test_gen`、`reasoning`）；
- `pricing`：`input_per_1m`、`cached_input_per_1m`、`output_per_1m`（均以字符串配置、解析为 `Decimal`）；
- `limits`：`max_context_tokens`、`max_output_tokens`、`max_concurrency`、`timeout_seconds`；
- `fallback_models`：接口超时、429 限流或 5xx 故障时的自动降级备选 ID 列表；
- `provider`：`base_url`（标准 OpenAI-compatible）、`api_key_env`（环境变量名）、可选自定义 header（如 OpenRouter 标头）。

### 3.2 规模门槛（Gatekeeper）与 DAG 规划契约
- **Gatekeeper 判定**：根据 `routing.toml` 配置的软/硬条件（预估影响文件数、任务描述复杂度指标、用户显式 `--mode auto|direct|dag`），决定：
  - `direct`：低于拆分门槛，直接派发给满足能力要求的单个性价比模型执行并验收；
  - `dag`：超过阈值，交由具备 `planning` 能力标签的模型生成结构化 DAG JSON。
- **DAG 节点硬契约（必须通过静态校验，任一违规打回 Planner 修正）**：
  - `node_id`（唯一标识）、`title`、`task_type`（如 `code_edit` / `test_write` / `code_review` / `refactor`）；
  - `deps`：前置依赖 `node_id` 列表（**强制拓扑无环检测**）；
  - `required_traits` 与 `min_tier`：该节点最低能力要求；
  - `read_scope` 与 `write_scope`：允许读/写的相对路径前缀或 glob 列表；**静态规则强制校验：任意两个可并行执行（互无先后依赖）的节点，`write_scope` 严禁存在交集**；
  - `verify_cmds`：该节点专属的确定性验证命令列表（如定向 `pytest` / `ruff` / `mypy`）；
  - `acceptance_criteria`：面向独立评审模型的简明验收条目；
  - `max_cost_usd`：单节点硬预算上限（缺省继承 `routing.toml` 默认值）。

### 3.3 成本感知路由与自动升级（CostRouter + Escalation）
1. **候选过滤**：筛选出满足 `required_traits`、`tier >= min_tier`、未处于故障熔断期、且上下文容量足够的模型。
2. **动态期望成本评分（不写死权重）**：
   - 从记忆层冷库读取各候选模型在当前 `task_type` 下的历史实绩 `(attempts, first_pass_rate, avg_cost_usd)`；
   - 当样本量 `< min_samples`（可配）时，采用贝叶斯/线性平滑将其与配置先验通过率混合，避免冷启动震荡；
   - 估算真实期望成本：`effective_cost = estimated_unit_cost / max(smoothed_pass_rate, pass_rate_floor)`，在满足质量下限的前提下优先选择期望成本最低者。
3. **失败重试与自动升级状态机**：
   - 节点验收失败 → 若同档重试次数 `< max_same_tier_retries`，携带**确定性失败日志 + 评审缺陷定位**在同一档位重试；
   - 仍失败 → 若当前档位 `< max_escalation_tier` 且剩余预算充足，自动 **Escalate 升至下一档位**继续执行；
   - 任一节点触达单节点预算上限、整任务总预算上限或最大升级次数 → 立即熔断终止该分支，保留工作现场与完整失败证据，等待人工介入。

### 3.4 Git Worktree 并行执行与混合验收（Worktree + Hybrid Verifier）
1. **隔离执行**：每个就绪节点在 `<repo>/.worktrees/<run_id>/<node_id>`（或配置的临时目录）拉出独立分支并行执行，互不干扰。
2. **三段式混合验收门禁（顺序执行，短路拦截）**：
   - **闸门 A（作用域与安全扫描）**：比对 `git diff --name-only` 是否 100% 落在节点 `write_scope` 内；对新增/改动 diff 执行 `SecretScrubber` 扫描，发现疑似明文密钥或越界文件直接判 `FAIL`。
   - **闸门 B（确定性命令校验）**：在节点 worktree 内运行 `verify_cmds`，记录退出码与截断日志；非零退出直接判 `FAIL`。
   - **闸门 C（独立模型语义复核，可按配置开启/仅对高风险节点启用）**：将任务目标、diff 与闸门 B 输出交给**独立评审模型（硬规则：禁止与产出该补丁的模型为同一模型实例，若配置中仅剩同模型须显式降级标记）**，输出结构化 JSON：`{"verdict": "PASS"|"FAIL", "issues": [...]}`。
3. **拓扑合并闸门（Merge Gate）**：所有节点通过后，按 DAG 拓扑序逐个合入临时集成分支 `router/<run_id>` 并执行全量回归命令；若出现合并冲突，标记冲突节点交由高档位模型解决并重跑回归，全绿后输出集成报告与分支指针。

### 3.5 Hermes 兼容记忆层（`MemoryProvider` + SQLite WAL/FTS5）
1. **热层：静态预算快照（保 Prompt Cache）**
   - 启动会话时一次性读取配置指定的 `SOUL.md`、`USER.md`、`MEMORY.md`，严格按 `routing.toml` 中各文件字符上限截断并冻结为不可变前缀快照，同一 `run_id` 期间绝不中途改写系统前缀。
2. **冷层：SQLite WAL + FTS5 核心表契约**
   - `runs`：`run_id`, `repo_path`, `mode` (`direct`|`dag`), `status`, `budget_limit_usd`, `actual_cost_usd`, `baseline_frontier_cost_usd`, `created_at`, `finished_at`
   - `dag_nodes`：`run_id`, `node_id`, `task_type`, `deps_json`, `write_scope_json`, `min_tier`, `status`, `final_model_id`, `attempts`, `cost_usd`
   - `dispatch_attempts`：`id`, `run_id`, `node_id`, `attempt_no`, `model_id`, `tier`, `input_tokens`, `cached_tokens`, `output_tokens`, `cost_usd`, `latency_ms`, `outcome` (`PASS`|`VERIFY_FAIL`|`API_ERROR`|`SCOPE_VIOLATION`|`BUDGET_ABORT`), `error_summary`, `created_at`
   - `memory_entries` + `memory_fts`（FTS5 虚拟表）：`id`, `kind` (`task_pattern`|`failure_lesson`|`routing_note`), `task_type`, `tags`, `content`（强制过 `SecretScrubber`）, `source_run_id`, `created_at`
   - `model_stats`（可由 `dispatch_attempts` 聚合或物化更新）：按 `(model_id, task_type)` 统计总次数、一次通过率、最终通过率、平均延迟、平均单次与含返工真实成本。
3. **标准 `MemoryProvider` 抽象接口（对齐 Hermes 插件契约）**
   - `freeze_snapshot() -> SnapshotContext`
   - `prefetch(query: str, task_type: str | None, limit: int) -> list[MemoryHit]`
   - `record_attempt(attempt: DispatchAttempt) -> None`
   - `sync_run_summary(run_summary: RunSummary) -> None`
   - `get_model_stats(task_type: str) -> dict[str, ModelPerformance]`
   - **安全铁律**：所有写操作（包括 `sync_run_summary`、`record_attempt` 与错误日志落库）必须强制经过 `SecretScrubber`，匹配到密钥模式时替换为 `[REDACTED:<rule>]` 并记录脱敏计数。

---

## 4. 分阶段里程碑与硬性验收门禁

每个里程碑完成后，必须提供：**改动清单 + 一键复现验收命令 + 实际运行输出证据**，验收通过后再推进下一阶段。

### 里程碑 M1：配置驱动骨架 + DAG 静态校验 + 成本路由/升级状态机 + Hermes 记忆层（全离线）
**交付物**：
- `config.py`、`models.py`、`gatekeeper.py`、`planner.py`、`router.py`、`memory/{provider,scrubber,snapshot,store}.py`；
- 可运行的离线 Mock 网关与端到端模拟脚本；
- 完整 `tests/` 单元测试套件。

**M1 硬性验收门禁**：
1. 独立 `.venv`（Python 3.12 `--without-pip`）下运行 `python -m unittest discover -s tests -v` 全绿，零第三方依赖；
2. 静态校验测试覆盖：DAG 环检测拦截、并行节点 `write_scope` 重叠拦截、缺字段/非法档位拦截；
3. 路由与计费测试覆盖：`Decimal` 精确计费（含 `cached_tokens` 折价）、同档失败重试 → 自动 Escalation 升级高一档模型、单节点与整任务总预算熔断；
4. Hermes 记忆层测试覆盖：静态快照字符截断与同会话不可变性、SQLite WAL + FTS5 检索命中、`SecretScrubber` 对常见 API Key / Bearer / 私钥模式 100% 脱敏拦截、以及“历史通过率下降导致下次自动切换至更优性价比模型”的闭环反馈测试。

---

### 里程碑 M2：OpenAI-compatible 真实网关 + Git Worktree 并行执行 + 混合验收与合并闸门 + CLI
**交付物**：
- `gateway.py`、`worktree.py`、`verifier.py`、`cli.py`；
- 基于真实临时 Git 靶场仓库的集成测试（含离线本地 HTTP Mock Server 驱动的真实 `git worktree` 并行改造测试）。

**M2 硬性验收门禁**：
1. 在真实临时 Git 仓库上跑通 3 节点并行 DAG（2 个并行改造节点 + 1 个依赖汇总/测试节点）：确认独立 worktree 创建、并行执行无互相覆盖、验收通过后按拓扑序合入临时分支 `router/<run_id>`、原 `main` 分支零变动、清理后无残留脏 worktree；
2. 越界写与密钥拦截实测：节点改动超出 `write_scope` 文件或写入模拟 API Key 时，闸门 A 100% 拦截拒收；
3. 失败升级端到端实测：故意让低档模型在某节点单测失败 → 触发带错日志重试 → 升级至高一档模型产出通过单测的补丁 → 独立 Reviewer 模型（与执行模型不同）验收通过 → 合并回归全绿；
4. 网关容错实测：模拟超时、HTTP 429、HTTP 500、脏 JSON 输出，验证自动退避、Fallback 切换与完整审计落库。

---

### 里程碑 M3：Hermes 适配桥接 + ROI 成本报表 + GitHub 推送就绪验收
**交付物**：
- `adapters/hermes.py`（实现 Hermes `MemoryProvider` 桥接与 `delegate_task` 命名路由对接契约及离线契约测试）；
- `report.py` 与 CLI `report` 子命令（输出单次与累计 ROI 报表：实际花费 vs 全顶配基线估算花费、节省比例、一次通过率、升级率、各模型按任务类型实绩排名）；
- 完整 `README.md`（安装、配置、切换模型、跑靶场演示、接入 Hermes 说明与安全边界）。

**M3 硬性验收门禁**：
1. M1 + M2 + M3 全部自动化测试一键全绿；
2. `report` 命令输出与 SQLite 底层 `dispatch_attempts` 逐笔 `Decimal` 复算 100% 一致；
3. 安全与仓库推送前扫描全通过：工作树与 Git 历史零明文密钥、零真实 `.env` / `.sqlite` / 私人记忆文件、零宿主绝对路径硬编码，达到可直接 `git push` 至 GitHub 的作品级状态。
