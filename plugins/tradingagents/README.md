# TradingAgents 评审插件

用已有材料质询一个论点、评审一份提案或复盘一次判断。只有五个手动入口；辩论、风险委员会和三情景是内部方法。只接受合成案例或明确提供的公开资料。不取行情、不接账户、不交易。它不是 TauricResearch 官方插件。

## Claude Code 快速开始

在仓库根目录运行，依赖 Claude Code 和 Python 3.9+，不需要 LangGraph、单独的数据服务或全局安装。

```sh
command claude --plugin-dir "$PWD/plugins/tradingagents"
```

在新会话输入 `/tradingagents:help`。想先看一份有确定结果的合成记录，用 `/tradingagents:review 回放样例`。普通启动不加载此插件。也可运行 `python3 -IB plugins/tradingagents/build.py`，把输出的 ZIP 路径传给 `--plugin-dir`。旧包内容不同则使用 `--output <新路径.zip>`，不会覆盖原文件。

| 命令 | 交付结果 | 例子 |
|---|---|---|
| `/tradingagents:help` | 只解释和推荐，不分析 | `/tradingagents:help 辩论和风险检查怎么选？` |
| `/tradingagents:auto-mode` | 识别目标，选择一次并执行 | `/tradingagents:auto-mode 用合成样例检验转单能否推高收入，重点看下行风险` |
| `/tradingagents:challenge` | 反例、未决分歧、证伪信号，不评级 | `/tradingagents:challenge 用合成样例做两轮多空辩论，再检查风险` |
| `/tradingagents:review` | 研究经理裁决、模拟提案、风控、终裁 | `/tradingagents:review 评审样例` |
| `/tradingagents:reflect` | 当时的过程质量、后来结果、归因 | `/tradingagents:reflect 复盘样例` |

**选入口看你要的答案。** 「这份报告哪里可能错」是 challenge；「整份提案是否成立」是 review；「上季判断为何落空」是 reflect。想要两种解释正面交锋就说「辩论」，只关心损失路径就说「只看风险」。无需另找命令。`auto-mode` 仅作用于当前请求，不是常驻模式。路由由宿主按[共享选择表](references/routing.md)判断，不是关键词分类器。

### 自备材料

把论点和来源随命令提供，或传入一份 [case.json](examples/case.json) 结构的本地文件。完整评审需要四类材料。质询允许只给一类证据；只有观点时只能做未核实的假设质询。复盘按 [reflection.json](examples/reflection.json) 将后续结果与当时材料分开。公开证据使用原始 URL 和可获知日期。请勿提交个人数据。新记录在工作目录另存，不修改示例。

### 独立角色与边界

五个 Skill 都设置 `disable-model-invocation: true`。八个角色注册在 `tradingagents:` 命名空间下，设置 `tools: []`，仅处理主持人提供的步骤包。角色注册不是权限沙箱，不会关闭宿主原有工具；未加载插件的会话最适合其他研究任务。实际独立执行受宿主和授权约束，有额外模型开销。禁止委派或没有独立上下文时须注明共享上下文模拟；明确要求独立评审时不能静默降级。四类材料摘要由主持人整理，双方顺序交锋，不是盲评。

### Codex 复用

在一个没有同名技能的新项目内指定输出位置，例如从本仓库执行：

```sh
python3 -IB plugins/tradingagents/build.py --codex --output /path/to/project/.agents/skills/tradingagents
```

在目标项目中使用 `$tradingagents help`、`$tradingagents auto-mode …` 或 `$tradingagents review 回放样例`。Codex 版是一个显式调用的 Skill，使用相同的流程、方法、角色正文、脚本和示例。不会将 Claude 的角色声明当作 Codex 原生角色注册，也不要求修改宿主配置。

## 验证

以下命令均从仓库根目录运行。脚本只校验和发放步骤包，不能独立生成投资判断。

```sh
python3 -IB -m unittest discover -s plugins/tradingagents/tests -v
python3 -IB plugins/tradingagents/tests/check_hosts.py
python3 -IB plugins/tradingagents/scripts/review.py plugins/tradingagents/examples/case.json plugins/tradingagents/examples/turns.jsonl
```

第二项要求本机已有 `claude` 和 `codex`。它只检查命令及角色发现，不发送模型任务。第三项应输出 12 步、`complete` 和 `Hold`。省略末尾的记录参数查看首步；加 `--mode challenge --method debate --method risk` 试组合质询；使用 `--mode reflect` 和复盘案例查看不含事后结果的第一包。详见[证据与执行契约](references/evidence-protocol.md)。

结构校验可拦截漏步、越权引用、部分空泛回应、重复英文评级和超轮。无法证明事实真实、语义无矛盾、观点独立或投资有效。无自动历史结算或收益回测。

## 方法来源

评审顺序参照 TradingAgents [v0.7.1 建图](https://github.com/TauricResearch/TradingAgents/blob/c4544913a14ed3df5f1ed7b9e8483270ce20682a/tradingagents/graph/setup.py#L109-L187)与[轮次控制](https://github.com/TauricResearch/TradingAgents/blob/c4544913a14ed3df5f1ed7b9e8483270ce20682a/tradingagents/graph/conditional_logic.py#L12-L33)。质询和情景方法参考 [v1.0.3 thesis-review](https://github.com/TauricResearch/TradingAgents/blob/1d94c9c3a81567987d56b14b093f98fa995b71cd/specs/skills/thesis-review/SKILL.md) 与 [scenario-analysis](https://github.com/TauricResearch/TradingAgents/blob/1d94c9c3a81567987d56b14b093f98fa995b71cd/specs/skills/scenario-analysis/SKILL.md)。本项目独立实现本地记录协议，并非两代上游运行时的等价复现。
