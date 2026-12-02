# 从领域问题到研究蓝图

## 选出一个有证据支撑的问题

1. **把问题写具体。** 从主领域的 `problem` 条目出发，写清谁在什么场景遇到了什么限制。读该条目的成员和论文卡，核对作者是否已经解决了其中一部分。以关联 `insight` 的机制和适用条件解释可能的突破口。借用相邻领域时，同时记录来源领域 ID、原假设与迁移后可能失效的环节。
2. **比较可行的解释或方案。** 可以试着组合互补机制、跨域迁移、放松一个默认假设、为反常结果设计区分性测量，或把现有方法推广到新的条件。也可从证据自行构造方案。说明哪一个操作会产生哪一种可观察差异，以及同一结果还有什么别的解释。留下最值得进一步研究的一个候选，并记下有实质影响的淘汰理由。
3. **查最接近的已有工作。** 先用一两句话写出拟主张的贡献，再用至少三组不同检索词查同一核心操作、已有组合与强基线。查 NAS 的条目与领域论文标题，回读最接近的论文卡。在记录中写下实际查询、范围、命中、空结果、阅读位置和局限。逐篇比较研究问题、方法的核心操作、已得结论和自己的增量。发现实质重复就修订或更换候选并复查。
4. **给出有边界的判断。** 用「论文表明」「根据上述材料推断」「建议检验的假设」区分三种陈述。只使用 NAS 快照时，写明查到的最近工作和截至本次检索仍未知的部分，将新颖性标为“仅在该快照内比较，待独立核验”。若用户要核对最新进展，可另查论文官方页面、arXiv 或出版方，记录日期与实际阅读位置，NAS 密钥只交给本地客户端。全文或语料的批量下载走 NAS。

例如，本机快照的问题 `knowledge-distillation-P0002` 和洞见 `knowledge-distillation-I0046` 都包含成员 `m184280`。回查 `paper_id 184280`，得到 2018 年的 *KDGAN: Knowledge Distillation with Generative Adversarial Networks*。读到的摘要已经提出用连续分布近似来降低训练梯度方差。把“降低方差”原样列为新贡献就会重复作者的工作。可以改问“固定师生模型和训练步数后，这个收益会随标签共现强度改变吗？”这句话是用来演示如何形成可检验的问题，仍需单独查重和实验。[NAS 论文卡，需鉴权](https://pbtmcloud.cn:9445/api/v1/papers/184280)

## 选题卡与检索记录

简短问答在对话中交付。要求完整选题文件时，在用户指定目录或当前工作区的 `insightpro-output/` 写以下三个文件。目标有既有成果时为本次任务新建子目录。遵循用户的语言要求。明确要求复现官方输出时，用英文写 `IDEA.md`，并按 `paper_id <number>: <complete title>` 标注库内来源。这是对官方单 Agent 单次选题流程的适配。[官方选题提示](https://github.com/Einsia/InsightPro/blob/main/docs/single_api_copyable_en.md)

| 文件 | 内容与验收 |
| --- | --- |
| `IDEAS.json` | JSON 数组恰含一张卡。依次检查 `title`、`problem`、`mechanism`、`previous_work`、`novelty_check`、`experiment`、`failure_conditions`、`scientific_potential` 均有实质内容。 |
| `IDEA.md` | 让研究者能读懂问题、方法、最接近的工作、为何选它、最小验证和最可能失败之处。库内文献标注完整题名和数字 `paper_id`。 |
| `SEARCH_LOG.md` | 按实际发生顺序记录查询词、接口和无密钥参数、命中的领域与条目、论文 ID、来源链接、具体读到的字段或章节、选题取舍和未排除的风险。记录失败请求和未读材料。 |

`problem` 至少带一个主领域问题条目的真实 ID。`mechanism` 要标明借用的洞见条目 ID、来源领域以及 Agent 新增的操作。正式选题的 `previous_work` 至少包括三篇不同且实际核对过的相关工作。每篇记录 `title`、`url`、`read_depth`、`source_location`、`overlap`、`difference`，库内论文加 `paper_id`。只有 NAS 来源时可用实际读取的 `/api/v1/papers/数字ID` 完整 HTTPS 地址，注明需要鉴权。检索后仍不足三篇时，交付部分证据并明确选题卡尚不符合官方条件。

`novelty_check` 保留实际的 `search_queries`、`closest_work`、`already_done_test`、`remaining_contribution` 和 `unresolved_risks`。在 `scientific_potential` 中说明独立贡献、最强依据、最薄弱环节与成立条件。在 `experiment` 中提出能区分竞争解释的比较，在 `failure_conditions` 中给出足以改变判断的观察。实验数值只能来自实际测量。写出文件后用 JSON 解析器重新打开选题卡，并对照日志抽查其中的 ID 和论文题名。

## 把选定的卡展开成蓝图

以原卡、检索日志、已经读过的论文材料及明确记录的设计理由为输入。若从已有选题接续工作，先核对其来源与核心机制。若只有一句想法，先补必要取证，把推断标清。保存蓝图时写入 `RESEARCH_BLUEPRINT.md`，保留原卡供逐项比较。以下九部分对应官方 Blueprint 顺序。[官方运行说明](https://github.com/Einsia/InsightPro/blob/main/docs/RUNNING.md#research-blueprint) · [官方蓝图实现](https://github.com/Einsia/InsightPro/blob/main/system/runtime/blueprint.py)

| 部分 | 研究者拿到后要能回答什么 |
| --- | --- |
| 1. 标题与核心主张 | 用一两句说明做了哪项改变，预期在哪个条件下改善哪个可观测量。注明这是假设。 |
| 2. 从问题和洞见到设计 | 哪个历史瓶颈启发了选择，哪条文献证据支持哪一步，哪些连接是本轮推断？ |
| 3. 问题定义 | 输入、输出、研究对象、适用范围、可用信息及资源约束是什么？ |
| 4. 方法详解 | 按操作顺序说明机制、数据如何流动、关键量如何计算，以及谁能重复实施。 |
| 5. 一个具体例子 | 用一个输入走完方法，指出哪个中间观察可以区分两种解释。合成数字注明为演示。 |
| 6. 与最接近工作的实质差别 | 用已核验的题名、论文 ID 和阅读位置逐项比较，说明尚未排除的重叠。 |
| 7. 首个验证实验 | 列数据或任务、主指标、强基线、公平对照和移除核心操作的消融。说明资源需求、判定条件和下一步决定。资源与阈值未知时给确定办法。 |
| 8. 贡献、边界与开放问题 | 假设成立能学到什么，什么观察会推翻它，哪些场景仍无法解释？ |
| 9. 相对原卡的新增内容 | 列出新引入的定义、例子、操作、来源和待解决事项。逐项判定是否保留原机制。 |

在结尾记录 `core_mechanism_status` 为 `preserved`、`uncertain` 或 `needs_revision` 并给理由。若核心已改变，应回到选题步骤，将新方案单列并重新查重。需要官方结构化蓝图时另外给出 `RESEARCH_BLUEPRINT.json`，含 `title`、`sections`（1 至 9 的 `number` 和 `content`）、`sources`（实际使用材料的 `path`、`reading_depth`、`used_for`）、`writer_additions`、`unresolved`、`core_mechanism_status`。

用户要求继续做实验、写论文时，移交选题卡、蓝图、检索日志、最小实验及未决条件。在本机 Codex 可将这些材料交给研究写论文版 `$autoresearch`。只有实际执行并验证实验之后，才能把结果写为已观察事实。
