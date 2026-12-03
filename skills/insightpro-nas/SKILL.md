---
name: insightpro-nas
description: 从自建 InsightPro NAS 追溯领域、洞见和论文证据；按官方 Single API 或 Demo 提示词生成并验收选题卡，基于冻结的原卡写研究蓝图。也可区分和调用官方多会话运行器。
---

# InsightPro 研究助手

NAS 提供英文领域、条目和论文卡。语义搜索可输入中英文自然语言，关键词查询优先使用英文。按用户语言解释，不翻译论文身份。正式选题按下表选择条件，实际读取该次运行生成的完整官方提示词。

## 按需使用

- **找领域、找论文或追溯某条结论**。确认对应领域，读相关记录，直接给结果和来源。用户已给条目 ID 或论文 ID 时直接查详情。
- **梳理一个方向的洞见和待解决问题**。各查一类条目，按主题整理。指出适用条件、论文作者当时遇到的瓶颈，以及哪些问题的现状仍待核验。
- **提出选题、比较最近工作、写蓝图**。执行[运行与验收](references/research.md)。默认 `single-nas`：一名作者、一个独立任务、API 按需检索、只选一张卡。六种探索视角由官方提示给出，不是六个代理。只问已有工作时，不强行生成选题或蓝图。
- **像在线 Demo 一样生成想法**。使用 `demo-web` 的中/英文原文。它需要公共语义领域检索及三轮公开查新。明确要求“仅 NAS”“禁止联网”或题目不允许外传时，前者优先；用 `single-nas`，说明没有执行 Demo 查新。未获准公开检索的私有课题不提交给公共服务。
- **复现官方五次 Single、Full 或 Multi**。走[原生运行器入口](references/research.md#原生运行器)。它们不是当前会话列五个方案，不要把便携模式标作官方整组复现。

已有知识蒸馏[选题卡](examples/knowledge-distillation/IDEA.md)、[检索记录](examples/knowledge-distillation/SEARCH_LOG.md)和[研究蓝图](examples/knowledge-distillation/RESEARCH_BLUEPRINT.md)是旧版示例，没有新协议的回执；不得当作本轮证据或新协议通过样本。

## 从本机调用

从所加载技能目录运行 [scripts/query.py](scripts/query.py)。这台 Mac 的三个客户端可共用下列绝对路径。需要 Python 3、系统 curl 和可达 NAS 的 IPv6 网络。脚本从 `~/.config/insightpro-nas/client.json` 读取当前用户的私有凭据，将 Bearer 请求头通过标准输入发往固定的 `https://pbtmcloud.cn:9445`。直接运行脚本即可，聊天、命令行和检索日志都无需填写密钥。

```sh
ip_query="$HOME/.codex/skills/insightpro-nas/scripts/query.py"
python3 "$ip_query" domains/search 'q=从图像识别自己在地图上的位置' limit=3 evidence=1
```

从 `data[].id` 选定真实领域，查看详情与计数。下面用已查到的 `knowledge-distillation` 展示路径。每次任务应使用本轮命中的 ID。

```sh
python3 "$ip_query" domains/knowledge-distillation
python3 "$ip_query" domains/knowledge-distillation/problems limit=3
python3 "$ip_query" domains/knowledge-distillation/insights limit=3
python3 "$ip_query" search 'q=capacity gap' unit=knowledge-distillation kind=insight mode=all limit=3
```

| 想查什么 | 调用方式 |
| --- | --- |
| 按含义找相关领域 | `domains/search q=问题 limit=3 evidence=1`，先看领域与支持命中的条目。已知 ID 直接查详情。 |
| 按含义找问题或洞见 | `search/semantic q=问题 kind=insight sort=relevance limit=5`，可按 `unit` 限域；默认按支持论文数重排已经入选的结果。 |
| 领域内按词找问题或洞见 | 在对应的 `problems` 或 `insights` 路径加 `q=英文词组`。去掉 `q` 可浏览。 |
| 相邻领域的机制或反例 | `search` 加 `q` 和 `kind=insight` 或 `kind=problem`。保留 `unit` 可限域，省去它可跨域。 |
| 领域内按论文标题找工作 | `domains/领域ID/papers` 加 `q=标题关键词`。领域收录的论文可能只有元数据。 |
| 条目的底层证据 | `entries/条目ID`。读 `members` 的具体主张、适用条件及各自的 `supporting_papers`。 |
| 论文卡 | `papers/数字ID` 查一篇。`papers/batch 数字ID1 数字ID2` 用只读 POST 查多篇。批量结果在 `data.papers`，同时检查 `data.missing_ids`。已知 arXiv 编号可用 `papers/by-arxiv id=实际编号`。 |

列表默认取 5 条，本客户端每次最多 20 条、每批最多 5 篇，响应上限 512 KiB。语义接口只返回前 K 名，不支持翻页；`lang` 省略或取 `en`，不提供中文翻译。本地 E5 向量与全文索引混合排序，不复刻官方权重；不要跨接口比较 `score`。原 `domains` 仍按名称筛选，原 `search` 仍按关键词检索（`mode=all|any`）。缩写无结果时可换全称，已知题名时查领域的 `papers` 再打开论文卡。

按实际响应翻页。先看 `page.has_more`，为真时用 `page.next_after` 传给 `after`，或用 `page.next_offset` 传给 `offset`。保持相同筛选和排序，遇游标重复就停止并说明覆盖缺口。只看几条时注明抽样量。全量下载与导出直接在 NAS 上执行，Mac 蜂窝网络只传小页和研究结果。

## 让读者能复查结论

1. **确认领域。** 仅 NAS 时先向 NAS 的 `domains/search` 提问，核查候选领域与代表条目；必要时用 NAS 名称和跨域条目检索补充。语义端点不可用时，注明失败及改用的 NAS 关键词接口，不把后者称为语义检索，不自动改用公网。已给定真实领域 ID 时直接核对。`demo-web` 是单独获准使用公共接口的条件。记录实际查询、候选及选择理由。
2. **读条目。** 从 `statement`、`mechanism`、`scope` 区分观察、可能的解释和适用范围。把一条宽泛结论落实到实际支持它的 `members[]`。`paper_count` 统计关联论文的去重数量，不能据此推断引用量、证据质量或新颖性。
3. **回到论文。** 用所选成员的数字论文 ID 回查原题名。分别标明「元数据」「摘要」「结构化论文卡」或实际读过的「原文某节/图表」，注明具体位置，例如 `abstract`、`insight.works_when`。只有标题就只报告题录。`source_card_available=false` 或批次缺失时，保留缺口。
4. **交付证据链。** 每个重要判断给出「领域 → 条目 ID → 论文 ID 与题名 → 阅读位置」。优先附实际核验过的原文地址。有 arXiv 编号可构造摘要页并说明是否打开。没有公开定位时给该论文的 NAS 鉴权路径。把论文作者报告的发现、库中归纳的机制和 Agent 推导出的假设分别说清楚。

NAS 遇沙箱 DNS/连接阻断时，按宿主授权规则重试同一小查询。401 检查本机凭据，404 核对 ID，超时检查 IPv6 和 9445；超限缩小页或批次，仍失败则记为未取回，不换公共服务。见[NAS 接口](https://pbtmcloud.cn:9445/openapi.json)。Demo 使用公共接口，不读取 NAS 凭据。
