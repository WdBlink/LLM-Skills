---
name: insightpro-nas
description: 用自建 InsightPro NAS 文献库匹配 AI 研究领域、检索论文洞见和领域问题、追溯来源。当用户要基于这些证据做研究选题、核对与已有工作的差异或设计研究蓝图时，沿用同一条证据链。
---

# InsightPro 研究助手

用正在运行的 Agent 完成分析。NAS 提供英文快照中的领域、条目和论文卡。用户用中文提问时，用英文术语检索，用中文解释，保留原论文标题与可复查的 ID。

## 按需使用

- **找领域、找论文或追溯某条结论**。确认对应领域，读相关记录，直接给结果和来源。用户已给条目 ID 或论文 ID 时直接查详情。
- **梳理一个方向的洞见和待解决问题**。各查一类条目，按主题整理。指出适用条件、论文作者当时遇到的瓶颈，以及哪些问题的现状仍待核验。
- **提出研究选题**。先取得条目与论文证据，再按[选题和蓝图](references/research.md)比较候选、查重、交付一张选题卡。
- **给出可执行的研究蓝图或走完整流程**。已有选题卡时先读原卡及检索记录。没有原卡时先完成选题，再按同一份[蓝图说明](references/research.md)补足最小实验、对照和推翻假设的条件。

查看实际交付效果，可对照一次知识蒸馏研究的[选题卡](examples/knowledge-distillation/IDEA.md)、[检索记录](examples/knowledge-distillation/SEARCH_LOG.md)和[研究蓝图](examples/knowledge-distillation/RESEARCH_BLUEPRINT.md)。新任务使用当次检索的证据。

## 从本机调用

从所加载技能目录运行 [scripts/query.py](scripts/query.py)。这台 Mac 的三个客户端可共用下列绝对路径。需要 Python 3、系统 curl 和可达 NAS 的 IPv6 网络。脚本从 `~/.config/insightpro-nas/client.json` 读取当前用户的私有凭据，将 Bearer 请求头通过标准输入发往固定的 `https://pbtmcloud.cn:9445`。直接运行脚本即可，聊天、命令行和检索日志都无需填写密钥。

```sh
ip_query="$HOME/.codex/skills/insightpro-nas/scripts/query.py"
python3 "$ip_query" domains 'q=knowledge distillation' limit=3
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
| 领域内按词找问题或洞见 | 在对应的 `problems` 或 `insights` 路径加 `q=英文词组`。去掉 `q` 可浏览。 |
| 相邻领域的机制或反例 | `search` 加 `q` 和 `kind=insight` 或 `kind=problem`。保留 `unit` 可限域，省去它可跨域。 |
| 领域内按论文标题找工作 | `domains/领域ID/papers` 加 `q=标题关键词`。领域收录的论文可能只有元数据。 |
| 条目的底层证据 | `entries/条目ID`。读 `members` 的具体主张、适用条件及各自的 `supporting_papers`。 |
| 论文卡 | `papers/数字ID` 查一篇。`papers/batch 数字ID1 数字ID2` 用只读 POST 查多篇。批量结果在 `data.papers`，同时检查 `data.missing_ids`。已知 arXiv 编号可用 `papers/by-arxiv id=实际编号`。 |

列表默认每页 5 条，本客户端每页最多 20 条，每批最多 5 篇，每次响应上限 512 KiB。NAS 的 SQLite 检索基于关键词，`mode=all` 要求所有词命中，`mode=any` 用于扩大召回。搜索为空时，先换同义词或拆分术语，再放宽领域。某个缩写可能只出现在论文摘要中，条目搜索会漏掉它。已知题名时改查领域的 `papers`，再打开论文卡。该部署使用英文数据，调用时省略托管版的语言或向量检索参数。

按实际响应翻页。先看 `page.has_more`，为真时用 `page.next_after` 传给 `after`，或用 `page.next_offset` 传给 `offset`。保持相同筛选和排序，遇游标重复就停止并说明覆盖缺口。只看几条时注明抽样量。全量下载与导出直接在 NAS 上执行，Mac 蜂窝网络只传小页和研究结果。

## 让读者能复查结论

1. **确认领域。** 把研究对象、任务和约束拆成英文关键词。比较返回的领域名称与方向，读主领域详情。有歧义时给出相邻候选和取舍依据。空结果保留原样。
2. **读条目。** 从 `statement`、`mechanism`、`scope` 区分观察、可能的解释和适用范围。把一条宽泛结论落实到实际支持它的 `members[]`。`paper_count` 统计关联论文的去重数量，不能据此推断引用量、证据质量或新颖性。
3. **回到论文。** 用所选成员的数字论文 ID 回查原题名。分别标明「元数据」「摘要」「结构化论文卡」或实际读过的「原文某节/图表」，注明具体位置，例如 `abstract`、`insight.works_when`。只有标题就只报告题录。`source_card_available=false` 或批次缺失时，保留缺口。
4. **交付证据链。** 每个重要判断给出「领域 → 条目 ID → 论文 ID 与题名 → 阅读位置」。优先附实际核验过的原文地址。有 arXiv 编号可构造摘要页并说明是否打开。没有公开定位时给该论文的 NAS 鉴权路径。把论文作者报告的发现、库中归纳的机制和 Agent 推导出的假设分别说清楚。

客户端启用网络沙箱时，若 DNS 或连接被拦截，用宿主的网络授权机制重试同一条小查询。云端会话需要切换到能读取本机凭据的执行环境。HTTP 401 检查凭据，404 核对返回的 ID，超时检查 IPv6 和 9445，响应过大则缩小页或拆开论文批次。若单条仍超限，标为未取回。仍然失败就报告接口和原因。所有 InsightPro 查询都走 NAS。接口随部署变化时，查看[本机接口简表](https://pbtmcloud.cn:9445/llms.txt)和[本机 OpenAPI](https://pbtmcloud.cn:9445/openapi.json)。
