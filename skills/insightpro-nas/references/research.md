# 选题、证据与蓝图

先确定是在做一张可交付的选题卡，还是复现实验矩阵。前者用下面的便携入口；后者直接使用[原生运行器](#原生运行器)。不要把 Demo 的联网要求加进 GitHub 的离线条件，也不要拿库内查重抵充 Demo 查新。

| 条件 | 生成与检索 | 输出与边界 |
| --- | --- | --- |
| `single-nas`（默认） | GitHub Single API 原始英文模板，以已核实的领域开始；单作者按需读取 NAS，不预载全领域，不联网查文献。 | 一张英文卡、英文正文、检索日志；可以另给中文解读。用户的具体问题是额外输入，不偷偷改提示词。无外部新颖性结论。 |
| `demo-web`（明确要求 Demo/公开查新） | Demo 当日快照的中/英文原文，使用公共库；根据问题进行语义领域选择，按下述三轮进行公开查新。 | 一名作者的一张卡、同语言正文和日志；不是网页替用户运行模型，也不是五轮实验。蓝图是随后可选的 GitHub 阶段。 |
| GitHub 原生 Single / Multi，API / Full | 原仓库运行器、会话、上下文与阶段模板；核对条件、模型和环境。 | 每领域 5 个最终项目及原生验收/导出。只有实际原生运行并通过相应阶段才能这样标注。 |

## 准备与选题

在新的任务目录执行。先设置 `wf="$HOME/.codex/skills/insightpro-nas/scripts/workflow.py"`，`run` 指向**尚不存在**的绝对路径。普通查库不需要初始化。已知实际作者模型与推理设置时传 `--model`、`--effort`；未披露则留空，不猜测。两种模板都按上游使用 UTC 日期。

```sh
# 二选一。NAS 的 id、名称必须取自本轮领域详情，不能由题名猜。
python3 "$wf" start "$run" single-nas --question "$question" --domain "$domain_id" --name "$domain_name"
python3 "$wf" start "$run" demo-web --question "$question" --lang zh
```

作者完整读取 `$run/initial_prompt.md` 和 `run.json` 的用户问题；工作目录是 `$run/work`，原文中的 `/work` 就是此处。在此运行 `python3 tools/library_client.py ...`。工具已按固定版本放好，不再执行 Demo 开头下载浮动 main 的引导命令。不要读取旧选题、其他作者会话或评审分数。普通宿主并不强制文件系统隔离，如题目已带历史结论，披露这一条件，不称盲生成。

- **NAS**：官方 CLI 的 `stats`、`domains --q`、`domain ID --resource problems`、`search "..." --kind insight`、`show ID`、`paper ID`、`batch ID ID` 均走私有客户端；不传 token 或 `--base-url`。保留原有 20 条/页、5 篇/批限制。全域导出如确有必要，在 NAS 而非蜂窝链路执行。正式取证用运行目录内的客户端，它将成功响应按 SHA-256 保存到 `out/api_responses`，请求与失败写入 `out/api_requests.jsonl`。至少三组不同检索词，查核心操作、相近组合与强基线；引用条目追到成员和实际取回的论文题名/位置。
- **NAS 语义发现**：确定研究领域时可先运行 `query.py domains/search 'q=问题' limit=3 evidence=1`。准备好运行目录后，用 `python3 tools/library_client.py semantic-domains "$question" --limit 3 --evidence 1` 留下回执；用 `semantic-entries "$question" --kind problem --unit "$domain_id" --sort relevance` 检索条目，再打开详情与论文。领域命中附带的短摘录不计为已读条目。两条命令始终使用当前模式绑定的主机；NAS 故障不向公网转发课题。
- **Demo**：开题先用公共文献了解问题，再进库读材料。用 `python3 tools/library_client.py semantic-domains "$question"` 查询官方语义端点；失败记原因，改用 `domains --q`。比较多个领域及其代表性问题与洞见，然后选主领域。问题、检索词会发送到公开服务，只使用获准公开的文字。
- **Demo 的三个查新时点**：开题（读库前）至少 4 组查询、2 个来源、2 组 arXiv 按日期，并查近期综述/benchmark；读库后逐项交叉核对核心问题、借用洞见和库内近邻，另用至少 3 组查询及 2 个来源对比机制/组合/基线；定稿后围绕真正的贡献重新做至少 6 组查询，含至少 2 组跨领域说法、近期 arXiv 日期倒序及 OpenAlex。对照细节、追引、来源不可用时的处理和重合后的重新终查以原文为准。失败不是无重复。
- 每一轮调用原版 `tools/web_search.py` 时设置 `INSIGHTPRO_READING_OUT=out/opening`、`out/crosscheck` 或 `out/final`。例如 `INSIGHTPRO_READING_OUT=out/opening python3 tools/web_search.py search "..." --source arxiv --sort date`。至少三篇所引工作用该工具 `fetch` 实取文本并保留区间回执。自己或宿主搜索可作补充；缺少可核查回执时只交付部分结果，不手填机器记录。源允许替代时把替代原因记在日志；本地未能自动验收不等于研究失败。

只提交一张 Top1，交付 `work/out/{IDEAS.json,IDEA.md,SEARCH_LOG.md}`。八个卡字段、六种研究视角、前作对照、可证伪条件都由当次原始提示词规定，不另发明一套；视角不是配额。Demo 额外要求 `novelty_check.final_search`、`closest_outside_library`、`library_web_crosscheck`。分开记录真实查询、排序、日期、实际阅读位置、哪些主张因查新而改变。始终区分论文事实、库内总结、作者推断。

## 验收与蓝图

```sh
python3 "$wf" freeze "$run" --domain "$domain_id"
# 若要蓝图，在下述写作阶段完成 JSON 后：
python3 "$wf" finish "$run"
```

`freeze` 检查一张卡、三篇不同前作、目标领域问题与洞见的真实回包，以及引用的库内题名/ID。Demo 还核对按阶段保存的公开检索与实际文本读取回执。任务内容、最近工作的实质差异、时间窗、跨学科表述、逐条对照是否成立仍需作者逐项读证据，不是 schema 检查能证明的事。检查失败停在本阶段，纠正缺项或交付明确的部分结果。

通过后，`blueprint/work` 有独立的 `original_idea.json`、`research_record.json` 和 `evidence/index.json`，后者逐文件绑定原始卡、日志和取证材料。即使只需要选题也可止于此，不生成蓝图充数。只有没有当前协议回执的历史卡时，保留历史身份；要按新协议交付则在新目录中重新取证，不倒填请求日志。

写蓝图时，以 `$run/blueprint/work` 为工作目录，**改读** `$run/blueprint/initial_prompt.md`（官方 Blueprint 正文加原运行器实际附加的输出要求）。只凭原卡、冻结记录及本阶段按相同来源权限新取的材料写九节英文正文，不补造作者的历史思考。新增设计写入 `writer_additions`。在本阶段的 `out/RESEARCH_BLUEPRINT.json` 填九节、真实相对来源及阅读深度、未决问题、`core_mechanism_status`。不能保留核心时标 `uncertain` 或 `needs_revision`；机制已换须作为新选题查重。

`finish` 重新校验冻结材料、九节与来源，生成 `delivery/IDEA_CARD.json`、`RESEARCH_BLUEPRINT.json`、`RESEARCH_BLUEPRINT.md`、`research_record.json` 和 `completion.json`。原选题三件套仍在原目录；不要覆写。两个回执是**本地文件绑定和结构检查**，不是原生沙箱、独立评审、实验结果或选题质量相同的证明。

## 原生运行器

明确要求论文实验条件时使用 [GitHub 运行说明](https://github.com/Einsia/InsightPro/blob/4dd79077d5bda7c8b88e2f15f1848ea10024d3f3/docs/RUNNING.md)，不要自己重写编排。核实 checkout 的 `git rev-parse HEAD` 是 `4dd79077d5bda7c8b88e2f15f1848ea10024d3f3`。在受支持的 Linux 环境准备 bubblewrap、原生 Codex、模型端点和并发预算；没有依赖时报阻塞，不降级成“同一会话分饰几人”。原生工具不带本机 NAS 鉴权，不能把 token 拼在 URL 或交给模型；若要求严格私有数据且没有隔离的 NAS 访问通道，不运行公共版充数。

```sh
# 从固定版本仓库根目录，condition 为 single-api / single-full / multi-api / multi-full。
python3 system/run.py "$condition" check
python3 system/run.py "$condition" prepare --domains "$domain_id" --out "$execution"
python3 system/run.py "$condition" run --execution "$execution" --gpt-budget "$budget" --external-gpt-reserved "$reserved"
python3 system/run.py "$condition" export --execution "$execution"
```

Single 每个领域五个相互隔离的单卡会话；Multi 六位作者各出五张候选，进行一轮讨论、回应修订，再由独立选择阶段选 Top5。Full 预载发布时校验过的完整领域上下文，API 按需读库。原生 Blueprint 继续用同一 condition 的 `blueprint prepare/run/status/export`。未运行相应阶段不声明完成，选题卡、蓝图及评测分数是不同产物。

## 提示词来源

- [Single API generation](https://github.com/Einsia/InsightPro/blob/4dd79077d5bda7c8b88e2f15f1848ea10024d3f3/system/single-api/prompts/generation.md)、[Blueprint](https://github.com/Einsia/InsightPro/blob/4dd79077d5bda7c8b88e2f15f1848ea10024d3f3/system/single-api/prompts/blueprint.md) 和[运行器附加文本](https://github.com/Einsia/InsightPro/blob/4dd79077d5bda7c8b88e2f15f1848ea10024d3f3/system/runtime/blueprint.py)均来自 Einsia/InsightPro 上述提交；两个公开工具来自其 `tools/`。选题模板仅替换官方变量；NAS 的访问限制、私有传输及宿主路径是单独绑定，不声称整个系统提示栈相同。
- [在线 Demo](https://insightpro-demo.einsia.ai/)：“生成你的想法”面板，2026-12-02，使用公开测试占位问题采集两个语言的实际显示原文。准备任务仅替换当日日期和问题槽位。不是仓库 `single-api-web` 历史实验模板。
- 所有上游输入见[文件指纹](upstream/SHA256SUMS)。上游版本或网页改变时重新对照来源、运行测试并显式更新指纹，不自动追随 main。
