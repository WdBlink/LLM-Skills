# InsightPro NAS · 文献研究助手

![Version](https://img.shields.io/badge/version-0.2.0-CC785C)
![Reserved](https://img.shields.io/badge/Rights_reserved-blueviolet)

通过自建 InsightPro NAS 发现研究领域、检索洞见与论文证据，或按官方 Demo 流程公开查新。当前 Agent 按固定提示词完成一张选题卡，再以冻结的原卡和证据生成研究蓝图。

## 0.2.0 更新

- 新增 NAS 语义领域发现与条目检索，接受中英文自然语言查询，返回英文快照记录。
- 区分默认的 `single-nas` 与需明确授权公开检索的 `demo-web`，固定上游提示词和工具版本。
- 新增 `start`、`freeze`、`finish`，保存请求与响应回执，校验原卡、来源和九节蓝图。
- 离线测试增至 12 项，覆盖模式边界、证据篡改、引用核对和交付流程。

## 安装与配置

技能依赖 Python 3 标准库。`single-nas` 另需系统 `/usr/bin/curl`、可达 NAS 的 IPv6 网络，以及该 NAS 的访问权限。NAS 客户端固定访问作者的个人部署 `https://pbtmcloud.cn:9445`。`demo-web` 使用公共库与公开文献服务，不读取 NAS 凭据。本仓库不包含 NAS 服务、文献快照或访问密钥。

从本仓库根目录安装到 Codex。

```bash
mkdir -p ~/.codex/skills/insightpro-nas
rsync -a skills/insightpro-nas/ ~/.codex/skills/insightpro-nas/
```

Claude Code 可复制到 `~/.claude/skills/insightpro-nas/`，Antigravity 可复制到 `~/.gemini/config/skills/insightpro-nas/`。命令示例默认使用 Codex 安装位置，其他安装位置按实际目录调整。

仅使用 `single-nas` 时，通过本机编辑器在 `~/.config/insightpro-nas/client.json` 中填写获授权的凭据。已有配置时直接复用，避免覆盖。

```json
{"token": "<your-nas-token>"}
```

配置文件必须属于当前用户，并禁止其他用户访问。

```bash
chmod 600 ~/.config/insightpro-nas/client.json
```

脚本从该文件读取密钥，通过标准输入交给 curl，不把密钥放入命令参数。不要把实际凭据写入技能目录、对话或检索日志。使用其他 NAS 部署时，需要适配 [客户端](scripts/query.py) 中的 `BASE` 和使用说明，示例中的 ID 属于原 NAS 快照。

## 使用

在 Agent 中调用技能，默认只使用 NAS。

```text
$insightpro-nas 调查视觉模型知识蒸馏中的师生容量差距。
先匹配领域，整理洞见和待解决问题，追溯到具体论文。
再比较已有工作，给出一个可证伪的研究选题、检索记录和研究蓝图。
```

`single-nas` 使用官方英文模板，正式选题卡和蓝图为英文，可另附中文解释。NAS 不可用时记录失败，不自动向公网转发课题。

公开课题需要复现 Demo 查新时，明确选择该模式。

```text
$insightpro-nas 使用 demo-web，为这个可公开的问题生成一张中文选题卡：……
完成开题、读库后交叉核对和定稿后三轮公开查新，保留实际阅读回执。
```

Demo 的问题和检索词会发送到公共服务，只使用获准公开的文字。Demo 选题卡按所选语言交付，后续 GitHub Blueprint 阶段使用英文模板。

只想查询文献时，可以要求列出某个方向的洞见、问题与来源，或直接提供条目 ID、论文 ID。

也可以从终端验证领域查询。

```bash
ip_query="$HOME/.codex/skills/insightpro-nas/scripts/query.py"
python3 "$ip_query" domains/search 'q=从图像识别自己在地图上的位置' limit=3 evidence=1
```

具体接口、分页、错误处理和证据要求见 [技能入口](SKILL.md)。选题卡、查重和九节蓝图的交付要求见 [研究流程](references/research.md)。

## 执行选题与蓝图

[workflow.py](scripts/workflow.py) 准备运行目录并检查交付物，研究写作由当前 Agent 执行。

1. `start` 在新目录生成本次完整提示词、运行配置和固定模式的工具。Agent 读取提示词，实际检索并写出 `IDEAS.json`、`IDEA.md` 和 `SEARCH_LOG.md`。
2. `freeze` 核对条目、论文题名与 ID、三篇不同前作及请求回执；Demo 另核对三轮公开检索和文本阅读记录。通过后冻结原卡与证据，准备独立蓝图目录。
3. Agent 读取蓝图提示词并完成九节 JSON。`finish` 重新检查冻结文件和来源，生成 `delivery/` 下的原卡、蓝图、研究记录与完成回执。

完整命令和输出合同见 [准备与选题](references/research.md#准备与选题) 与 [验收与蓝图](references/research.md#验收与蓝图)。固定上游文件及 SHA-256 见 [素材指纹](references/upstream/SHA256SUMS)。本地回执证明文件绑定与结构检查通过，不能代替新颖性判断、独立评审或实验结果。

官方 Single／Multi、API／Full 的整组复现另走 [原生运行器](references/research.md#原生运行器)，需要固定版本原仓库、受支持的 Linux 环境、bubblewrap、原生 Codex 和模型端点。

## 查看完整示例

[知识蒸馏选题卡](examples/knowledge-distillation/IDEA.md)、[结构化选题](examples/knowledge-distillation/IDEAS.json)、[检索记录](examples/knowledge-distillation/SEARCH_LOG.md)和[研究蓝图](examples/knowledge-distillation/RESEARCH_BLUEPRINT.md)保留了从 NAS 查询到修订假设的证据链。

这些是 0.1.0 阶段保留的历史示例，没有 0.2.0 协议的请求与验收回执，不能当作新协议通过样本。NAS 链接需要鉴权。示例仅使用当次快照的成员、摘要和结构化论文卡，新颖性仍待独立核验，训练实验尚未运行。

## 检查客户端

在本仓库根目录执行离线测试，无需真实密钥或 NAS 网络。

```bash
python3 -B -m unittest discover -s skills/insightpro-nas/tests -v
```

12 项测试覆盖语义路由和参数限制、私有凭据与重定向边界、NAS 不向公网回退、提示词快照、检索与阅读回执、证据篡改、原卡冻结和蓝图交付。测试使用合成记录，不代表在线接口或真实研究已经验收。

## 权利与来源

自编部分按本仓库个人工作流镜像惯例标记为 `Proprietary`。上游素材的权利归其原作者，上游项目为 [Einsia/InsightPro](https://github.com/Einsia/InsightPro)。固定提交、Demo 快照日期及各文件来源见 [提示词来源](references/research.md#提示词来源)。
