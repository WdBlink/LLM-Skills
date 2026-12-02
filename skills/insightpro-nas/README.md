# InsightPro NAS · 文献研究助手

![Version](https://img.shields.io/badge/version-0.1.0-CC785C)
![Reserved](https://img.shields.io/badge/Rights_reserved-blueviolet)

通过自建 InsightPro NAS 匹配 AI 研究领域、检索洞见与问题、追溯论文证据，并形成可检验的选题和研究蓝图。NAS 返回英文快照中的记录，当前 Agent 负责分析和中文交付。

## 安装与配置

需要 Python 3、系统 `/usr/bin/curl`、可达 NAS 的 IPv6 网络，以及该 NAS 的访问权限。客户端固定访问 `https://pbtmcloud.cn:9445`，这是作者的个人部署。本仓库仅分发技能与客户端，不包含 NAS 服务、文献快照或访问密钥。

从本仓库根目录安装到 Codex。

```bash
mkdir -p ~/.codex/skills/insightpro-nas
rsync -a skills/insightpro-nas/ ~/.codex/skills/insightpro-nas/
```

Claude Code 可复制到 `~/.claude/skills/insightpro-nas/`，Antigravity 可复制到 `~/.gemini/config/skills/insightpro-nas/`。命令示例默认使用 Codex 安装位置，其他安装位置按实际目录调整。

通过本机编辑器在 `~/.config/insightpro-nas/client.json` 中填写获授权的凭据。已有配置时直接复用，避免覆盖。

```json
{"token": "<your-nas-token>"}
```

配置文件必须属于当前用户，并禁止其他用户访问。

```bash
chmod 600 ~/.config/insightpro-nas/client.json
```

脚本从该文件读取密钥，通过标准输入交给 curl，不把密钥放入命令参数。不要把实际凭据写入技能目录、对话或检索日志。使用其他 NAS 部署时，需要适配 [客户端](scripts/query.py) 中的 `BASE` 和使用说明，示例中的 ID 属于原 NAS 快照。

## 使用

在 Agent 中调用技能。

```text
$insightpro-nas 调查视觉模型知识蒸馏中的师生容量差距。
先匹配领域，整理洞见和待解决问题，追溯到具体论文。
再比较已有工作，给出一个可证伪的研究选题、检索记录和研究蓝图。
```

只想查询文献时，可以要求列出某个方向的洞见、问题与来源，或直接提供条目 ID、论文 ID。

也可以从终端验证领域查询。

```bash
ip_query="$HOME/.codex/skills/insightpro-nas/scripts/query.py"
python3 "$ip_query" domains 'q=knowledge distillation' limit=3
```

具体接口、分页、错误处理和证据要求见 [技能入口](SKILL.md)。选题卡、查重和九节蓝图的交付要求见 [研究流程](references/research.md)。

## 查看完整示例

[知识蒸馏选题卡](examples/knowledge-distillation/IDEA.md)、[结构化选题](examples/knowledge-distillation/IDEAS.json)、[检索记录](examples/knowledge-distillation/SEARCH_LOG.md)和[研究蓝图](examples/knowledge-distillation/RESEARCH_BLUEPRINT.md)保留了从 NAS 查询到修订假设的证据链。

示例中的 NAS 链接需要鉴权。示例仅使用当次快照的成员、摘要和结构化论文卡，新颖性仍待独立核验，训练实验尚未运行。

## 检查客户端

在本仓库根目录执行离线测试，无需真实密钥或 NAS 网络。

```bash
python3 -B -m unittest discover -s skills/insightpro-nas/tests -v
```

测试覆盖路由和参数限制、凭据文件权限、请求头注入拒绝，以及禁止重定向携带密钥。

## 权利与来源

按本仓库个人工作流镜像惯例标记为 `Proprietary`。上游项目为 [Einsia/InsightPro](https://github.com/Einsia/InsightPro)，选题与蓝图流程的具体来源见 [研究流程](references/research.md)。
