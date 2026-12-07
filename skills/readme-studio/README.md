# README Studio

![Version](https://img.shields.io/badge/version-0.2.0-CC785C)
![License](https://img.shields.io/badge/license-MIT-green)

按仓库类型写、改或审计 README。先收集证据，再按类型路由章节，最后才加 logo、徽章、star 趋势和变更日志；改完按仓库自带的 README 测试校验。

现有开源 README 写作技能有三个系统性缺口：不做 logo 设计（全部只复用已有资产或写 `TODO:`）、不区分仓库类型（一套骨架套所有仓库）、徽章和 star 趋势只是占位而非生成物。这个技能把它们组织成一条可执行的流程，并补上数据集、论文复现、模板脚手架、agent/MCP 四类在所有候选里都零覆盖的写法规范。

## 安装

安装到 Codex：

```bash
npx -y skills add WdBlink/LLM-Skills --skill readme-studio --agent codex --global --yes
```

或在本仓库根目录手动安装：

```bash
mkdir -p ~/.codex/skills/readme-studio
rsync -a skills/readme-studio/ ~/.codex/skills/readme-studio/
```

Claude Code 下把目录放到 `~/.claude/skills/readme-studio/` 即可。

Logo 设计由外部技能提供：`logo-design@logo-design-skill`（Claude Code 插件市场 `/plugin marketplace add kaankiziltug/logo-design-skill`，或 Codex 下 `cp -r logo-design-skill/skills/logo-design ~/.codex/skills/logo-design`）。没装时本技能会退回复用既有资产并留 `TODO:`，不会用 ASCII 字标冒充标识。

## 使用

```text
用 $readme-studio 给这个仓库写一份 README。
```

```text
用 $readme-studio 审一下 README，只报告问题，不要改文件。
```

```text
这个仓库是个数据集，README 现在讲的是怎么装依赖——按数据集的写法重排。
```

也可以只让它做一段：

```text
给这个 CLI 加一张 flag 参数表，别的都不要动。
```

## 结构

| 文件 | 用途 |
|---|---|
| [SKILL.md](SKILL.md) | 边界、优先级链、七步流程、外部能力与回退 |
| [仓库类型路由](references/repo-types.md) | 判定方法、路由表、九类必备章节，含四类本地自建规范 |
| [呈现层](references/presentation.md) | 首屏、logo（light/dark）、徽章、star 趋势、变更日志、贡献者、反模式 |
| [校验](references/verification.md) | 文档契约发现、校验清单、报告格式、market-mainline 完整案例 |

## 验证与适用范围

**第一次实跑（2026-12-05）**：`WdBlink/market-mainline`（Python 零依赖库 + CLI，双语 README）完整跑过一遍——header logo 换成 light/dark 双版、加 3 个实测可用的徽章、新增 CLI flag 表、删掉 0 star 的 star 趋势图、撤掉无信息量的抽象 cover、删除两个孤儿资产。`pytest -q` 175 项全通过。这次暴露的九条规则缺口已回填。

**盲评（2026-12-06）**：三个自造 fixture 仓库（数据集 / 论文复现 / CLI，后者带会约束 README 的自带测试），同一模型，任务书只有一句"给这个仓库写一个 README。"，两个 arm 唯一的差别是 skill。产出交给不知道来源的独立评审盲评，评审可以核对仓库事实。

三场盲评带 skill 全部胜出，幅度均为"中等"：

| | 内容分（skill : baseline） | 结构分（skill : baseline） |
|---|---|---|
| 数据集 | 43 : 33 | 23 : 27 |
| 论文复现 | 34 : 26 | 24 : 26 |
| CLI | 30 : 31 | 23 : 18 |

带 skill 赢在实质：读者照着做会撞墙的坑（wheel 不含数据目录、`python` 命令不存在、PEP 668 外部管理环境）、不发假凭证（撤掉指向不存在仓库的 star 趋势图）、深色模式 logo。baseline 赢在可读性：首屏把"怎么用"放在元数据之前、密度更高、示例更具体、贡献者信息更全。评审同时抓到两边各两处断言没覆盖的真实错误，已全部写进本技能的规则。

适用范围与限制：

- 路由表里"已核验"的六类来自对六个开源 README 技能仓库文件的逐字核对；数据集、论文复现、模板脚手架、agent/MCP 四类规范是本地自建，没有第三方来源。
- 盲评只用了三个小 fixture（8–13 个文件）和一个模型，结论是方向性的，不是统计结论。真实的大型仓库上差距可能不同。
- 本技能没有评估过任何生成结果的美学质量。logo 的"好不好看"取决于 brief 阶段给的品牌色、wordmark 要求和风格参照。
- star 趋势依赖 GitHub 的 stargazers 接口政策（2026-07 起限制为管理员与协作者），第三方服务可能变化。
- 技能不会自动 commit、不会建 LICENSE、不会改 GitHub 元数据、不会删用户既有文件——这些动作交回给用户。

## 许可证与来源

本技能的原创工作流、类型规范和校验清单按 [MIT](LICENSE) 发布。

排版与类型规则参考了 gr-readme（Gingiris-1031/gingiris-skills）、easyReadme（Xander-26Code/easyReadme）、pekral/github-readme-generator、Sheshiyer/readme-skill 的公开规则，star 趋势自托管方案来自 davila7/claude-code-templates 的 `star-history-chart`，logo 设计来自 kaankiziltug/logo-design-skill。各上游项目均为 MIT 许可，权利归各自作者。
