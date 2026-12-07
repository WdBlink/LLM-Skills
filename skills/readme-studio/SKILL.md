---
name: readme-studio
description: "写、改或审计仓库 README。按仓库类型（库 / CLI / 前端 / 后端 / AI agent 与 MCP / 数据集 / 论文复现 / 模板脚手架）路由章节，接入 logo（light/dark）、徽章、star 趋势与变更日志，并按仓库自带的 README 测试校验。用户提到 README、仓库首页、项目介绍、门面、logo 或标识设计、徽章、star 趋势图、'README 不好看 / 像半成品'、'把这个仓库包装一下' 时都应使用，即使他们没有说出 README 这个词。只改错别字或明确只改某一段时不要套用整套流程。"
---

# README Studio

把仓库 README 写成读者能看懂、能跑起来、并且愿意相信的样子。

README 的读者通常只给 30 秒：判断这项目解决什么问题、能不能装上、跑出来是什么样、值不值得 star。装饰填不满这 30 秒，证据可以。所以这个技能的组织原则是**先有证据，再按仓库类型决定章节，最后才加视觉**——顺序反过来就会写出好看但没用的 README。

## 边界

这个技能会做：判定仓库类型 → 收集证据 → 接入或生成 logo → 按类型写章节 → 加徽章 / star 趋势 / 变更日志 → 校验 → 报告。

它不会自己做的事（除非用户明确要求）：

- `git commit` / `git push`
- 创建 `LICENSE`
- 改 GitHub About、topics 等仓库元数据
- 删除用户既有的资产文件
- 覆盖仓库已有的品牌 logo

这些动作看起来"顺手"，但它们改的是仓库的所有权状态而不只是文档。做完正文后停手，把待办交回给用户。

## 优先级链

冲突时高优先级赢：

1. **用户当前指令**。
2. **仓库内 `AGENTS.md` / `CLAUDE.md` / 既有 README 的约定**。仓库已经形成的形态本身是信息，不要为了套规则重排它。
3. **仓库自带的 README 测试契约**（`tests/`、`scripts/` 里对 README 的断言）。这些是 CI 会拦的硬约束。
4. **证据纪律**。不伪造命令、徽章所指对象、benchmark、截图、star 数；缺证据写 `TODO:` 而不是编一个。宁可留白，不要留假。
5. **类型规范**（[references/repo-types.md](references/repo-types.md)）。章节集合与顺序由仓库类型决定，不由模板决定。
6. **排版规则**（[references/presentation.md](references/presentation.md)）。首屏顺序、徽章分组、视觉组件。
7. **视觉增强**。logo、hero、star 图、贡献者图。

三条最常触发的裁决：

- 视觉模板 vs 证据纪律 → 证据纪律赢。
- 视觉模板 vs 类型规范 → 类型规范赢。UI 产品要 demo GIF，CLI 不要；不套统一骨架。
- 新生成的 logo vs 仓库已有品牌资产 → 已有资产赢，不覆盖。

## 工作流程

**0. 先找文档契约。** 改 README 之前先 grep `tests/` 和 `scripts/` 里对 README 的断言——很多仓库用测试钉住了 README 的结构（示例块、顺序、双语一致、禁止出现的安装命令、flag 必须存在于 `--help`）。撞碎它们等于把 CI 弄红。找什么、怎么找见 [references/verification.md](references/verification.md)。多语言 README（`README.md` / `README.zh-CN.md`）通常被要求同步，一起改。

**1. 判定仓库类型。** 看入口文件、包元数据、目录结构、CI 配置，落到 [references/repo-types.md](references/repo-types.md) 的某一类，取那一类的章节集合。判不出来就问一句——问一句的成本远低于按错类型重写。

**2. 收集证据。** package metadata、入口文件、一个代表性示例、现有 docs、CI、license。声明的能力要能追到代码或真实来源；roadmap 不算已实现。另外单独确认**发布渠道**是否存在（PyPI、GitHub Release、tag）——它决定版本徽章和安装命令能不能写。

**3. Logo。** 已有品牌资产 → 复用。公开仓库或有品牌诉求 → 调用 `logo-design` 技能（见下面"外部能力"），按 [references/presentation.md](references/presentation.md) 产出 light/dark 两版并接入。内部小工具、私人实验、归档代码 → 跳过。

**4. 写正文。** 按类型章节顺序 + 首屏顺序 + 徽章分组规则。三条容易做错的地方：

- **"怎么用"先于元数据。** 读者先要跑起来，再关心数据卡、指标表、配置清单。把 13 行的元数据表挡在"怎么加载"前面，会让首屏变成一张自己人的清单。
- **没有证据的章节整节省略。** 需要写 `TODO:` 的地方，说明仓库里根本没有这项内容——那就不要为它开一节。一节只有两行 `TODO:` 的"标注规范"是噪声，不是诚实。
- **给本地文件加可点击链接。** `LICENSE`、数据文件、配置、loader 源码、论文摘要都值得链上。零链接的 README 逼读者自己去翻文件树。

前提条件放在读者需要它之前；安装只给一条主路径，其余放折叠或链接。声明的输出要标明是实际执行结果还是示意。

**5. 增强。** star 趋势（仅当仓库公开且 star ≥ 20）、变更日志摘要（仅当有 git 历史或发布节奏）、贡献者图（仅当贡献者 ≥ 5 人）。条件不满足就整节省略——空图和空表比没有更差。

**6. 校验。** 跑仓库自带的文档测试；检查链接与锚点、图片路径存在、命令可运行（在授权范围内）、徽章 URL 实际返回 200、示例输出标注了是否实际执行。另外查内部一致性和依赖可装性，见 [references/verification.md](references/verification.md)。

**7. 收尾报告。** 说清改了什么、实际跑了哪些检查、哪些限制没解决、哪些决定留给用户。**如果 README 引用了新增的资产文件（logo 变体、图片），必须在报告里点名"这些文件要和 README 一起提交"**——仓库自带的链接测试通常只查 Markdown 链接，查不到 `<img>` 和 `srcset`，漏提交不会变红，只会让读者看到坏图。不自动提交。

## 按需读取

| 需要 | 文件 |
|---|---|
| 判定仓库类型、每类必备章节与常见错误 | [references/repo-types.md](references/repo-types.md) |
| logo、徽章、star 趋势、变更日志、贡献者、反模式 | [references/presentation.md](references/presentation.md) |
| 发现文档契约、校验清单、报告格式 | [references/verification.md](references/verification.md) |

## 外部能力与回退

这个技能不重新发明 logo 设计和变更日志生成，它们由外部技能提供：

| 能力 | 首选 | 不可用时 |
|---|---|---|
| Logo / wordmark 设计 | `logo-design` 技能（`logo-design@logo-design-skill` 插件，支持 Claude Code 插件市场与 Codex `~/.codex/skills`） | 复用仓库既有资产；没有就留 `TODO:`。不要用 ASCII 字标或无信息量的抽象图冒充标识 |
| 变更日志生成 | `changelog-from-git`（`milad-ahmd/agent-skills`） | 手工从 `git log` 归纳 3–5 条 |

如果仓库里已经装了别的 README 技能（例如 `readme-craft`），可以借用它的证据纪律和参考匹配思路，但类型路由与优先级链以本技能为准——多数现有 README 技能没有类型分支，这正是它们写出"一套模板打天下"的原因。

## 常见失败模式

- 一套固定骨架套所有仓库类型，结果数据集和 CLI 长得一样。
- 首屏放大面积装饰图（抽象 cover、渐变 hero），里面没有项目名、标语或任何信息——读者读完更困惑。
- 徽章指向不存在的东西：没发布却挂版本徽章，没 CI 却挂构建徽章。
- 0 star 的仓库挂 star 趋势图，渲染出来是空的。
- 改 README 时没看仓库自带的文档测试，把 CI 弄红。
- 单色 logo 只出一版，在 GitHub 深色模式下看不见。
- 写了"唯一可执行的是 X"，而自己的参数表里还列着 Y——读者会怀疑整份 README 没跑过。
- 把语义类型当运行时类型写进 schema 表（`collected_at` 标成 `date`，运行时全是 `str`）。
- 目录树根写一个猜的仓库名。仓库没有 remote 时这个文件名不可知，用 `.`。
- 写"实测于 2026-12-06"。今天诚实，明年就是没人复核的过期声明。
- 新增了资产文件却没说要一起提交——`<img>` 和 `srcset` 不在仓库链接测试的覆盖范围内。
