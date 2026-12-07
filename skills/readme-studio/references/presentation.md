# 呈现层：logo、徽章、趋势图、变更日志

呈现层解决"看起来像个体面项目"。它的优先级最低——先有证据和正确的章节，再来这一层。顺序反了就会得到一份漂亮但读者跑不起来的 README。

## 首屏

首屏顺序：**logo → 标题 → 一句话价值 → 徽章 → demo / hero**。

但**仓库既有形态优先**。如果仓库已经是 cover → logo+标题 → 标语 → 徽章，不要为了套这条顺序重排；只补缺失的部分（例如 logo 的深色模式版本）。仓库已经形成的形态本身是信息，读者可能已经习惯了。

**"怎么用"先于元数据。** 数据卡、指标对照表、配置清单、目录树都放在读者跑通之后。首屏放一张 13 行的元数据表，等于把"我们内部怎么记录"摆在了"你怎么用"前面——读者会先看到一堆自己不需要的字段。

首屏最常见的错误是放一张大图，里面没有项目名、标语或任何信息。抽象几何、渐变 hero、无字 cover 都属于这类：读者花 3 秒看完，得到 0 信息，还把真正有用的内容挤到首屏之外。**没有信息量的装饰图不要放。**

## 链接

给本地文件加可点击链接：`LICENSE`、数据文件、配置、入口源码、论文摘要、测试文件。零链接的 README 会逼读者自己去翻文件树，而大多数读者不会翻。

链接有两类，注意区别：

- **Markdown 链接** `[LICENSE](LICENSE)`：仓库自带的链接测试通常会检查它们，包括锚点。
- **HTML `<img>` / `srcset` / `<picture>`**：多数仓库的链接测试**不检查**这些。引用了新增资产却漏提交，CI 不会红，读者会看到坏图。所以新增资产必须在报告里点名。

## Logo

**什么时候生成**

- 生成：公开仓库、有品牌诉求、README 首屏需要标识。
- 跳过：内部小工具、私人实验、归档代码、极小脚本。
- 复用：仓库已有品牌资产。已有资产优先，不覆盖。

**怎么生成**

调用 `logo-design` 技能。brief 阶段就要给三样东西，否则它会输出三个一模一样的极简几何方向：

- **品牌色**。默认输出是 `#111` 单色，没有个性。
- **是否要 wordmark lockup**（标识 + 项目名字体组合），而不只是 mark。
- **2–3 个风格参照**（瑞士极简 / 终端感 / 学术 / 活泼），避免所有方向落在同一种极简几何上。

**产物约定**

- 路径遵循仓库既有资产目录（`assets/`、`public/` 等）；仓库没有约定时用 `docs/readme-assets/`。不要为了套模板新建目录。
- header 形态遵循仓库既有形态（独立 hero 240px，或 H1 内联 32px `align="top"`），只补 light/dark。
- **单色 mark 必须同时产出反白版**。logo-design 默认输出 `#111`，直接放 GitHub 深色模式看不见。做法：复制 SVG 把 `fill` 换成浅色（`#F9F9F7` / `#FFFFFF`），存为 `*-dark.svg`。
- 硬门槛：16px 可读、单色可读、反白可读、不裁切、≥10% 留白。logo-design 的 test sheet 会覆盖这些。

**注入片段**（GitHub 会剥离 `style=`，只用 HTML 属性）

独立 hero：

```html
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/readme-assets/logo-dark.svg">
    <img alt="PROJECT logo" src="docs/readme-assets/logo.svg" width="240">
  </picture>
</p>
```

H1 内联：

```html
<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg">
    <img src="assets/logo.svg" width="32" height="32" alt="PROJECT logo" align="top">
  </picture>
  PROJECT
</h1>
```

**换 logo 时的连带检查**

新 logo 与既有 cover / 品牌配色冲突时（例：旧 cover 是暖色抽象图，新 mark 是纯黑几何），必须一起处理：要么同步换 cover 或配色，要么把 cover 从 README 撤掉。不要让两种视觉语言并存在同一页。

旧 logo 文件先停用并报告，不要直接删——删文件是用户的决定。

## 徽章

- **数量上限 8**。超过就说明你在用徽章代替正文。
- **分三组**：identity（名称 / 版本 / 许可）、health（CI / 覆盖率 / 发布）、community（stars / 贡献者 / Discord）。
- **区分测量型与声明型**。测量型（license、CI、stars、PyPI 版本）由服务实时返回，可信。声明型（静态 `badge/python-3.11–3.14`）必须能指到仓库里的事实来源（`pyproject.toml` 的 `requires-python`）。两者都能加，但声明型要能说出来源。
- **没有发布渠道就不加版本徽章**，也不写 `pip install <name>`。无 PyPI、无 GitHub Release、无 tag 的项目挂版本徽章就是伪造。
- **动态数字不进正文段落**。star 数、下载量写进句子会在几天内过期；它们属于徽章。
- **URL 要实测**。加之前 curl 一下，确认返回 200 和 `image/svg+xml`。徽章服务对不存在的仓库会返回一张"repo not found"图，CI 徽章对没跑过的 workflow 也会给一张看起来正常的图。

## Star 趋势

- **先看 star 数**。少于 20 就整节省略——空图比没有图更差，读者会注意到你把一个空图表放在了页面上。
- **≥ 20 才放，且置文末**。它是社会证明，不是导航；放首屏会挤掉真正有用的内容。
- 默认用 star-history.com 片段，light/dark 用 `<picture>` 包一层：

```html
<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://api.star-history.com/svg?repos=OWNER/REPO&type=Date&theme=dark">
    <img alt="Star History Chart" src="https://api.star-history.com/svg?repos=OWNER/REPO&type=Date">
  </picture>
</p>
```

- **加固方案**：图出现 `Requires authentication`、或想彻底摆脱外部依赖时，用 `davila7/claude-code-templates` 的 `star-history-chart` 技能自托管——脚本拉 stargazers 渲染自适应 SVG，GitHub Actions 每周重新生成并提交，用仓库自带 `GITHUB_TOKEN`。前提是 Python + requests、workflow 有 `contents: write`、token 属于目标仓库的管理员或协作者（对第三方仓库不适用）。
- 背景：GitHub 自 2026-07 起把 `/repos/{owner}/{repo}/stargazers` 限制为管理员与协作者，政策仍在演进，第三方服务可能变化。

## 变更日志

- **没有 git 历史或没有发布节奏 → 整节省略**。两三个 commit 的仓库放变更日志是噪音。
- 有发布节奏时，README 只放**最近更新摘要（3–5 条）+ 链接**到 `CHANGELOG.md` 或 Releases。完整日志不要搬进 README。
- 生成用 `changelog-from-git`；不可用时手工从 `git log` 归纳。

## 贡献者

仅在贡献者 ≥ 5 人时加贡献者图（`contrib.rocks` 或 all-contributors）。一两个人的仓库放贡献者图只是噪音。

但**"贡献者信息"这一节和人数无关**，任何仓库都该有：测试怎么跑、目录布局、以及文档契约约束了什么（如果仓库有测试钉住 README）。读者里有一部分是来改代码的，他们需要的不是 star 图。

## 内部一致性

写完之后回头对一遍，这类矛盾比错别字更伤信任：

- 别说"唯一可执行的是 X"，自己的参数表里却还列着 Y（`-h/--help` 几乎总是能跑的）。
- 别说模块"只导出三样东西"，除非你确认过 `dir()`。
- 别写"保留原始行尾"这类行为断言，除非实测过（`csv` 的通用换行模式会把 CRLF 变成 LF）。
- 别把外部标识（arXiv ID、DOI、仓库 URL）当事实写，要么核过，要么标"待核实"且不给链接。

## 视觉组件（按类型条件触发）

| 组件 | 什么时候用 | 不要用在 |
|---|---|---|
| demo GIF / 视频 | UI 产品 | CLI、库、数据集 |
| mermaid 架构图 | 模块 ≥ 3 个，或有外部依赖 / 明确数据流 | 零依赖单模块库（是噪声） |
| HTML `<table>` feature grid | 功能多且成对（替代 bullet 列表） | 功能少于 4 个 |
| `<details>` 折叠 | 多包管理器安装、多语言示例、长输出 | 读者必须看到的内容 |
| 技术图标行（skillicons.dev） | 技术栈一眼可读有价值时 | 堆砌 |

## 反模式

| 反模式 | 为什么有害 |
|---|---|
| 把 stars / downloads 等动态数字写进正文 | 几天内就过期，且无法维护 |
| 徽章指向不存在的东西 | 读者点进去发现是空的，比没有徽章更伤信任 |
| 缺图时"发明"图片冒充真实截图 | 示意当实测是失信 |
| 超过 8 个徽章 / 徽章不分组 | 徽章墙掩盖了正文缺失 |
| star 趋势图放首屏 | 社会证明挤掉了导航和价值说明 |
| 0 star 挂 star 图 | 渲染出空图 |
| 一套固定骨架套所有仓库类型 | 一半章节对读者无用 |
| 大面积无信息装饰图占首屏 | 读者花时间看图，得到 0 信息 |
| 单色 logo 只出一版 | 深色模式下不可见 |
| 自动 commit / 自动建 LICENSE | 改了仓库所有权状态，超出 README 任务范围 |
