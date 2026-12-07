# 校验：文档契约与收尾

改 README 之前先找仓库对 README 的硬约束。这一步花两分钟，能省掉一次 CI 变红。

## 第 0 步：找文档契约

```sh
grep -rn "README" tests/ scripts/ .github/ 2>/dev/null
```

看有没有对 README 内容的断言。常见形态：

| 契约 | 长什么样 | 意味着 |
|---|---|---|
| 离线示例块 | `<!-- offline: analyze -->` 注释 + 代码块，`scripts/` 里有正则提取并真的执行 | 不能删、不能改顺序、不能改命令 |
| 块顺序与数量 | `{"README.md": ["analyze", "eligible", "csv", "python"]}` | 章节可以加，示例块不能乱 |
| 双语一致 | `assert blocks == english` | `README.md` 与 `README.zh-CN.md` 必须同步改 |
| 输出投影 | 首个 ```json 块必须等于实际计算结果 | 改了代码就要同步改 README 里的输出 |
| flag 存在性 | 行首 `market-mainline ...` 的每个 `--flag` 必须在 `--help` 里 | 命令行表格用 `\|` 开头可避开这类检查 |
| 禁止的安装命令 | `assert 'pip install market-mainline' not in text` | 没发布就不能写包管理器安装 |
| 本地链接与锚点 | 遍历 `[...](...)`，锚点必须匹配标题 slug | 加标题后要同步导航；HTML `<img src>` 不受检查 |
| 元数据一致 | `pyproject.toml` 的 dependencies / requires-python 被断言 | 文档里的依赖声明要和真实元数据一致 |

**多语言 README 通常被要求同步**——这是最容易漏的一条：改了英文版忘了中文版，测试立刻红。

## 校验清单

改完之后逐项过：

1. **仓库自带的文档测试通过**。有就一定要跑（`pytest`、`npm test`、`make docs` 等）。
2. **本地链接与锚点可解析**。标题改了，导航里的 `#slug` 要跟着改。
3. **图片路径存在**。HTML `<img src>` 和 Markdown `![](...)` 都要查，包括新增的 logo 两版。
4. **徽章 URL 返回 200 + `image/svg+xml`**。用 `curl -s -o /dev/null -w "%{http_code} %{content_type}\n" -L <url>`。
5. **命令可运行**。在授权范围内实际跑一遍；跑不了就标注"未执行"，不要写成实测。命令里的解释器名字要确认存在（很多机器没有 `python`，只有 `python3`）。
6. **依赖装得上**。pin 住的包在读者可能用的 Python 版本上有 wheel 吗？`torch 2.4.1`、`faiss-cpu 1.8.0` 这类只发到 cp312 的包，在 3.13+ 上根本装不上。装不上就写清可用的版本范围。
7. **类型写的是运行时类型**。schema 表里的类型列要和读者实际拿到的对象一致（`csv.DictReader` 出来全是 `str`）。语义类型写在"含义"里。
8. **内部一致**。别写"唯一可执行的是 X"而参数表里还有 Y；别说"只导出三样东西"而没查过 `dir()`；别写没实测过的行为断言（"保留原始行尾"就是常见的一个假断言）。
9. **外部标识核过**。arXiv ID、DOI、仓库 URL 要么打开确认过，要么标"待核实"且不给链接。
10. **声明型徽章能指到来源**。例如 python 版本徽章对应 `pyproject.toml` 的 `requires-python`。
11. **没有残留引用**。删掉资产文件后，全仓 grep 一遍确认没有 Markdown、脚本、配置还在引用它。
12. **没做越权动作**。没有 commit、没有建 LICENSE、没有改 GitHub 元数据、没有删用户的文件。

## 新增资产必须一起提交

README 引用了新增文件（logo 深色变体、截图、图表）时，在报告里**点名列出这些文件**，说明它们要和 README 一起提交。

原因：多数仓库的链接测试只扫 Markdown 链接（`[...](...)`），**不扫 `<img src>`、`<srcset>`、`<picture>`**。漏提交不会让 CI 变红，只会让读者在深色模式下看到一个 404 的破图。评审抓到过真实案例：一份 README 引用了 `assets/logo-dark.svg`，如果只合并 README 的 diff 就会这样。

## 报告格式

收尾时给这几行，简短：

- **改了什么**：按文件列，每条一句话。
- **实际跑了哪些检查**：命令 + 结果。跑不了的写明没跑。
- **验证结果**：通过 / 失败 / 未执行。
- **留给用户决定的事**：例如新 logo 与旧 cover 配色冲突、孤儿资产文件要不要删、logo 概念选哪个方向。
- **已知限制**：哪些声明没验证、哪些章节是按类型规范推断的。

不要在报告里说"已完成"却跳过检查；也不要把"没跑"写成"通过"。

## 完整案例：market-mainline（2026-12-05）

对象：Python 零依赖库 + CLI，MIT，0 star，2 个 commit，无 tag / Release，`README.md` + `README.zh-CN.md` 双语。

**发现的契约**（`tests/test_docs.py` + `scripts/smoke_install.py`）：

- `<!-- offline: X -->` 块必须按 `["analyze", "eligible", "csv", "python"]` 顺序出现，README 与中文版块列表必须完全一致。
- 首个 ```json 块必须等于 `compute_mainline()` 的实际投影。
- 行首命令的每个 `--flag` 必须存在于 `--help` 输出。
- README 里禁止出现 `pip install market-mainline`。
- 所有本地 Markdown 链接与锚点必须可解析。

**改动**：header logo 换成新 mark 的 light/dark `<picture>`；加 3 个徽章（license / CI / python 版本，均实测 200）；新增 CLI flag 表（双语同步，表格行以 `|` 开头避开 flag 检查）；删掉 0 star 的 Star History；随后撤掉无信息量的抽象 cover，并删除两个孤儿资产。

**校验**：`pytest -q` → 175 passed；3 个徽章 URL 200 + `image/svg+xml`；全仓 grep 确认无残留引用。

**这次跑出来的经验**（已回填进本技能）：

- 仓库自带 README 测试是硬约束，必须在改之前读。
- 多语言 README 同步不是可选项。
- star 图需要阈值，0 star 放空图是减分。
- 单色 logo 必须出反白版，否则深色模式看不见。
- 装饰性 cover 没信息量，撤掉比留着好。
- 优先级链生效过：仓库既有首屏形态（cover → logo+标题 → 标语）优先于借来的排版顺序规则。
