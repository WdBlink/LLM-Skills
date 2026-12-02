# 检索记录｜视觉模型知识蒸馏的容量差距

2026-12-02，在本地安装的 InsightPro 客户端查询自建 NAS 英文快照。命令表中各行省略了相同前缀 `python3 "$HOME/.codex/skills/insightpro-nas/scripts/query.py"`。本轮实际阅读的是 `papers/batch` 返回的摘要和结构化字段，单篇论文链接需要本机凭据。所有查询均使用同一台 NAS。[NAS 接口说明](https://pbtmcloud.cn:9445/llms.txt)

## 查询序列

同一批独立查询按提交顺序列出。列表单页最多取四条，论文批次至多四篇。合计 38 个成功请求、一次初始网络失败、十一篇去重论文卡。没有访问第三方站点、论文全文或数据集。

| 序号 | 相对接口与实际参数 | 服务返回的条目或论文，及翻页情况 |
| --- | --- | --- |
| 01 | `domains 'q=knowledge distillation' limit=3` | 沙箱内报 `curl 6`，客户端提示检查 IPv6、DNS、TLS 和端口，未获数据。 |
| 02 | `domains 'q=knowledge distillation' limit=3` | 对同一固定只读命令申请网络权限后成功。唯一命中 `knowledge-distillation`，`has_more=false`。 |
| 03 | `domains/knowledge-distillation` | `knowledge-distillation`，175 个问题、191 个洞见、1,063 篇论文，服务报告 1,063 张来源卡 |
| 04 | `domains/knowledge-distillation/problems 'q=capacity gap' limit=3` | `knowledge-distillation-P0155`、`knowledge-distillation-P0348`、`knowledge-distillation-P0053`，该查询已达末页 |
| 05 | `domains/knowledge-distillation/insights 'q=capacity gap' limit=3` | `knowledge-distillation-I0389`、`knowledge-distillation-I0207`，该查询已达末页 |
| 06 | `search 'q=teacher assistant' unit=knowledge-distillation kind=problem mode=all limit=3` | `knowledge-distillation-P0148`、`knowledge-distillation-P0281`、`knowledge-distillation-P0187`，该查询已达末页 |
| 07 | `search 'q=teacher assistant' unit=knowledge-distillation kind=insight mode=all limit=3` | `knowledge-distillation-I0282`、`knowledge-distillation-I0138`、`knowledge-distillation-I0251`，还有下一页 `offset=3` |
| 08 | `domains/knowledge-distillation/papers 'q=teacher assistant' limit=4` | `228516`、`304941`、`420867`、`49774`，该查询已达末页 |
| 09 | `domains/knowledge-distillation/papers 'q=stronger teacher' limit=3` | `183480`、`5052`，该查询已达末页 |
| 10 | `domains/knowledge-distillation/papers 'q=capacity gap' limit=4` | `202820`、`233265`、`236642`，该查询已达末页 |
| 11 | `search 'q=non-target' unit=knowledge-distillation kind=problem mode=all limit=3` | `knowledge-distillation-P0069`、`knowledge-distillation-P0107`，该查询已达末页 |
| 12 | `search 'q=non-target' unit=knowledge-distillation kind=insight mode=all limit=4` | `knowledge-distillation-I0253`、`knowledge-distillation-I0149`、`knowledge-distillation-I0008`，该查询已达末页 |
| 13 | `domains/knowledge-distillation/papers 'q=Decoupled Knowledge Distillation' limit=4` | `16110`、`187065`、`262120`、`266608`，还有下一页 `after=266608` |
| 14 | `domains/knowledge-distillation/papers 'q=rank' limit=4` | `137806`、`166906`、`170653`、`182970`，还有下一页 `after=182970` |
| 15 | `entries/knowledge-distillation-P0148` | `knowledge-distillation-P0148`，25 个成员，重点成员如下表 |
| 16 | `entries/knowledge-distillation-I0138` | `knowledge-distillation-I0138`，29 个成员，重点成员如下表 |
| 17 | `papers/batch 420867 183480 164046 51673` | `420867`、`183480`、`164046`、`51673`，`missing_ids=[]` |
| 18 | `domains/knowledge-distillation/papers 'q=permutation' limit=3` | 0 个命中，该查询已达末页 |
| 19 | `domains/knowledge-distillation/papers 'q=shuffle' limit=3` | 0 个命中，该查询已达末页 |
| 20 | `search 'q=rank permutation' unit=knowledge-distillation kind=insight mode=all limit=3` | 0 个命中，该查询已达末页 |
| 21 | `domains/knowledge-distillation/papers 'q=dark knowledge' limit=3` | `426949`，该查询已达末页 |
| 22 | `domains/knowledge-distillation/papers 'q=Decoupled Knowledge Distillation' limit=4 after=266608` | `342097`，该查询已达末页 |
| 23 | `papers/batch 54429 342097 426949` | `54429`、`342097`、`426949`，`missing_ids=[]` |
| 24 | `search 'q=relative confidence' unit=knowledge-distillation kind=insight mode=all limit=3` | `knowledge-distillation-I0392`，该查询已达末页 |
| 25 | `search q=NCKD unit=knowledge-distillation kind=insight mode=all limit=3` | `knowledge-distillation-I0008`，该查询已达末页 |
| 26 | `search 'q=inter-class relations' unit=knowledge-distillation kind=insight mode=all limit=3` | 0 个命中，该查询已达末页 |
| 27 | `domains/knowledge-distillation/papers 'q=label smoothing' limit=3` | `192215`、`242360`、`322621`，还有下一页 `after=322621` |
| 28 | `domains/knowledge-distillation/papers 'q=swap' limit=3` | 0 个命中，该查询已达末页 |
| 29 | `papers/batch 192215 322621 49774` | `192215`、`322621`、`49774`，`missing_ids=[]` |
| 30 | `domains/knowledge-distillation/papers 'q=Born Again' limit=3` | `227040`、`88418`，该查询已达末页 |
| 31 | `search q=DKPP unit=knowledge-distillation kind=insight mode=all limit=3` | 0 个命中，该查询已达末页 |
| 32 | `search 'q=permuted predictions' unit=knowledge-distillation kind=insight mode=all limit=3` | 0 个命中，该查询已达末页 |
| 33 | `domains/knowledge-distillation/papers 'q=ranking of classes' limit=3` | 0 个命中，该查询已达末页 |
| 34 | `papers/batch 88418` | `88418`，`missing_ids=[]` |
| 35 | `search 'q=Born-Again' unit=knowledge-distillation kind=insight mode=all limit=3` | `knowledge-distillation-I0050`、`knowledge-distillation-I0005`，该查询已达末页 |
| 36 | `search q=Zipf unit=knowledge-distillation kind=insight mode=all limit=3` | `knowledge-distillation-I0005`，该查询已达末页 |
| 37 | `search q=TCKD unit=knowledge-distillation kind=insight mode=all limit=3` | 0 个命中，该查询已达末页 |
| 38 | `entries/knowledge-distillation-I0005` | `knowledge-distillation-I0005`，60 个成员，重点成员如下表 |
| 39 | `entries/knowledge-distillation-I0392` | `knowledge-distillation-I0392`，9 个成员，重点成员如下表 |

标题 `Decoupled Knowledge Distillation` 首屏没有正题，沿服务给出的游标 `after=266608` 取得 342097。`rank`、`label smoothing` 和 `teacher assistant` 洞见三个宽检索仅抽取首屏，后续改用具体题名、方法名与论文卡核查。所有零命中均限于相应索引和参数。

## 从条目追溯到卡片

下表各行均在 `knowledge-distillation` 领域。`m` 加论文号是接口实际返回的成员 ID。条目的 `source=fulltext` 表示 NAS 整理该成员时使用的来源层级。本轮亲自读到的是成员字段、论文摘要和结构化卡片。

| 条目与成员 | 已核对的成员字段及其含义 |
| --- | --- |
| `P0148/m54429`、`I0138/m54429` | `statement`、`scope_tag`、`works_when`、`supporting_papers` 落到分类蒸馏与模型输出失配。问题成员自身 `mechanism` 为空，机制从洞见成员与论文卡确认。[问题](https://pbtmcloud.cn:9445/api/v1/entries/knowledge-distillation-P0148) · [洞见](https://pbtmcloud.cn:9445/api/v1/entries/knowledge-distillation-I0138) |
| `I0138/m420867`、`I0138/m51673` | `statement`、`scope_tag` 和各自的 `supporting_papers` 落到有容量差距的视觉分类。核对两篇 `abstract` 后保留助手是否奏效的分歧。[洞见](https://pbtmcloud.cn:9445/api/v1/entries/knowledge-distillation-I0138) |
| `I0005/m88418`、`I0005/m322621`、`I0005/m192215` | `scope_tag` 区分同架构自蒸馏、Zipf 软标签与按样本置信度平滑。DKPP 来自 88418 的 `abstract`。[洞见](https://pbtmcloud.cn:9445/api/v1/entries/knowledge-distillation-I0005) |
| `I0392/m426949` | 聚合条目标题侧重语言模型，成员 `scope_tag` 明写分类容量失配，`statement` 提到对齐相对置信度矩阵。再次核对 426949 的 `abstract` 与 `technique.role`。[洞见](https://pbtmcloud.cn:9445/api/v1/entries/knowledge-distillation-I0392) |

## 实际回读的论文

| 论文卡与题名 | 读到的位置 | 在取舍中的作用 |
| --- | --- | --- |
| Improved Knowledge Distillation via Teacher Assistant（420867）。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/420867) | `abstract`、`insight.works_when`、`boundaries` | 标准助手链的原始依据，覆盖 CIFAR 视觉分类。 |
| Knowledge Distillation from A Stronger Teacher（183480）。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/183480) | `abstract`、`insight.mechanism`、`technique.role` | DIST 已经通过类间与类内相关性训练，可排除把关系匹配本身作为新增贡献。 |
| Minimal Distillation Schedule for Extreme Language Model Compression（164046）。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/164046) | `abstract`、`insight.statement` | MiniDisc 选择助手规模，专门研究极端语言模型压缩，未拿来作图像分类的直接证据。 |
| On the Efficacy of Knowledge Distillation（51673）。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/51673) | `abstract`、`insight.statement`、`boundaries` | 作者报告对连续蒸馏不利的设置。保留为反例。 |
| A Good Teacher Adapts Their Knowledge for Distillation（54429）。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/54429) | `abstract`、`technique.role`、`observations[0]` | AID 已在容量不匹配条件下分解分布并微调教师。 |
| Decoupled Knowledge Distillation（342097）。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/342097) | `abstract`、`insight.mechanism`、`technique.role` | DKD 已区分目标与非目标信息，提示固定真类置信度并研究后者。 |
| Rethinking the Dark Knowledge and Kullback-Leibler Divergence Loss in Knowledge Distillation Under Capacity Mismatching（426949）。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/426949) | `abstract`、`technique.role`、`observations[0]` | RCKD 已将容量失配与类间排序联系起来。 |
| Self-Distillation as Instance-Specific Label Smoothing（192215）。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/192215) | `abstract`、`insight.statement` | 提示按样本变化的置信度与预测多样性可能影响自蒸馏。 |
| Efficient One Pass Self-Distillation with Zipf’s Label Smoothing（322621）。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/322621) | `abstract`、`technique.role` | 用在线预测生成 Zipf 形状的软监督，说明重排软标签的数值并非新概念。 |
| Densely Guided Knowledge Distillation Using Multiple Teacher Assistants（49774）。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/49774) | `abstract` | 多级助手连通不同训练阶段，是增加助手数量的已有方案。 |
| Born Again Neural Networks（88418）。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/88418) | `abstract`、`insight.mechanism`、`boundaries` | DKPP 的近邻先例。摘要出现历史字符转码问题，题名、DKPP 与 CWTM 字段可辨。 |

## 选题在查重后如何改变

最初考虑以“助手缓和容量差距”“修改非目标类别权重”或“保留类间排序”作为贡献。420867 与 49774 覆盖多级助手，342097 涵盖非目标分布的作用，183480 与 426949 涵盖类别关系。随后查询普通置换、类别交换和概率平滑，用题名找到 88418 的 DKPP 和 322621 的 Zipf 软监督。只有“固定逐图概率谱，教师与真实助手双向交换非目标类别顺序，并测两档学生的交互”进入正式选题。

截至本次检索，快照内已排除把置换、排序蒸馏、助手链单独当作新贡献。全文的正文与附录、快照覆盖之外的论文以及异名方法仍可能包含相同对照。`DKPP` 与 `permuted predictions` 在洞见关键词索引中均零命中，但 88418 的 `abstract` 明写 DKPP。这是对单一空检索的实测反例。新颖性仅在该快照内比较，待独立核验。
