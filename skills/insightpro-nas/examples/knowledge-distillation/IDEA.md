# 教师助手的类别排序能解释大容量差距下的蒸馏收益吗？

同一张图上，大教师和中等大小的助手都认对了真类，却可能对“第二像谁”意见不同。把教师给出的全部概率值原封不动地留在这张图上，只让助手决定哪些非目标类分到较高的概率。**假设是这一步能帮助极小学生，且收益比中等学生更大。**

## 问题从哪里来

知识蒸馏领域的问题条目 `knowledge-distillation-P0148` 汇集了不同教师与教学时机的限制。其中成员 `m54429` 对应视觉分类的容量差距与输出分布失配。关联洞见 `knowledge-distillation-I0138` 的成员 `m420867` 记录了分阶段蒸馏有益的情形，`m51673` 对应的论文摘要则报告一些连续蒸馏设置无效。这使“本次实验中助手是否确实有益”成为首个实证问题。[问题与成员](https://pbtmcloud.cn:9445/api/v1/entries/knowledge-distillation-P0148) · [洞见与成员](https://pbtmcloud.cn:9445/api/v1/entries/knowledge-distillation-I0138)

## 为什么选这个实验

再加一个助手、调整蒸馏温度，或为排序加一项损失，都无法单独区分两个解释。助手可能只改变了这张图上的真类置信度和各级非目标概率的大小，也可能提供了更适合小学生学习的类别顺序。

把每个模型的软标签拆成两份。一份包含真类概率和从大到小排好的其余概率，一份是非目标类别名的有序列表。将教师和助手的两份信息交叉，得到四组软标签。同一概率来源下，换排序前后的真类概率、整组概率值和熵逐图相同。首个实验只对教师和助手都判对的视图实施交换，在其他视图上统一用教师，以排除直接更正答案的影响。

## 哪些工作已经做过

| NAS 论文与阅读位置 | 已有结果或操作 | 本题尚待验证的差异 |
| --- | --- | --- |
| Improved Knowledge Distillation via Teacher Assistant（420867），abstract、insight.works_when。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/420867) | 作者在视觉分类中使用中等容量的助手分段蒸馏，本题沿用该模型链及其标准训练作为参照。 | 作者比较助手大小与分段数。本题固定助手，只在相同的逐样本概率谱上替换非目标类别的名次。 |
| Born Again Neural Networks（88418），abstract（DKPP、CWTM）、insight.mechanism、boundaries。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/88418) | 同架构自蒸馏中已有对预测做置换（DKPP）以分析暗知识，也已区分置信度与错误类别关系。 | 本题取另一个已训练模型对同一张图给出的顺序，双向交叉教师与助手的概率谱，并预先比较两种学生容量。本轮卡片未展示 DKPP 全部实验。 |
| Rethinking the Dark Knowledge and Kullback-Leibler Divergence Loss in Knowledge Distillation Under Capacity Mismatching（426949），abstract、technique.role、observations[0]。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/426949) | RCKD 已针对容量失配，把类别相对次序作为蒸馏信号，用余弦相似度对齐相对置信度矩阵。 | 本题保留相同的 KL 训练，改变训练目标中谁的排序得到采用，测量助手贡献。任何笼统的“显式保留排序”贡献均已被覆盖。 |
| A Good Teacher Adapts Their Knowledge for Distillation（54429），abstract、insight.mechanism、technique.role。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/54429) | 作者区分类间相似性与类内分布，观察到分布失配影响学习，并在蒸馏前微调教师。 | 本题冻结教师和助手，对同一图像交换非目标类别的名次，固定真类概率和整组概率值。AID 的类内分布与这一逐图操作定义不同。 |
| On the Efficacy of Knowledge Distillation（51673），abstract、insight.statement、boundaries。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/51673) | 该文报告，更大、更准确的教师有时难以模仿，其实验中的若干连续蒸馏设置无效，早停教师能缓解问题。 | 该结果给助手收益提供反例。本题先检验标准助手有无收益，再测试收益是否随排序互换而转移。 |
| Efficient One Pass Self-Distillation with Zipf’s Label Smoothing（322621），abstract、technique.role。[NAS 论文卡](https://pbtmcloud.cn:9445/api/v1/papers/322621) | Zipf’s LS 已将排序后的概率形状与在线预测结合，用于生成自蒸馏的软监督。 | 本题双方都是固定的已训练模型，使用它们真实、逐图的概率谱，做双向互换及容量交互，作为机制检验。 |

最接近的先例已经包含对概率的置换、类别排序的显式学习和按排序构造软标签。检索后的剩余问题是，**真实助手的逐图类别顺序**能否把其收益带到**原教师的概率值**上，以及这一效应是否随学生容量变化。新颖性仅在该 NAS 快照内比较，待独立核验。

## 如何推翻

在同一 CIFAR-100 分类任务上固定 ResNet-56 教师和 ResNet-32 助手，对 ResNet-8 与 ResNet-20 检查四种软目标。记录测试 top-1、标准助手链相对直接蒸馏的收益，以及固定概率值时更换排序产生的差异。

若最小学生没有从标准助手获益，便缺少待解释的现象。若确有收益，但助手排序的配对效应上界不大于零，排序解释在该设置中失败。若极小学生相对中等学生的排序效应差上界不大于零，容量交互预测失败。区间跨零时，结果仍不确定。固定随机顺序若与助手顺序产生等效收益，则需要转向一般扰动解释。

本次验证仅使用 NAS 英文快照中的成员、摘要和结构化卡片。实验尚未运行。检索序列和实施细节见 [检索记录](SEARCH_LOG.md) 与 [研究蓝图](RESEARCH_BLUEPRINT.md)。
