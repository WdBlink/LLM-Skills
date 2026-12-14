# 投资委员会完整评审

读 `references/evidence-protocol.md`、`references/debate-protocol.md`、`references/decision-rubric.md`。`回放样例` 仅执行 `python3 -IB "ROOT/scripts/review.py" "ROOT/examples/case.json" "ROOT/examples/turns.jsonl"` 并据记录解释分歧，标记历史模拟回放，禁止描述为新判断。`评审样例` 使用同一案例从头评审，不读答案。以下适用于新评审。

1. 按证据协议整理输入。用 `--mode review`，不加 `--method`。主会话按 `market`（价量与波动）、`sentiment`（样本与同源性）、`news`（事件条款和时点）、`fundamentals`（收入、现金流与资产质量）依次整理四份材料，只引当步 ID。缺类先报告，不编造。若只想质疑一个论点，建议改用 challenge。
2. 读 `methods/devil-advocate.md` 和 `methods/bull-bear-debate.md`，运行多空轮次。若原材料含共识估计，加入 `methods/variant-perception.md`。研究经理给五档 `recommendation` 及 `strategy`。提案检查员按模板固定 `action`，把何时成立或失效写入 `condition`，不构造真实持仓。
3. 读 `methods/pre-mortem.md`、`methods/risk-committee.md`、`methods/scenario-analysis.md`。按脚本交给进取、保守、中性角色。组合经理必须逐项回答提案和最近三方论据，并写 `revisit`。
4. 输出终裁、依据 ID、被采纳和被否决的异议、与研究经理结论的差异、三情景和观察触发器。禁止跳过风险阶段，禁止将模拟提案变成实际交易。
