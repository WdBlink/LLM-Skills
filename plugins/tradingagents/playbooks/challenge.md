# 质询，不做终裁

1. 从 `references/routing.md` 选内部方法。读 `references/evidence-protocol.md`、`references/debate-protocol.md`、`references/decision-rubric.md`、`methods/devil-advocate.md`。有 debate 时读 `methods/bull-bear-debate.md`，有 risk 时读 `methods/pre-mortem.md`、`methods/risk-committee.md`。有 risk 或 scenario 时读 `methods/scenario-analysis.md`。将相关方法要点带入角色包，不把报告全文带入。
2. 锁定一个可被推翻的论点和期限。显式请求合成样例时用 `examples/case.json`。只有裸观点时按证据协议做假设质询；不能在没有证据时宣称已跑完多轮评审。若为两种竞争解释，写进同一个 question。
3. 按证据协议循环，`--mode challenge`，在每次调用中保持选定的 `--method` 不变。基础流程为 challenge → synthesis；debate 用多空交锋代替单次反方；risk 在综合前插入三方风控。末步给出 `falsifier` 和 `unresolved`。不要求额外的无关证据类别。
4. 交付最强反例、原论点还能成立的部分、证伪信号、未决问题和证据 ID。按需列出辩论让步或三种情景。只评风险时突出失败路径、预警和可逆性。不要给买卖评级。
