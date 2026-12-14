import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CASE = ROOT / "examples/case.json"
LOG = ROOT / "examples/turns.jsonl"


class ReviewTest(unittest.TestCase):
    def setUp(self):
        self.case = json.loads(CASE.read_text(encoding="utf-8"))
        self.rows = [json.loads(line) for line in LOG.read_text(encoding="utf-8").splitlines()]

    def run_log(self, rows, error=None):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp) / "case.json"
            case.write_text(json.dumps(self.case), encoding="utf-8")
            result = subprocess.run(
                [sys.executable, str(ROOT / "scripts/review.py"), str(case), "-"],
                input="".join(json.dumps(row) + "\n" for row in rows),
                text=True, capture_output=True,
            )
        if error:
            self.assertEqual(result.returncode, 2, result.stderr)
            self.assertIn(error, result.stderr)
            self.assertFalse(result.stdout)
        else:
            self.assertEqual(result.returncode, 0, result.stderr)
            return json.loads(result.stdout)

    def test_handoffs(self):
        desks = ["market", "sentiment", "news", "fundamentals"]
        for index, desk in enumerate(desks):
            packet = self.run_log(self.rows[:index])
            self.assertEqual(packet["next"], desk)
            self.assertFalse(packet["inputs"])
            self.assertEqual({item["desk"] for item in packet["evidence"].values()}, {desk})
        self.assertEqual(list(self.run_log(self.rows[:4])["inputs"]), desks)
        self.assertEqual(list(self.run_log(self.rows[:6])["inputs"]), ["bull.1", "bear.1"])
        trader = self.run_log(self.rows[:7])
        self.assertEqual(list(trader["inputs"]), ["research_manager", "market"])
        self.assertNotIn("S1", trader["evidence"])
        self.assertEqual(list(self.run_log(self.rows[:8])["inputs"]), desks + ["trader"])
        final = self.run_log(self.rows[:-1])
        self.assertNotIn("final_rating", final)
        self.assertEqual(list(final["inputs"]), ["research_manager", "trader", "aggressive.1",
                                                 "conservative.1", "neutral.1"])

    def test_final_judgment_can_override_the_proposal(self):
        result = self.run_log(self.rows)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(result["investment_plan"]["recommendation"], "Overweight")
        self.assertEqual(result["trader_investment_plan"]["action"], "Buy")
        self.assertEqual(result["final_rating"], "Hold")
        self.assertEqual(result["final_trade_decision"], self.rows[-1])
        self.rows[-1].update(rating="REVIEW", text="无法给出有效评级，需复核。")
        self.assertEqual(self.run_log(self.rows)["status"], "review")

    def test_disagreement_requires_answers(self):
        for index, key in [(5, "bull.1"), (6, "bear.1"), (10, "conservative.1"), (11, "aggressive.1")]:
            with self.subTest(index=index):
                edited = dict(self.rows[index]["answers"])
                del edited[key]
                self.run_log(self.rows[:index] + [dict(self.rows[index], answers=edited)], "must answer")

    def test_skip_overrun_and_invalid_decisions(self):
        self.run_log(self.rows[:3] + self.rows[4:], "expected fundamentals")
        self.run_log(self.rows[:9] + self.rows[10:], "expected conservative.1")
        self.run_log(self.rows + self.rows[-1:], "after portfolio_manager")
        self.run_log(self.rows[:7] + [dict(self.rows[7], action="Sell")], "invalid action")
        self.run_log(self.rows[:-1] + [dict(self.rows[-1], rating="unknown")], "invalid rating")

    def test_only_cited_evidence_passes_downstream(self):
        self.run_log([dict(self.rows[0], refs=["N1"])], "invalid refs")
        self.run_log(self.rows[:7] + [dict(self.rows[7], refs=["S1"])], "invalid refs")
        self.case["evidence"]["N1"]["fact"] = "变更后的公告"
        self.run_log(self.rows, "case_sha256")
        self.case["evidence"]["N1"]["date"] = "2026-07-01"
        self.run_log([], "after as_of")
        del self.case["evidence"]["N1"]
        self.run_log([], "missing evidence")

    def test_two_independent_round_limits(self):
        self.case.update(debate_rounds=2, risk_rounds=3)
        rows = []
        sequence = ["market", "sentiment", "news", "fundamentals", "bull.1", "bear.1",
                    "bull.2", "bear.2", "research_manager", "trader"]
        for n in (1, 2, 3):
            sequence.extend([f"aggressive.{n}", f"conservative.{n}", f"neutral.{n}"])
        for step in sequence + ["portfolio_manager"]:
            packet = self.run_log(rows)
            self.assertEqual(packet["next"], step)
            row = packet["template"]
            if step == "bull.2":
                self.assertEqual(list(row["answers"]), ["bear.1"])
            if step == "conservative.2":
                self.assertEqual(set(row["answers"]), {"trader", "aggressive.2", "neutral.1"})
            row.update(text="合成测试", refs=list(packet["evidence"]))
            if "answers" in row:
                row["answers"] = dict.fromkeys(row["answers"], "交付金额未知，不能推断收入。")
            if "scenarios" in row:
                row["scenarios"] = self.rows[10]["scenarios"]
            if step == "research_manager":
                row.update(recommendation="Underweight", strategy="模拟下调")
            if step == "trader":
                self.assertEqual(row["action"], "Sell")
                row["condition"] = "检查订单"
            if step == "portfolio_manager":
                row.update(rating="Underweight", revisit="核对验收")
            rows.append(row)
        self.assertEqual(self.run_log(rows)["final_rating"], "Underweight")


if __name__ == "__main__":
    unittest.main()
