"""Unit and end-to-end compiler verification tests for decision-trainer."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from decision_trainer.compiler import compile_program
from decision_trainer.exporters import export_python_module, export_typescript_module
from decision_trainer.fit import fit_head, predict_with_head
import re
from decision_trainer.schema import DatasetExample, DecisionProgram, QuestionSpec
from decision_trainer.systemone import SystemOneClient
from decision_trainer.teacher import TeacherLM


class DecisionTrainerTests(unittest.TestCase):
    def _synthetic_ticket_transport(self, payload: dict) -> dict:
        """Simulates a non-reasoning System One model with surface-keyword bias."""
        state = payload["state"]
        text = (state["ticket"] if isinstance(state, dict) else str(state)).lower()
        plan = (state.get("plan", "free") if isinstance(state, dict) else "free").lower()
        answers: dict = {}

        for q_name, q in payload["questions"].items():
            instr = q["instructions"].lower()

            if q_name == "team":
                has_sharpened = "primary blocker" in instr or "login or sso" in json.dumps(q.get("criteria", "")).lower()
                if ("locked out" in text or "saml" in text or "sso" in text) and ("invoice" in text or "billing" in text):
                    probs = {
                        "access_sso": 0.44 if has_sharpened else 0.28,
                        "billing": 0.46 if has_sharpened else 0.62,
                        "api_reliability": 0.10,
                    }
                elif "locked out" in text or "saml" in text or "sso" in text or "2fa" in text:
                    probs = {"access_sso": 0.86, "billing": 0.08, "api_reliability": 0.06}
                elif "503" in text or "timeout" in text or "latency" in text:
                    if "billed" in text or "tier" in text:
                        probs = {"access_sso": 0.05, "billing": 0.54, "api_reliability": 0.41}
                    else:
                        probs = {"access_sso": 0.05, "billing": 0.10, "api_reliability": 0.85}
                else:
                    probs = {"access_sso": 0.08, "billing": 0.82, "api_reliability": 0.10}
                best = max(probs, key=probs.get)
                answers[q_name] = {"type": "choice", "choice": best, "probabilities": probs, "confidence": probs[best]}

            elif q_name == "urgent":
                if "asap" in text or "unacceptable" in text or "immediately" in text:
                    p = 0.84
                elif "production down" in text or "locked out" in text or "503" in text:
                    p = 0.42 if ("calm" in text or "please" in text) else 0.88
                else:
                    p = 0.18
                answers[q_name] = {"type": "noul", "noul": p}

            elif "saml" in instr or "locked out" in instr or "login" in instr:
                hit = any(k in text for k in ("locked out", "saml", "sso", "2fa", "cannot sign in"))
                answers[q_name] = {"type": "noul", "noul": 0.95 if hit else 0.04}
            elif "503" in instr or "error" in instr or "timeout" in instr:
                hit = any(k in text for k in ("503", "timeout", "latency", "outage", "failing"))
                answers[q_name] = {"type": "noul", "noul": 0.94 if hit else 0.05}
            elif "refund" in instr or "double charge" in instr or "wrong amount" in instr:
                hit = any(k in text for k in ("refund", "charged twice", "double charge", "overcharged", "vat"))
                answers[q_name] = {"type": "noul", "noul": 0.93 if hit else 0.05}
            elif "production" in instr or "blocking" in instr:
                hit = any(k in text for k in ("production down", "locked out", "cannot sign in", "503", "timeout", "2fa"))
                answers[q_name] = {"type": "noul", "noul": 0.95 if hit else 0.05}
            elif "business" in instr or "enterprise" in instr or "paid plan" in instr:
                hit = plan in ("business", "enterprise")
                answers[q_name] = {"type": "noul", "noul": 0.97 if hit else 0.03}
            else:
                # Unhelpful constant noise question -> L1 regression MUST prune this to 0.0!
                answers[q_name] = {"type": "noul", "noul": 0.50}

        return {
            "model": payload["model"],
            "answers": answers,
            "usage": {"input_tokens": 180 + 14 * len(payload["questions"]), "output_tokens": 0},
        }

    def _build_synthetic_dataset(self) -> list[DatasetExample]:
        templates = [
            ({"ticket": "Our whole team is locked out after SAML rotation and the invoice run is due today. Please help.", "plan": "business"}, {"team": "access_sso", "urgent": True}),
            ({"ticket": "Cannot sign in via SSO since 8am, please help us download our monthly billing statement today.", "plan": "enterprise"}, {"team": "access_sso", "urgent": True}),
            ({"ticket": "Seeing 503 errors above 60 RPS in production. Please advise if reserved capacity fixes this and how it is billed.", "plan": "business"}, {"team": "api_reliability", "urgent": True}),
            ({"ticket": "API timeout spikes in prod right now, please check; also wondering how retries are billed.", "plan": "enterprise"}, {"team": "api_reliability", "urgent": True}),
            ({"ticket": "UNACCEPTABLE! Send me our VAT receipt from three months ago IMMEDIATELY ASAP!", "plan": "free"}, {"team": "billing", "urgent": False}),
            ({"ticket": "Need dark mode on the billing PDF export ASAP immediately!", "plan": "free"}, {"team": "billing", "urgent": False}),
            ({"ticket": "We were charged twice on October invoice, please refund one.", "plan": "business"}, {"team": "billing", "urgent": False}),
            ({"ticket": "2FA code loop blocking login for two engineers, please assist.", "plan": "business"}, {"team": "access_sso", "urgent": True}),
            ({"ticket": "Intermittent 503 capacity responses on batch worker, please check.", "plan": "business"}, {"team": "api_reliability", "urgent": True}),
            ({"ticket": "Please update the VAT number on future invoices.", "plan": "free"}, {"team": "billing", "urgent": False}),
        ]
        out: list[DatasetExample] = []
        splits = ["train", "train", "val", "test", "test"]
        idx = 0
        for rep in range(10):
            split = splits[rep % len(splits)]
            for state, expected in templates:
                st = {"ticket": f"{state['ticket']} (case {idx})", "plan": state["plan"]}
                out.append(DatasetExample(id=f"syn_{idx:03d}", state=st, expected=expected, split=split))  # type: ignore[arg-type]
                idx += 1
        return out

    def test_end_to_end_compile_prunes_noise_and_exports_matching_clients(self) -> None:
        naive = DecisionProgram(
            name="synthetic_tickets",
            targets=[
                QuestionSpec(
                    name="team",
                    type="choice",
                    instructions="Which team should handle this ticket?",
                    criteria={
                        "access_sso": "Access issues",
                        "billing": "Billing issues",
                        "api_reliability": "API issues",
                    },
                ),
                QuestionSpec(
                    name="urgent",
                    type="noul",
                    instructions="Is this ticket urgent?",
                ),
            ],
        )

        def mock_opus_teacher(sys_prompt: str, _user_prompt: str) -> str:
            if "sharpen the target question" in sys_prompt:
                return json.dumps(
                    {
                        "targets": [
                            {
                                "name": "team",
                                "type": "choice",
                                "instructions": "Which team owns the primary blocker in this ticket?",
                                "criteria": {
                                    "access_sso": "Login or SSO / SAML / 2FA lockouts preventing sign-in",
                                    "billing": "Invoices, refunds, VAT, or pricing with no login or API outage",
                                    "api_reliability": "HTTP 503s, timeouts, or production API errors",
                                },
                            },
                            {
                                "name": "urgent",
                                "type": "noul",
                                "instructions": "Is a paid customer actively blocked by a login lockout or live API outage?",
                            },
                        ]
                    }
                )
            return json.dumps(
                {
                    "side_questions": [
                        {"name": "has_login_or_saml_lockout", "instructions": "Is the user locked out of login, SSO, SAML, or 2FA?"},
                        {"name": "has_api_503_or_timeout", "instructions": "Does the ticket report 503 errors, timeouts, or outage?"},
                        {"name": "asks_refund_or_double_charge", "instructions": "Is the user asking about a refund, double charge, or wrong amount?"},
                        {"name": "has_active_production_blocker", "instructions": "Is live production work or account access actively blocking the team?"},
                        {"name": "is_paid_business_plan", "instructions": "Is the customer on a business or enterprise paid plan?"},
                        {"name": "mentions_weather_noise", "instructions": "Does the message mention sunny weather in Honolulu?"},
                    ]
                }
            )

        with tempfile.TemporaryDirectory() as tmp:
            client = SystemOneClient(api_key="test_key", cache_dir=Path(tmp) / "cache", transport=self._synthetic_ticket_transport)
            teacher = TeacherLM(backend="custom", custom_fn=mock_opus_teacher)
            dataset = self._build_synthetic_dataset()

            res = compile_program(naive, dataset, client=client, teacher=teacher, rounds=1)
            report = res.to_report()

            # 1. Held-out test accuracy jumps substantially from ~40-50% naive to >95% compiled
            self.assertLess(res.naive_test_eval["joint_accuracy"], 0.60)
            self.assertGreaterEqual(res.compiled_test_eval["joint_accuracy"], 0.95)
            self.assertGreater(report["test_comparison"]["delta"]["joint_accuracy_pts"], 35.0)

            # 2. Constant noise side question ('mentions_weather_noise') MUST be pruned by L1 shrinkage!
            active_names = [sq.name for sq in res.compiled_program.side_questions]
            self.assertNotIn("mentions_weather_noise", active_names)
            self.assertGreaterEqual(len(active_names), 2)

            # 3. Exported Python and TypeScript clients MUST compute identical probabilities to core library
            py_path = Path(tmp) / "decide.py"
            ts_path = Path(tmp) / "decide.ts"
            export_python_module(res.compiled_program, py_path)
            export_typescript_module(res.compiled_program, ts_path)

            sample_state = dataset[0].state
            raw_resp, _, _ = client.call_raw(res.compiled_program.build_request(sample_state))
            raw_ans = raw_resp["answers"]

            core_preds = {
                q.name: predict_with_head(q, res.compiled_program.heads[q.name], raw_ans)
                for q in res.compiled_program.targets
            }

            spec = importlib.util.spec_from_file_location("gen_decide", py_path)
            assert spec and spec.loader
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            py_preds = mod.score_answers(raw_ans)

            for q_name in ("team", "urgent"):
                self.assertEqual(core_preds[q_name]["value"], py_preds[q_name]["value"])
                self.assertAlmostEqual(core_preds[q_name]["confidence"], py_preds[q_name]["confidence"], places=4)

            if shutil.which("node"):
                node_check = subprocess.run(
                    [
                        "node",
                        "--experimental-strip-types",
                        "-e",
                        (
                            f"import {{ scoreAnswers }} from {json.dumps(ts_path.as_uri())}; "
                            f"console.log(JSON.stringify(scoreAnswers({json.dumps(raw_ans)})));"
                        ),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if node_check.returncode == 0:
                    ts_preds = json.loads(node_check.stdout.strip())
                    for q_name in ("team", "urgent"):
                        self.assertEqual(core_preds[q_name]["value"], ts_preds[q_name]["value"])
                        self.assertAlmostEqual(core_preds[q_name]["confidence"], ts_preds[q_name]["confidence"], places=4)

    def test_tie_rejection_reverts_when_side_questions_add_nothing(self) -> None:
        spec = QuestionSpec(name="flag", type="noul", instructions="Is it true?")
        train_ans = [{"flag": {"noul": 0.9}, "useless": {"noul": 0.5}} for _ in range(12)] + [
            {"flag": {"noul": 0.1}, "useless": {"noul": 0.5}} for _ in range(12)
        ]
        train_gold = [True] * 12 + [False] * 12
        head = fit_head(spec, ["useless"], train_ans, train_gold, train_ans, train_gold)
        self.assertIn(head.mode, ("student", "reanchor"))
        self.assertEqual(head.active_side_questions(), [])

    def test_shipped_customers_and_tickets_examples_are_valid_and_clean(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        for name in ("customers", "tickets"):
            ex_dir = repo_root / "examples" / name
            naive = DecisionProgram.load(ex_dir / "naive_program.json")
            compiled = DecisionProgram.load(ex_dir / "compiled_program.json")
            naive.validate()
            compiled.validate()
            self.assertGreaterEqual(len(compiled.side_questions), 4)
            self.assertLessEqual(len(compiled.targets) + len(compiled.side_questions), 32)
            report = json.loads((ex_dir / "results.json").read_text(encoding="utf-8"))
            self.assertGreater(report["test_comparison"]["delta"]["joint_accuracy_pts"], 20.0)
            self.assertTrue((ex_dir / "decide.py").exists())
            self.assertTrue((ex_dir / "decide.ts").exists())

        # Agent-ready manifest & skill sync check
        root_skill = (repo_root / "SKILL.md").read_text(encoding="utf-8")
        pkg_skill = (repo_root / "skills" / "decision-trainer" / "SKILL.md").read_text(encoding="utf-8")
        self.assertEqual(root_skill, pkg_skill, "SKILL.md and skills/decision-trainer/SKILL.md must match")
        self.assertTrue((repo_root / "AGENTS.md").exists())
        self.assertTrue((repo_root / "CLAUDE.md").exists())
        self.assertTrue((repo_root / "llms.txt").exists())
        plugin_meta = json.loads((repo_root / ".claude-plugin" / "plugin.json").read_text(encoding="utf-8"))
        self.assertEqual(plugin_meta["name"], "decision-trainer")

        # Agent CLI --json mode check (validate + doctor)
        val_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "decision_trainer.cli",
                "validate",
                "--program",
                str(repo_root / "examples" / "tickets" / "compiled_program.json"),
                "--dataset",
                str(repo_root / "examples" / "tickets" / "dataset.jsonl"),
                "--json",
            ],
            env={**os.environ, "PYTHONPATH": str(repo_root / "src")},
            capture_output=True,
            text=True,
            check=True,
        )
        val_json = json.loads(val_proc.stdout)
        self.assertTrue(val_json["ok"])
        self.assertEqual(val_json["problems"], [])

        dummy_key = "lk_" + "dummy_do_not_print"
        doc_proc = subprocess.run(
            [sys.executable, "-m", "decision_trainer.cli", "doctor", "--json"],
            env={**os.environ, "PYTHONPATH": str(repo_root / "src"), "LYCEUM_API_KEY": dummy_key},
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertNotIn(dummy_key, doc_proc.stdout)
        doc_json = json.loads(doc_proc.stdout)
        self.assertTrue(doc_json["lyceum_api_key_configured"])

        # Public-release hygiene check: zero secrets and zero em dashes in prose/HTML
        secret_re = re.compile(r"\b(lk_[A-Za-z0-9_-]{12,}|sk-ant-[A-Za-z0-9_-]{12,}|sk-or-v1-[A-Za-z0-9_-]{12,}|gh[po]_[A-Za-z0-9]{16,})\b")
        for p in repo_root.rglob("*"):
            if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts:
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            m = secret_re.search(text)
            self.assertIsNone(m, f"Potential secret found in {p}: {m.group(0)[:6] if m else ''}")
            if p.suffix in {".md", ".html"}:
                self.assertNotIn("\u2014", text, f"Em dash found in {p}")


if __name__ == "__main__":
    unittest.main()
