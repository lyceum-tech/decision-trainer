"""End-to-end GEPA + SideQuestions + ReAnchor text-level compiler for System One decision models."""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

from .fit import _composite_val_score, evaluate_predictions, fit_head
from .schema import MAX_SYSTEMONE_QUESTIONS, DatasetExample, DecisionProgram, LinearHead
from .systemone import SystemOneClient
from .teacher import TeacherLM


def _program_val_objective(eval_report: dict[str, Any]) -> float:
    return (
        0.45 * eval_report["joint_accuracy"]
        + 0.30 * eval_report["mean_accuracy"]
        + 0.25 * eval_report["mean_macro_f1"]
        - 0.10 * eval_report["mean_brier"]
    )


def collect_failure_records(
    examples: list[DatasetExample],
    eval_report: dict[str, Any],
    raw_answers: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Collect structured failure summaries across targets for Opus 5.5 reflection."""
    failed_indices: dict[int, dict[str, Any]] = {}
    for t_name, t_metrics in eval_report["targets"].items():
        for err in t_metrics["errors"]:
            idx = err["index"]
            entry = failed_indices.setdefault(
                idx,
                {
                    "id": examples[idx].id,
                    "state": examples[idx].state,
                    "rationale": examples[idx].rationale,
                    "misses": {},
                },
            )
            entry["misses"][t_name] = {
                "expected": err["expected"],
                "predicted": err["predicted"],
                "confidence": err["confidence"],
                "raw_answer": raw_answers[idx].get(t_name),
            }
    return list(failed_indices.values())


def fit_program_heads(
    program: DecisionProgram,
    client: SystemOneClient,
    train_set: list[DatasetExample],
    val_set: list[DatasetExample],
    prune: bool = True,
) -> tuple[DecisionProgram, dict[str, Any]]:
    """Query `/v1/systemone` on train + val, fit sparse L1 + ReAnchor heads, and prune zero-weight questions."""
    working = copy.deepcopy(program)
    train_states = [ex.state for ex in train_set]
    val_states = [ex.state for ex in val_set]

    train_raw, train_tel = client.run_program_batch(working, train_states, include_all_sides=True)
    val_raw, val_tel = client.run_program_batch(working, val_states, include_all_sides=True)

    side_names = [sq.name for sq in working.side_questions]
    heads: dict[str, LinearHead] = {}
    for spec in working.targets:
        t_gold = [ex.expected[spec.name] for ex in train_set]
        v_gold = [ex.expected[spec.name] for ex in val_set]
        heads[spec.name] = fit_head(spec, side_names, train_raw, t_gold, val_raw, v_gold)

    working.heads = heads
    pruned = working.prune_unused_side_questions() if prune else []

    train_eval = evaluate_predictions(working.targets, working.heads, train_raw, [ex.expected for ex in train_set])
    val_eval = evaluate_predictions(working.targets, working.heads, val_raw, [ex.expected for ex in val_set])

    return working, {
        "train": train_eval,
        "val": val_eval,
        "val_objective": round(_program_val_objective(val_eval), 5),
        "pruned_side_questions": pruned,
        "active_side_questions": [sq.name for sq in working.side_questions],
        "train_telemetry": train_tel.summary(working.model),
        "val_telemetry": val_tel.summary(working.model),
        "train_failures": collect_failure_records(train_set, train_eval, train_raw),
    }


@dataclass
class CompileResult:
    naive_program: DecisionProgram
    compiled_program: DecisionProgram
    history: list[dict[str, Any]]
    naive_test_eval: dict[str, Any]
    compiled_test_eval: dict[str, Any]
    naive_test_telemetry: dict[str, Any]
    compiled_test_telemetry: dict[str, Any]

    def to_report(self) -> dict[str, Any]:
        return {
            "program_name": self.compiled_program.name,
            "model": self.compiled_program.model,
            "api_base": self.compiled_program.api_base,
            "naive_questions_count": len(self.naive_program.targets),
            "compiled_questions_count": len(self.compiled_program.targets) + len(self.compiled_program.side_questions),
            "active_side_questions": [sq.to_dict() for sq in self.compiled_program.side_questions],
            "history": self.history,
            "test_comparison": {
                "naive": {
                    "metrics": {k: v for k, v in self.naive_test_eval.items() if k != "targets"},
                    "per_target": {
                        k: {mk: mv for mk, mv in tv.items() if mk != "errors"}
                        for k, tv in self.naive_test_eval["targets"].items()
                    },
                    "telemetry": self.naive_test_telemetry,
                },
                "compiled": {
                    "metrics": {k: v for k, v in self.compiled_test_eval.items() if k != "targets"},
                    "per_target": {
                        k: {mk: mv for mk, mv in tv.items() if mk != "errors"}
                        for k, tv in self.compiled_test_eval["targets"].items()
                    },
                    "telemetry": self.compiled_test_telemetry,
                },
                "delta": {
                    "joint_accuracy_pts": round(
                        100.0 * (self.compiled_test_eval["joint_accuracy"] - self.naive_test_eval["joint_accuracy"]),
                        2,
                    ),
                    "mean_accuracy_pts": round(
                        100.0 * (self.compiled_test_eval["mean_accuracy"] - self.naive_test_eval["mean_accuracy"]),
                        2,
                    ),
                    "mean_macro_f1_pts": round(
                        100.0 * (self.compiled_test_eval["mean_macro_f1"] - self.naive_test_eval["mean_macro_f1"]),
                        2,
                    ),
                    "mean_ece_change": round(
                        self.compiled_test_eval["mean_ece"] - self.naive_test_eval["mean_ece"],
                        4,
                    ),
                    "mean_brier_change": round(
                        self.compiled_test_eval["mean_brier"] - self.naive_test_eval["mean_brier"],
                        4,
                    ),
                },
            },
        }


def compile_program(
    naive_program: DecisionProgram,
    dataset: list[DatasetExample],
    client: SystemOneClient,
    teacher: TeacherLM | None = None,
    rounds: int = 2,
    max_side_questions_per_round: int = 6,
    sharpen_criteria: bool = True,
) -> CompileResult:
    """Run the 4-stage text-level decision compiler with strict held-out validation gating."""
    train_set = [ex for ex in dataset if ex.split == "train"]
    val_set = [ex for ex in dataset if ex.split == "val"]
    test_set = [ex for ex in dataset if ex.split == "test"]
    if not train_set or not val_set:
        raise ValueError("Dataset must include non-empty 'train' and 'val' splits.")
    if not test_set:
        test_set = val_set

    history: list[dict[str, Any]] = []

    # Stage 1: Naive student baseline (unmodified prompts, raw student probabilities)
    baseline = copy.deepcopy(naive_program)
    baseline.side_questions = []
    baseline.heads = {
        q.name: LinearHead(target=q.name, question_type=q.type, mode="student", classes=q.labels())
        for q in baseline.targets
    }
    base_train_raw, _ = client.run_program_batch(baseline, [ex.state for ex in train_set])
    base_val_raw, _ = client.run_program_batch(baseline, [ex.state for ex in val_set])
    base_train_eval = evaluate_predictions(baseline.targets, baseline.heads, base_train_raw, [ex.expected for ex in train_set])
    base_val_eval = evaluate_predictions(baseline.targets, baseline.heads, base_val_raw, [ex.expected for ex in val_set])
    best_program = copy.deepcopy(baseline)
    best_val_obj = _program_val_objective(base_val_eval)
    current_failures = collect_failure_records(train_set, base_train_eval, base_train_raw)

    history.append(
        {
            "stage": "1_naive_baseline",
            "accepted": True,
            "val_joint_accuracy": base_val_eval["joint_accuracy"],
            "val_mean_accuracy": base_val_eval["mean_accuracy"],
            "val_mean_f1": base_val_eval["mean_macro_f1"],
            "val_ece": base_val_eval["mean_ece"],
            "val_objective": round(best_val_obj, 5),
            "active_questions": len(best_program.targets),
        }
    )

    # Check ReAnchor alone before calling teacher
    reanchored, re_info = fit_program_heads(best_program, client, train_set, val_set, prune=True)
    if re_info["val_objective"] > best_val_obj + 1e-4:
        best_program = reanchored
        best_val_obj = re_info["val_objective"]
        current_failures = re_info["train_failures"]
        history.append(
            {
                "stage": "1b_reanchor_only",
                "accepted": True,
                "val_joint_accuracy": re_info["val"]["joint_accuracy"],
                "val_mean_accuracy": re_info["val"]["mean_accuracy"],
                "val_mean_f1": re_info["val"]["mean_macro_f1"],
                "val_ece": re_info["val"]["mean_ece"],
                "val_objective": best_val_obj,
                "active_questions": len(best_program.targets),
            }
        )

    # Stage 2: Bounded criteria & instruction sharpening via Opus 5.5 teacher
    if teacher is not None and sharpen_criteria and current_failures:
        cand_targets = teacher.propose_criteria_edits(best_program, current_failures)
        cand_prog = copy.deepcopy(best_program)
        cand_prog.targets = cand_targets
        fitted_cand, cand_info = fit_program_heads(cand_prog, client, train_set, val_set, prune=True)
        accepted = cand_info["val_objective"] > best_val_obj + 1e-4
        history.append(
            {
                "stage": "2_criteria_sharpening",
                "accepted": accepted,
                "val_joint_accuracy": cand_info["val"]["joint_accuracy"],
                "val_mean_accuracy": cand_info["val"]["mean_accuracy"],
                "val_mean_f1": cand_info["val"]["mean_macro_f1"],
                "val_ece": cand_info["val"]["mean_ece"],
                "val_objective": cand_info["val_objective"],
                "active_questions": len(fitted_cand.targets) + len(fitted_cand.side_questions),
            }
        )
        if accepted:
            best_program = fitted_cand
            best_val_obj = cand_info["val_objective"]
            current_failures = cand_info["train_failures"]

    # Stage 3: Iterative GEPA + SideQuestions + L1 pruning rounds
    if teacher is not None:
        for r_idx in range(1, rounds + 1):
            if not current_failures:
                break
            budget_left = MAX_SYSTEMONE_QUESTIONS - len(best_program.targets) - len(best_program.side_questions)
            if budget_left <= 0:
                break
            new_sides = teacher.propose_side_questions(
                best_program,
                current_failures,
                max_new=min(max_side_questions_per_round, budget_left),
            )
            if not new_sides:
                break
            cand_prog = copy.deepcopy(best_program)
            cand_prog.side_questions = list(best_program.side_questions) + new_sides
            fitted_cand, cand_info = fit_program_heads(cand_prog, client, train_set, val_set, prune=True)
            accepted = cand_info["val_objective"] > best_val_obj + 1e-4
            history.append(
                {
                    "stage": f"3_side_questions_round_{r_idx}",
                    "proposed_count": len(new_sides),
                    "kept_side_questions": cand_info["active_side_questions"],
                    "pruned_side_questions": cand_info["pruned_side_questions"],
                    "accepted": accepted,
                    "val_joint_accuracy": cand_info["val"]["joint_accuracy"],
                    "val_mean_accuracy": cand_info["val"]["mean_accuracy"],
                    "val_mean_f1": cand_info["val"]["mean_macro_f1"],
                    "val_ece": cand_info["val"]["mean_ece"],
                    "val_objective": cand_info["val_objective"],
                    "active_questions": len(fitted_cand.targets) + len(fitted_cand.side_questions),
                }
            )
            if accepted:
                best_program = fitted_cand
                best_val_obj = cand_info["val_objective"]
                current_failures = cand_info["train_failures"]
    elif naive_program.side_questions:
        # Pre-supplied side questions: fit and prune directly
        fitted_pre, pre_info = fit_program_heads(naive_program, client, train_set, val_set, prune=True)
        if pre_info["val_objective"] > best_val_obj + 1e-4:
            best_program = fitted_pre
            best_val_obj = pre_info["val_objective"]
        history.append(
            {
                "stage": "3_fit_supplied_side_questions",
                "kept_side_questions": pre_info["active_side_questions"],
                "pruned_side_questions": pre_info["pruned_side_questions"],
                "accepted": pre_info["val_objective"] >= best_val_obj - 1e-9,
                "val_joint_accuracy": pre_info["val"]["joint_accuracy"],
                "val_mean_accuracy": pre_info["val"]["mean_accuracy"],
                "val_mean_f1": pre_info["val"]["mean_macro_f1"],
                "val_ece": pre_info["val"]["mean_ece"],
                "val_objective": pre_info["val_objective"],
            }
        )

    best_program.metadata["compiled_by"] = "decision-trainer/0.1.0"
    if teacher is not None:
        best_program.metadata["teacher"] = f"{teacher.backend}:{teacher.model}"

    # Stage 4: Single untouched held-out test evaluation
    test_states = [ex.state for ex in test_set]
    test_expected = [ex.expected for ex in test_set]

    naive_test_raw, naive_tel = client.run_program_batch(baseline, test_states)
    naive_test_eval = evaluate_predictions(baseline.targets, baseline.heads, naive_test_raw, test_expected)

    comp_test_raw, comp_tel = client.run_program_batch(best_program, test_states)
    comp_test_eval = evaluate_predictions(best_program.targets, best_program.heads, comp_test_raw, test_expected)

    return CompileResult(
        naive_program=baseline,
        compiled_program=best_program,
        history=history,
        naive_test_eval=naive_test_eval,
        compiled_test_eval=comp_test_eval,
        naive_test_telemetry=naive_tel.summary(baseline.model),
        compiled_test_telemetry=comp_tel.summary(best_program.model),
    )
