"""Command-line interface for decision-trainer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

from .compiler import collect_failure_records, compile_program, fit_program_heads
from .exporters import export_python_module, export_typescript_module
from .fit import evaluate_predictions, predict_with_head
from .schema import DecisionProgram, LinearHead, load_dataset
from .systemone import SystemOneClient, resolve_api_key
from .teacher import TeacherLM


def _print_scorecard(title: str, report: dict[str, Any], telemetry: dict[str, Any] | None = None) -> None:
    print(f"\n=== {title} (n={report['n']}) ===")
    print(
        f"  Joint pass rate : {report['joint_accuracy'] * 100:6.2f}%  |  "
        f"Mean accuracy : {report['mean_accuracy'] * 100:6.2f}%  |  "
        f"Macro F1 : {report['mean_macro_f1'] * 100:6.2f}%"
    )
    print(f"  Mean Brier      : {report['mean_brier']:6.4f}   |  Mean ECE      : {report['mean_ece']:6.4f}")
    for t_name, tm in report["targets"].items():
        print(
            f"    - {t_name:<18} acc={tm['accuracy'] * 100:6.2f}%  f1={tm['macro_f1'] * 100:6.2f}%  "
            f"brier={tm['brier']:.4f}  ece={tm['ece']:.4f}  ({tm['correct']}/{tm['n']})"
        )
    if telemetry:
        print(
            f"  Latency p50/p95 : {telemetry['p50_latency_ms']} / {telemetry['p95_latency_ms']} ms  |  "
            f"Avg input : {telemetry['avg_input_tokens']} tok  |  "
            f"Cost / 10k : ${telemetry['est_cost_per_10k_usd']:.4f} (output $0)"
        )


def _make_client(args: argparse.Namespace, program: DecisionProgram) -> SystemOneClient:
    key = resolve_api_key(getattr(args, "api_key", None), getattr(args, "api_key_file", None))
    api_base = getattr(args, "api_base", None) or program.api_base
    if getattr(args, "model", None):
        program.model = args.model
    return SystemOneClient(
        api_key=key,
        api_base=api_base,
        cache_dir=getattr(args, "cache_dir", ".decision_cache"),
        max_workers=getattr(args, "workers", 8),
    )


def cmd_evaluate(args: argparse.Namespace) -> int:
    program = DecisionProgram.load(args.program)
    dataset = load_dataset(args.dataset)
    subset = [ex for ex in dataset if args.split == "all" or ex.split == args.split]
    if not subset:
        print(f"No examples found for split='{args.split}'.", file=sys.stderr)
        return 1

    heads = program.heads or {
        q.name: LinearHead(target=q.name, question_type=q.type, mode="student", classes=q.labels())
        for q in program.targets
    }
    client = _make_client(args, program)
    raw_answers, tel = client.run_program_batch(program, [ex.state for ex in subset])
    eval_rep = evaluate_predictions(program.targets, heads, raw_answers, [ex.expected for ex in subset])
    tel_sum = tel.summary(program.model)

    _print_scorecard(f"{program.name} [{args.split}]", eval_rep, tel_sum)

    if args.failures_out:
        failures = collect_failure_records(subset, eval_rep, raw_answers)
        Path(args.failures_out).write_text(json.dumps(failures, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  Wrote {len(failures)} failure records to {args.failures_out}")

    if args.json_out:
        out_payload = {"evaluation": eval_rep, "telemetry": tel_sum}
        Path(args.json_out).write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    """Fit L1 weights + ReAnchor thresholds on train/val without calling an external teacher API.

    Ideal when Claude Code (Opus 5.5) edits candidate `side_questions` / `criteria` directly via SKILL.md.
    """
    program = DecisionProgram.load(args.program)
    dataset = load_dataset(args.dataset)
    train_set = [ex for ex in dataset if ex.split == "train"]
    val_set = [ex for ex in dataset if ex.split == "val"]
    test_set = [ex for ex in dataset if ex.split == "test"]
    client = _make_client(args, program)

    fitted, info = fit_program_heads(program, client, train_set, val_set, prune=not args.no_prune)
    _print_scorecard(f"{fitted.name} [val]", info["val"], info["val_telemetry"])
    print(f"  Active side questions ({len(fitted.side_questions)}): {[sq.name for sq in fitted.side_questions]}")
    if info["pruned_side_questions"]:
        print(f"  Pruned zero-weight questions ({len(info['pruned_side_questions'])}): {info['pruned_side_questions']}")

    if args.output:
        fitted.save(args.output)
        print(f"  Saved fitted program to {args.output}")

    if args.eval_test and test_set:
        test_raw, test_tel = client.run_program_batch(fitted, [ex.state for ex in test_set])
        test_eval = evaluate_predictions(fitted.targets, fitted.heads, test_raw, [ex.expected for ex in test_set])
        _print_scorecard(f"{fitted.name} [held-out test]", test_eval, test_tel.summary(fitted.model))

    if args.failures_out:
        Path(args.failures_out).write_text(
            json.dumps(info["train_failures"], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    program = DecisionProgram.load(args.program)
    dataset = load_dataset(args.dataset)
    client = _make_client(args, program)
    teacher = None if args.teacher == "none" else TeacherLM(backend=args.teacher, model=args.teacher_model)

    result = compile_program(
        naive_program=program,
        dataset=dataset,
        client=client,
        teacher=teacher,
        rounds=args.rounds,
        max_side_questions_per_round=args.max_side_questions,
        sharpen_criteria=not args.no_sharpen,
    )

    _print_scorecard("Naive 1-pass baseline [held-out test]", result.naive_test_eval, result.naive_test_telemetry)
    _print_scorecard("Trained text-level program [held-out test]", result.compiled_test_eval, result.compiled_test_telemetry)

    rep = result.to_report()
    d = rep["test_comparison"]["delta"]
    print(
        f"\n  Delta on held-out test: joint {d['joint_accuracy_pts']:+.2f} pts | "
        f"mean acc {d['mean_accuracy_pts']:+.2f} pts | F1 {d['mean_macro_f1_pts']:+.2f} pts | "
        f"ECE {d['mean_ece_change']:+.4f} | active questions: {rep['compiled_questions_count']}/32"
    )

    if args.output:
        result.compiled_program.save(args.output)
        print(f"  Saved compiled program -> {args.output}")
    if args.report_out:
        Path(args.report_out).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"  Saved benchmark report -> {args.report_out}")
    if args.export_dir:
        edir = Path(args.export_dir)
        edir.mkdir(parents=True, exist_ok=True)
        export_python_module(result.compiled_program, edir / "decide.py")
        export_typescript_module(result.compiled_program, edir / "decide.ts")
        print(f"  Exported standalone clients -> {edir / 'decide.py'} and {edir / 'decide.ts'}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    program = DecisionProgram.load(args.program)
    if args.out_py:
        export_python_module(program, args.out_py)
        print(f"Wrote {args.out_py}")
    if args.out_ts:
        export_typescript_module(program, args.out_ts)
        print(f"Wrote {args.out_ts}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    program = DecisionProgram.load(args.program)
    client = _make_client(args, program)
    raw_state = args.state
    try:
        state_val = json.loads(raw_state)
    except Exception:
        state_val = raw_state
    resp, dt_ms, cached = client.call_raw(program.build_request(state_val))
    raw_ans = resp.get("answers") or {}
    decisions = {
        spec.name: predict_with_head(spec, program.heads.get(spec.name), raw_ans) for spec in program.targets
    }
    print(
        json.dumps(
            {
                "model": program.model,
                "decisions": decisions,
                "side_answers": {sq.name: raw_ans.get(sq.name) for sq in program.side_questions},
                "usage": resp.get("usage"),
                "latency_ms": round(dt_ms, 1),
                "cached": cached,
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="decision-trainer",
        description="Train System One decision models (Clef, Clef Flash) on the text level using Opus 5.5 + SideQuestions + L1 probability weighting.",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--api-key", help="System One Bearer API key (defaults to LYCEUM_API_KEY)")
    common.add_argument("--api-key-file", help="Path to file containing System One Bearer API key")
    common.add_argument("--api-base", help="Override System One endpoint URL")
    common.add_argument("--model", help="Override decision model ID (e.g. cloudflare/clef-flash or cloudflare/clef)")
    common.add_argument("--cache-dir", default=".decision_cache", help="Disk cache directory for System One responses")
    common.add_argument("--workers", type=int, default=8, help="Concurrent HTTP workers")

    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", parents=[common], help="Evaluate a program JSON against a JSONL dataset")
    p_eval.add_argument("--program", required=True)
    p_eval.add_argument("--dataset", required=True)
    p_eval.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    p_eval.add_argument("--failures-out", help="Write misclassified examples + raw scores to JSON for reflection")
    p_eval.add_argument("--json-out", help="Write full evaluation metrics + telemetry to JSON")
    p_eval.set_defaults(func=cmd_evaluate)

    p_fit = sub.add_parser("fit", parents=[common], help="Fit L1 weights + ReAnchor thresholds and prune zero-weight side questions")
    p_fit.add_argument("--program", required=True)
    p_fit.add_argument("--dataset", required=True)
    p_fit.add_argument("--output", help="Path to write fitted/pruned program JSON")
    p_fit.add_argument("--failures-out", help="Write remaining training failures to JSON")
    p_fit.add_argument("--no-prune", action="store_true", help="Keep zero-weight side questions in output JSON")
    p_fit.add_argument("--eval-test", action="store_true", help="Also print held-out test scorecard")
    p_fit.set_defaults(func=cmd_fit)

    p_train = sub.add_parser("train", parents=[common], help="Run end-to-end Opus 5.5 text-level compilation")
    p_train.add_argument("--program", required=True)
    p_train.add_argument("--dataset", required=True)
    p_train.add_argument("--output", required=True, help="Output compiled program JSON path")
    p_train.add_argument("--report-out", help="Output benchmark comparison JSON path")
    p_train.add_argument("--export-dir", help="Directory to write standalone decide.py and decide.ts")
    p_train.add_argument("--teacher", default="auto", choices=["auto", "claude-code", "anthropic", "openrouter", "lyceum", "none"])
    p_train.add_argument("--teacher-model", help="Override teacher model ID")
    p_train.add_argument("--rounds", type=int, default=2, help="Number of GEPA side-question propose-and-fit rounds")
    p_train.add_argument("--max-side-questions", type=int, default=6, help="Max new side questions proposed per round")
    p_train.add_argument("--no-sharpen", action="store_true", help="Skip criteria sharpening stage")
    p_train.set_defaults(func=cmd_train)

    p_exp = sub.add_parser("export", help="Export compiled program JSON to zero-dependency Python / TypeScript modules")
    p_exp.add_argument("--program", required=True)
    p_exp.add_argument("--out-py", help="Output Python module path (e.g. decide.py)")
    p_exp.add_argument("--out-ts", help="Output TypeScript module path (e.g. decide.ts)")
    p_exp.set_defaults(func=cmd_export)

    p_pred = sub.add_parser("predict", parents=[common], help="Run a single prediction with a compiled program")
    p_pred.add_argument("--program", required=True)
    p_pred.add_argument("--state", required=True, help="Input text or JSON string")
    p_pred.set_defaults(func=cmd_predict)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
