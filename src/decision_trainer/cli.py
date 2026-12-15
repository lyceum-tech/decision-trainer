"""Command-line interface for decision-trainer (human and --json agent modes)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import sys
from typing import Any

from .compiler import collect_failure_records, compile_program, fit_program_heads
from .exporters import export_python_module, export_typescript_module
from .fit import evaluate_predictions, predict_with_head
from .schema import (
    MAX_SYSTEMONE_BYTES as MAX_WIRE_BYTES,
    MAX_SYSTEMONE_QUESTIONS as MAX_QUESTIONS,
    DecisionProgram,
    LinearHead,
    load_dataset,
)
from .systemone import SystemOneClient, resolve_api_key
from .teacher import TeacherLM

DEFAULT_SYSTEMONE_URL = "https://api.lyceum.technology/v1/systemone"


def _emit_json(payload: dict[str, Any]) -> None:
    print(json.dumps(payload, indent=2, ensure_ascii=False))


def _print_scorecard(
    title: str,
    report: dict[str, Any],
    telemetry: dict[str, Any] | None = None,
    stream: Any = None,
) -> None:
    out = stream or sys.stdout
    print(f"\n=== {title} (n={report['n']}) ===", file=out)
    print(
        f"  Joint pass rate : {report['joint_accuracy'] * 100:6.2f}%  |  "
        f"Mean accuracy : {report['mean_accuracy'] * 100:6.2f}%  |  "
        f"Macro F1 : {report['mean_macro_f1'] * 100:6.2f}%",
        file=out,
    )
    print(f"  Mean Brier      : {report['mean_brier']:6.4f}   |  Mean ECE      : {report['mean_ece']:6.4f}", file=out)
    for t_name, tm in report["targets"].items():
        print(
            f"    - {t_name:<18} acc={tm['accuracy'] * 100:6.2f}%  f1={tm['macro_f1'] * 100:6.2f}%  "
            f"brier={tm['brier']:.4f}  ece={tm['ece']:.4f}  ({tm['correct']}/{tm['n']})",
            file=out,
        )
    if telemetry:
        print(
            f"  Latency p50/p95 : {telemetry['p50_latency_ms']} / {telemetry['p95_latency_ms']} ms  |  "
            f"Avg input : {telemetry['avg_input_tokens']} tok  |  "
            f"Cost / 10k : ${telemetry['est_cost_per_10k_usd']:.4f} (output $0)",
            file=out,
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


def cmd_doctor(args: argparse.Namespace) -> int:
    """Zero-leak environment and connectivity check for humans and coding agents."""
    api_base = getattr(args, "api_base", None) or os.environ.get("LYCEUM_SYSTEMONE_URL") or DEFAULT_SYSTEMONE_URL
    model = getattr(args, "model", None) or "cloudflare/clef-flash"
    has_key = False
    resolved_key: str | None = None
    try:
        resolved_key = resolve_api_key(getattr(args, "api_key", None), getattr(args, "api_key_file", None))
        has_key = bool(resolved_key)
    except Exception:
        has_key = False

    teachers = {
        "claude_code_cli": bool(shutil.which("claude")),
        "anthropic_api_key": bool(os.environ.get("ANTHROPIC_API_KEY")),
        "openrouter_api_key": bool(os.environ.get("OPENROUTER_API_KEY")),
    }
    report: dict[str, Any] = {
        "ok": has_key,
        "python": platform.python_version(),
        "api_base": api_base,
        "default_model": model,
        "lyceum_api_key_configured": has_key,
        "teacher_backends": teachers,
        "any_teacher_available": any(teachers.values()) or has_key,
    }
    if not has_key:
        report["hint"] = "Export LYCEUM_API_KEY='lk_...' from https://dashboard.lyceum.technology"

    if args.ping:
        if not resolved_key:
            report["ok"] = False
            report["ping"] = {"ok": False, "error": "LYCEUM_API_KEY is not set"}
        else:
            client = SystemOneClient(api_key=resolved_key, api_base=api_base, cache_dir=None, max_workers=1)
            probe = {
                "model": model,
                "state": "Health check",
                "questions": {"ready": {"type": "noul", "instructions": "Does the text say Health check?"}},
            }
            try:
                resp, latency_ms, _ = client.call_raw(probe)
                report["ping"] = {
                    "ok": True,
                    "model": resp.get("model", model),
                    "latency_ms": round(latency_ms, 1),
                    "input_tokens": (resp.get("usage") or {}).get("input_tokens", 0),
                }
            except Exception as exc:
                msg = str(exc)
                hint = None
                if "404" in msg or "unsupported_model" in msg:
                    hint = (
                        "Turn off 'Lyceum GPUs only' in dashboard.lyceum.technology or use an organisation key "
                        "without that routing filter."
                    )
                report["ok"] = False
                report["ping"] = {"ok": False, "error": msg, **({"hint": hint} if hint else {})}

    if args.json:
        _emit_json(report)
    else:
        print(f"python                    : {report['python']}")
        print(f"api_base                  : {report['api_base']}")
        print(f"lyceum_api_key_configured : {report['lyceum_api_key_configured']}")
        print(f"teacher_backends          : {report['teacher_backends']}")
        if "ping" in report:
            print(f"ping                      : {report['ping']}")
        if "hint" in report:
            print(f"hint                      : {report['hint']}")
    return 0 if report["ok"] else 3


def cmd_validate(args: argparse.Namespace) -> int:
    """Offline schema and dataset check (zero API calls) for fast agent preflight."""
    problems: list[str] = []
    summary: dict[str, Any] = {"ok": True, "program": args.program}
    try:
        program = DecisionProgram.load(args.program)
        program.validate()
        summary["program_name"] = program.name
        summary["model"] = program.model
        summary["targets"] = [t.name for t in program.targets]
        summary["side_questions_count"] = len(program.side_questions)
        summary["total_questions"] = len(program.targets) + len(program.side_questions)
        summary["max_questions_limit"] = MAX_QUESTIONS
    except Exception as exc:
        problems.append(f"program: {exc}")
        program = None

    if args.dataset:
        summary["dataset"] = args.dataset
        try:
            dataset = load_dataset(args.dataset)
            splits = {"train": 0, "val": 0, "test": 0}
            max_bytes = 0
            for ex in dataset:
                splits[ex.split] = splits.get(ex.split, 0) + 1
                if program is not None:
                    for t in program.targets:
                        if t.name not in ex.expected:
                            problems.append(f"example '{ex.id}': missing expected label for target '{t.name}'")
                    wire = len(json.dumps(program.build_request(ex.state), ensure_ascii=False).encode("utf-8"))
                    max_bytes = max(max_bytes, wire)
                    if wire > MAX_WIRE_BYTES:
                        problems.append(f"example '{ex.id}': request is {wire} bytes (limit {MAX_WIRE_BYTES})")
            summary["rows"] = len(dataset)
            summary["splits"] = splits
            summary["max_request_bytes"] = max_bytes
            summary["max_wire_bytes_limit"] = MAX_WIRE_BYTES
            if splits.get("train", 0) == 0 or splits.get("val", 0) == 0:
                problems.append("dataset needs non-empty 'train' and 'val' splits for compilation")
        except Exception as exc:
            problems.append(f"dataset: {exc}")

    summary["ok"] = len(problems) == 0
    summary["problems"] = problems
    if args.json:
        _emit_json(summary)
    else:
        if summary["ok"]:
            print(f"OK: {args.program}" + (f" + {args.dataset} ({summary.get('rows')} rows, splits={summary.get('splits')})" if args.dataset else ""))
        else:
            for p in problems:
                print(f"ERROR: {p}", file=sys.stderr)
    return 0 if summary["ok"] else 2


def cmd_evaluate(args: argparse.Namespace) -> int:
    program = DecisionProgram.load(args.program)
    dataset = load_dataset(args.dataset)
    subset = [ex for ex in dataset if args.split == "all" or ex.split == args.split]
    if not subset:
        msg = f"No examples found for split='{args.split}'."
        if args.json:
            _emit_json({"ok": False, "error": msg})
        else:
            print(msg, file=sys.stderr)
        return 2

    heads = program.heads or {
        q.name: LinearHead(target=q.name, question_type=q.type, mode="student", classes=q.labels())
        for q in program.targets
    }
    client = _make_client(args, program)
    raw_answers, tel = client.run_program_batch(program, [ex.state for ex in subset])
    eval_rep = evaluate_predictions(program.targets, heads, raw_answers, [ex.expected for ex in subset])
    tel_sum = tel.summary(program.model)

    failures = collect_failure_records(subset, eval_rep, raw_answers) if args.failures_out else None
    if args.failures_out and failures is not None:
        Path(args.failures_out).write_text(json.dumps(failures, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    out_payload: dict[str, Any] = {
        "ok": True,
        "program": program.name,
        "model": program.model,
        "split": args.split,
        "active_questions": len(program.targets) + len(program.side_questions),
        "evaluation": eval_rep,
        "telemetry": tel_sum,
    }
    if args.failures_out and failures is not None:
        out_payload["failures_out"] = args.failures_out
        out_payload["failures_count"] = len(failures)

    if args.json_out:
        Path(args.json_out).write_text(json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.json:
        _emit_json(out_payload)
    else:
        _print_scorecard(f"{program.name} [{args.split}]", eval_rep, tel_sum)
        if args.failures_out and failures is not None:
            print(f"  Wrote {len(failures)} failure records to {args.failures_out}")
    return 0


def cmd_fit(args: argparse.Namespace) -> int:
    """Fit L1 weights + ReAnchor thresholds on train/val without calling an external teacher API."""
    program = DecisionProgram.load(args.program)
    dataset = load_dataset(args.dataset)
    train_set = [ex for ex in dataset if ex.split == "train"]
    val_set = [ex for ex in dataset if ex.split == "val"]
    test_set = [ex for ex in dataset if ex.split == "test"]
    client = _make_client(args, program)

    fitted, info = fit_program_heads(program, client, train_set, val_set, prune=not args.no_prune)

    if args.output:
        fitted.save(args.output)

    test_payload: dict[str, Any] | None = None
    if args.eval_test and test_set:
        test_raw, test_tel = client.run_program_batch(fitted, [ex.state for ex in test_set])
        test_eval = evaluate_predictions(fitted.targets, fitted.heads, test_raw, [ex.expected for ex in test_set])
        test_payload = {"evaluation": test_eval, "telemetry": test_tel.summary(fitted.model)}

    if args.failures_out:
        Path(args.failures_out).write_text(
            json.dumps(info["train_failures"], indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    if args.json:
        payload: dict[str, Any] = {
            "ok": True,
            "program": fitted.name,
            "model": fitted.model,
            "output": args.output,
            "active_questions": len(fitted.targets) + len(fitted.side_questions),
            "active_side_questions": [sq.name for sq in fitted.side_questions],
            "pruned_side_questions": info["pruned_side_questions"],
            "val_objective": info["val_objective"],
            "val": info["val"],
            "val_telemetry": info["val_telemetry"],
            "train_failures_count": len(info["train_failures"]),
        }
        if args.failures_out:
            payload["failures_out"] = args.failures_out
        if test_payload is not None:
            payload["test"] = test_payload
        _emit_json(payload)
    else:
        _print_scorecard(f"{fitted.name} [val]", info["val"], info["val_telemetry"])
        print(f"  Active side questions ({len(fitted.side_questions)}): {[sq.name for sq in fitted.side_questions]}")
        if info["pruned_side_questions"]:
            print(f"  Pruned zero-weight questions ({len(info['pruned_side_questions'])}): {info['pruned_side_questions']}")
        if args.output:
            print(f"  Saved fitted program to {args.output}")
        if test_payload is not None:
            _print_scorecard(f"{fitted.name} [held-out test]", test_payload["evaluation"], test_payload["telemetry"])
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

    rep = result.to_report()
    if args.output:
        result.compiled_program.save(args.output)
    if args.report_out:
        Path(args.report_out).write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    exported: dict[str, str] = {}
    if args.export_dir:
        edir = Path(args.export_dir)
        edir.mkdir(parents=True, exist_ok=True)
        py_out = edir / "decide.py"
        ts_out = edir / "decide.ts"
        export_python_module(result.compiled_program, py_out)
        export_typescript_module(result.compiled_program, ts_out)
        exported = {"python": str(py_out), "typescript": str(ts_out)}

    if args.json:
        _emit_json({"ok": True, "output": args.output, "report_out": args.report_out, "exported": exported, "report": rep})
    else:
        _print_scorecard("Naive 1-pass baseline [held-out test]", result.naive_test_eval, result.naive_test_telemetry)
        _print_scorecard("Trained text-level program [held-out test]", result.compiled_test_eval, result.compiled_test_telemetry)
        d = rep["test_comparison"]["delta"]
        print(
            f"\n  Delta on held-out test: joint {d['joint_accuracy_pts']:+.2f} pts | "
            f"mean acc {d['mean_accuracy_pts']:+.2f} pts | F1 {d['mean_macro_f1_pts']:+.2f} pts | "
            f"ECE {d['mean_ece_change']:+.4f} | active questions: {rep['compiled_questions_count']}/32"
        )
        if args.output:
            print(f"  Saved compiled program -> {args.output}")
        if args.report_out:
            print(f"  Saved benchmark report -> {args.report_out}")
        if exported:
            print(f"  Exported standalone clients -> {exported['python']} and {exported['typescript']}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    program = DecisionProgram.load(args.program)
    written: dict[str, str] = {}
    if args.out_py:
        export_python_module(program, args.out_py)
        written["python"] = args.out_py
    if args.out_ts:
        export_typescript_module(program, args.out_ts)
        written["typescript"] = args.out_ts
    if args.json:
        _emit_json({"ok": True, "program": program.name, "exported": written})
    else:
        for p in written.values():
            print(f"Wrote {p}")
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
    _emit_json(
        {
            "ok": True,
            "model": program.model,
            "decisions": decisions,
            "side_answers": {sq.name: raw_ans.get(sq.name) for sq in program.side_questions},
            "usage": resp.get("usage"),
            "latency_ms": round(dt_ms, 1),
            "cached": cached,
        }
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="decision-trainer",
        description="Train System One decision models (Clef and Clef Flash) on the text level using Opus 5.5, side questions, and sparse probability weights.",
    )
    json_flag = argparse.ArgumentParser(add_help=False)
    json_flag.add_argument("--json", action="store_true", help="Emit a single machine-readable JSON object on stdout")

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--api-key", help="System One Bearer API key (defaults to LYCEUM_API_KEY)")
    common.add_argument("--api-key-file", help="Path to file containing System One Bearer API key")
    common.add_argument("--api-base", help="Override System One endpoint URL")
    common.add_argument("--model", help="Override decision model ID (cloudflare/clef-flash or cloudflare/clef)")
    common.add_argument("--cache-dir", default=".decision_cache", help="Disk cache directory for System One responses")
    common.add_argument("--workers", type=int, default=8, help="Concurrent HTTP workers")

    sub = parser.add_subparsers(dest="command", required=True)

    p_doc = sub.add_parser("doctor", parents=[json_flag, common], help="Zero-leak environment and connectivity check")
    p_doc.add_argument("--ping", action="store_true", help="Run a 1-question live connectivity probe against /v1/systemone")
    p_doc.set_defaults(func=cmd_doctor)

    p_val = sub.add_parser("validate", parents=[json_flag], help="Offline schema and JSONL dataset check (zero API calls)")
    p_val.add_argument("--program", required=True, help="Path to program JSON")
    p_val.add_argument("--dataset", help="Optional path to dataset JSONL")
    p_val.set_defaults(func=cmd_validate)

    p_eval = sub.add_parser("evaluate", parents=[json_flag, common], help="Evaluate a program JSON against a JSONL dataset")
    p_eval.add_argument("--program", required=True)
    p_eval.add_argument("--dataset", required=True)
    p_eval.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    p_eval.add_argument("--failures-out", help="Write misclassified examples + raw scores to JSON for reflection")
    p_eval.add_argument("--json-out", help="Write full evaluation metrics + telemetry to a JSON file")
    p_eval.set_defaults(func=cmd_evaluate)

    p_fit = sub.add_parser("fit", parents=[json_flag, common], help="Fit L1 weights + ReAnchor thresholds and prune zero-weight side questions")
    p_fit.add_argument("--program", required=True)
    p_fit.add_argument("--dataset", required=True)
    p_fit.add_argument("--output", help="Path to write fitted/pruned program JSON")
    p_fit.add_argument("--failures-out", help="Write remaining training failures to JSON")
    p_fit.add_argument("--no-prune", action="store_true", help="Keep zero-weight side questions in output JSON")
    p_fit.add_argument("--eval-test", action="store_true", help="Also evaluate on held-out test split")
    p_fit.set_defaults(func=cmd_fit)

    p_train = sub.add_parser("train", parents=[json_flag, common], help="Run end-to-end Opus 5.5 text-level compilation")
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

    p_exp = sub.add_parser("export", parents=[json_flag], help="Export compiled program JSON to zero-dependency Python / TypeScript modules")
    p_exp.add_argument("--program", required=True)
    p_exp.add_argument("--out-py", help="Output Python module path (e.g. decide.py)")
    p_exp.add_argument("--out-ts", help="Output TypeScript module path (e.g. decide.ts)")
    p_exp.set_defaults(func=cmd_export)

    p_pred = sub.add_parser("predict", parents=[json_flag, common], help="Run a single prediction with a compiled program")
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
