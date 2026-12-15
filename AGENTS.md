# AGENTS.md

Agent operating guide for `lyceum-tech/decision-trainer`.

## Purpose

`decision-trainer` compiles classification, routing, and scoring tasks onto stock System One decision models (`cloudflare/clef-flash` and `cloudflare/clef` at `POST https://api.lyceum.technology/v1/systemone`). It works purely on the text level via sharp `criteria`, atomic `noul` side questions, and an L1-regularised log-odds combiner.

If the user asked you to train or optimise a decision model on their dataset, read and follow [SKILL.md](SKILL.md) step by step.

## Agent-first CLI contract (`--json` everywhere)

Every subcommand accepts `--json` and emits **one valid JSON object on `stdout`** with deterministic exit codes (`0` success, `2` schema/input validation failure, `3` missing or rejected credentials):

```bash
# 1. Zero-leak environment + live endpoint check (never prints API keys)
decision-trainer doctor --ping --json

# 2. Offline wire-limit and split preflight (0 API calls; checks <=32 questions & <=12,000 bytes/row)
decision-trainer validate --program naive_program.json --dataset dataset.jsonl --json

# 3. Evaluate on train, val, test, or all (optionally dump misclassified records for reflection)
decision-trainer evaluate --program naive_program.json --dataset dataset.jsonl --split train --failures-out /tmp/failures.json --json

# 4. Fit sparse L1 log-odds weights + ReAnchor thresholds and prune zero-weight side questions
decision-trainer fit --program candidate.json --dataset dataset.jsonl --output compiled.json --json

# 5. End-to-end automated compilation using an external Opus 5.5 teacher backend
decision-trainer train --program naive_program.json --dataset dataset.jsonl --output compiled.json --export-dir ./out --teacher auto --json

# 6. Export zero-dependency Python and TypeScript clients
decision-trainer export --program compiled.json --out-py decide.py --out-ts decide.ts --json

# 7. Single-item JSON prediction
decision-trainer predict --program compiled.json --state '{"subject":"...","message":"..."}' --json
```

Inside a local checkout without installing globally, prefix with `PYTHONPATH=src python3 -m decision_trainer.cli`.

## Hard invariants

1. **Zero runtime dependencies.** Do not add third-party imports to `src/decision_trainer/` or to generated `decide.py` / `decide.ts` templates. Standard library only (Python 3.11+, modern Node/TypeScript `fetch`).
2. **Never leak secrets into context.** Never `cat`, `echo`, or `read_file` `.env` or secret files. Use `decision-trainer doctor --json` to verify `LYCEUM_API_KEY`.
3. **Never leak `test` into prompt/weight search.** Inspect failures from `train` only. Select edits and L1 weights on `val` only. Evaluate `test` once at the end.
4. **Keep `SKILL.md` and `skills/decision-trainer/SKILL.md` identical.** `npx skills add lyceum-tech/decision-trainer` and Claude Code plugins read `skills/decision-trainer/SKILL.md`, while direct URL prompts read root `SKILL.md`. `tests/test_decision_trainer.py` enforces byte equality.

## Verification before committing

```bash
python3 -m unittest discover -s tests -v
```
