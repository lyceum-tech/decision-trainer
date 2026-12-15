---
name: decision-trainer
description: Train a System One decision model on the text level using Claude Opus 5.5, side questions, and sparse L1 probability weights. Trigger on "train a decision model", "optimise Clef accuracy", or "compile a System One schema".
---

# Text-level decision model trainer

Compile frontier classification, routing, or triage judgment down into a stock System One decision model (`cloudflare/clef-flash` at `$0.05/1M` input tokens or `cloudflare/clef` at `$0.24/1M`). Output tokens are free, and no model weights change.

## Why this works

System One decision models (`POST https://api.lyceum.technology/v1/systemone`) do not generate Chain-of-Thought tokens. They read `state` once and return calibrated probabilities for up to **32 typed questions** (`noul`, `choice`, `score`) in a single forward pass.

When a single hand-written question misses multi-signal edge cases, do **not** fine-tune LoRA weights (which degrades probability calibration and requires custom GPU hosting). Move the search into the schema text:

1. **Sharpen `criteria`**: anchor option descriptions to concrete, mutually exclusive facts in `state`.
2. **Add `noul` side questions**: ask 4 to 10 atomic yes/no clue questions inside the **same `/v1/systemone` request** (`state` tokens are billed once).
3. **Fit sparse L1 weights + thresholds (`ReAnchor`)**: combine the returned probabilities in log-odds space, drop zero-weight questions automatically, and set a confidence cutoff for escalating `<5%` ambiguous inputs.

## Hard rules

1. **Never read raw API keys into chat context.** Always run `decision-trainer doctor --json` (or `python3 -m decision_trainer.cli doctor --json`) to check `lyceum_api_key_configured` as a boolean. If `false`, ask the user to export `LYCEUM_API_KEY` from `https://dashboard.lyceum.technology`.
2. **Always pass `--json` to CLI commands.** Every `decision-trainer` subcommand (`doctor`, `validate`, `evaluate`, `fit`, `train`, `export`, `predict`) accepts `--json` and emits one deterministic JSON object on `stdout`.
3. **Keep `test` untouched.** Split data into `train / val / test` up front (for example `40% / 25% / 35%`, minimum 60 examples). Inspect failures **only** from `train`. Select edits and L1 penalties **only** on `val`. Run `test` **once** at the end.
4. **Reject ties and regressions.** Only keep a `criteria` edit or side-question batch if `val_objective` (`0.45 * joint_acc + 0.30 * mean_acc + 0.25 * macro_f1 - 0.10 * brier`) strictly beats the previous best by `> 0.0001`. Otherwise revert.
5. **Stay within System One wire bounds.** Total `targets + active_side_questions <= 32`, request JSON `<= 12,000` bytes. Run `validate --json` before calling the live endpoint.

## Workflow (you, Opus 5.5, are the compiler)

### Step 0: Prepare and validate `dataset.jsonl` + `naive_program.json`

Each line in `dataset.jsonl` must have:

```json
{"id": "ex_001", "split": "train", "state": {"subject": "...", "message": "..."}, "expected": {"team": "access_sso", "urgent": true}}
```

If the user only has unlabelled rows (60 to 200 items), label them yourself first with 1-sentence rationales. Verify 5 ambiguous rows with the user, then assign stratified `train`, `val`, and `test` splits.

Install `decision-trainer` if missing (`uv tool install git+https://github.com/lyceum-tech/decision-trainer.git` or run `PYTHONPATH=src python3 -m decision_trainer.cli` inside a checkout), then run preflight:

```bash
decision-trainer doctor --ping --json
decision-trainer validate --program naive_program.json --dataset dataset.jsonl --json
```

If `doctor --ping --json` reports `404 unsupported_model`, tell the user to switch off **"Lyceum GPUs only"** in `dashboard.lyceum.technology` (or use a project key without that filter).

### Step 1: Benchmark the naive baseline on `train` and `val`

```bash
decision-trainer evaluate \
  --program naive_program.json \
  --dataset dataset.jsonl \
  --split train \
  --failures-out /tmp/dt_train_failures.json \
  --json

decision-trainer evaluate \
  --program naive_program.json \
  --dataset dataset.jsonl \
  --split val \
  --json
```

Record the baseline `val` joint accuracy, mean accuracy, macro-F1, Brier score, and ECE.

### Step 2: Sharpen target `instructions` and `criteria`

Read `/tmp/dt_train_failures.json` (never `test`!). Look for keyword collisions where the single-pass model confused two labels (for example, an SSO login lockout that mentions downloading an invoice).

Write `candidate_v1.json` with tightened `instructions` and explicit, non-overlapping `criteria` descriptions (under 35 words per option; never rename option keys). Validate and fit:

```bash
decision-trainer validate --program candidate_v1.json --dataset dataset.jsonl --json
decision-trainer fit \
  --program candidate_v1.json \
  --dataset dataset.jsonl \
  --output fitted_v1.json \
  --failures-out /tmp/dt_train_failures.json \
  --json
```

Keep `fitted_v1.json` only if `val_objective` strictly improved; otherwise revert to `naive_program.json`.

### Step 3: Propose atomic `noul` side questions & fit sparse L1 weights (1 to 2 rounds)

Inspect the remaining `train` misses in `/tmp/dt_train_failures.json`. Ask: *"What concrete surface clues in `state` would immediately tell a human which class applies, without multi-hop reasoning?"*

Add **5 to 8** `type: "noul"` questions to `side_questions` in `candidate_v2.json`:

- Good side question (observable single fact): `"Does the message report HTTP 502, 503, or 504 errors or timeouts in a live environment?"`
- Bad side question (vague composite judgment): `"Should engineering handle this ticket urgently?"`

Validate and fit the sparse L1 log-odds combiner (which prunes zero-weight questions automatically):

```bash
decision-trainer validate --program candidate_v2.json --dataset dataset.jsonl --json
decision-trainer fit \
  --program candidate_v2.json \
  --dataset dataset.jsonl \
  --output compiled_program.json \
  --failures-out /tmp/dt_train_failures.json \
  --json
```

Inspect `active_side_questions` and `pruned_side_questions` in the JSON output. If clear failure clusters remain on `train`, run one more round (`candidate_v3.json`) and keep it only if `val_objective` improves further.

### Step 4: Run the single untouched `test` proof & export drop-in code

Evaluate **once** on `test` (naive vs compiled) and generate zero-dependency production modules:

```bash
decision-trainer evaluate --program naive_program.json --dataset dataset.jsonl --split test --json
decision-trainer evaluate --program compiled_program.json --dataset dataset.jsonl --split test --json
decision-trainer export --program compiled_program.json --out-py decide.py --out-ts decide.ts --json
```

Delete `/tmp/dt_train_failures.json` when finished, and report a concise Before vs After table showing:
- Joint accuracy, per-target accuracy, and macro-F1
- Calibration (ECE and Brier score)
- Active question count (out of 32), p50 latency, and cost per 10,000 decisions (`$0.00` output tokens)
- The exact side questions kept by L1 selection and why each moved the boundary
