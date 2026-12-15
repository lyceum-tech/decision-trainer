# decision-trainer

[![CI](https://github.com/lyceum-tech/decision-trainer/actions/workflows/ci.yml/badge.svg)](https://github.com/lyceum-tech/decision-trainer/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](pyproject.toml)
[![Dependencies: 0](https://img.shields.io/badge/dependencies-zero-2F0AC2.svg)](pyproject.toml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache_2.0-lightgrey.svg)](LICENSE)

Train System One decision models (`cloudflare/clef-flash`, `cloudflare/clef`) on the text level with Claude Opus 5.5, atomic side questions, and sparse probability weights.

No weight fine-tuning and no custom GPU hosting. The compiler outputs a plain JSON schema plus zero-dependency `decide.py` and `decide.ts` clients that run against `POST https://api.lyceum.technology/v1/systemone`.

![Clef Flash accuracy: naive 1-shot vs Opus 5.5 trained](assets/clef-flash-accuracy.png)

## Live held-out benchmarks (`api.lyceum.technology/v1/systemone`)

Evaluated on untouched `test` splits after compiling with `anthropic/claude-opus-5.5` (`output_tokens = 0` on every System One call):

| Benchmark | Model & setup | Active questions | Joint pass rate | Mean accuracy | Macro F1 | Mean ECE | Median p50 | Cost / 10k |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Customers** (`n=52`) | `cloudflare/clef-flash` (9B) naive | 2 / 32 | 48.1% | 66.3% | 60.8% | 0.1657 | 247 ms | $0.17 |
| **Customers** (`n=52`) | `cloudflare/clef` (27B, 4.8x price) naive | 2 / 32 | 48.1% | 63.5% | 62.3% | 0.2157 | 339 ms | $0.80 |
| **Customers** (`n=52`) | **`cloudflare/clef-flash` (9B) trained** | **13 / 32** | **90.4%** | **95.2%** | **93.8%** | **0.0566** | **378 ms** | **$0.89** |
| **Tickets** (`n=51`) | `cloudflare/clef-flash` (9B) naive | 2 / 32 | 76.5% | 88.2% | 88.7% | 0.0857 | 246 ms | $0.18 |
| **Tickets** (`n=51`) | `cloudflare/clef` (27B, 4.8x price) naive | 2 / 32 | 78.4% | 89.2% | 89.6% | 0.0663 | 376 ms | $0.85 |
| **Tickets** (`n=51`) | **`cloudflare/clef-flash` (9B) trained** | **8 / 32** | **98.0%** | **99.0%** | **98.9%** | **0.0255** | **314 ms** | **$0.65** |

Swapping 9B `clef-flash` for 27B `clef` (4.8x price) barely moved naive accuracy (`48.1%` on customers; `76.5%` to `78.4%` on tickets). Compiling 9B `clef-flash` on the text level added **+42.3 points** on customers and **+21.6 points** on tickets. It also cut calibration error (ECE) by roughly 3x.

### Compile cost

Both models compiled in **70 seconds total** on a laptop, with zero GPUs rented:

| Benchmark | Train + val rows | `clef-flash` compile calls | `clef-flash` cost | Opus 5.5 teacher calls | Opus 5.5 cost | Total compile cost |
|---|---:|---:|---:|---:|---:|---:|
| **Customers** | 80 | 320 (`336.5k` input tok) | $0.017 | 3 (`~9.6k` in / `1.8k` out) | $0.074 | **$0.091** |
| **Tickets** | 83 | 249 (`166.8k` input tok) | $0.008 | 2 (`~6.4k` in / `1.2k` out) | $0.050 | **$0.058** |

When you run [SKILL.md](SKILL.md) inside Claude Code, your coding agent acts as the Opus 5.5 teacher directly. Your only API spend is roughly **$0.01 to $0.02** of `clef-flash` input tokens.

## Why text-level compilation works on decision models

A System One decision model (`POST /v1/systemone`) returns calibrated probabilities instead of generated tokens. You pay for input tokens only (`$0.05` per million on `cloudflare/clef-flash`, `$0.24` on `cloudflare/clef`), and output tokens are free.

Most teams try a decision model once with a single broad question. When an input carries conflicting clues, accuracy drops below Opus 5.5 and they bounce.

Because a System One model generates zero chain-of-thought tokens, its reasoning has to live in the questions you send:

1. **One state, up to 32 questions.** The model reads `state` once and scores up to 32 typed questions (`noul`, `choice`, `score`) in one forward pass.
2. **Opus 5.5 sharpens criteria and adds side questions.** At compile time, Opus 5.5 inspects `train` misses (`GEPA`). It adds atomic yes/no clue questions (`SideQuestions`) to the same request.
3. **Sparse L1 regression weights the clues.** An embedded solver fits log-odds weights on `train` and tunes regularisation on `val`. It prunes zero-weight questions and calibrates cutoffs (`ReAnchor`).

Unlike LoRA weight fine-tuning, text-level compilation preserves probability calibration and deploys immediately on stock serverless endpoints.

## Quickstart

### Option A: Claude Code or Codex (zero install)

Export your Lyceum API key (`lk_...` from [dashboard.lyceum.technology](https://dashboard.lyceum.technology)), then paste one prompt into your coding agent:

```text
Train a Clef decision model on ./dataset.jsonl using https://raw.githubusercontent.com/lyceum-tech/decision-trainer/main/SKILL.md
```

Your agent reads [SKILL.md](SKILL.md), evaluates your naive baseline, tightens `criteria`, proposes side questions, fits sparse L1 weights on `val`, verifies once on `test`, and exports `decide.ts` and `decide.py`.

### Option B: Command-line compiler

Requires Python 3.11 or newer. The core package uses the Python standard library only.

```bash
uv tool install git+https://github.com/lyceum-tech/decision-trainer.git
# or from a local checkout:
git clone https://github.com/lyceum-tech/decision-trainer.git
cd decision-trainer && pip install -e .
```

Set your Lyceum API key and run `train` (supports `--teacher auto`, `claude-code`, `anthropic`, `openrouter`, or `lyceum`):

```bash
export LYCEUM_API_KEY="lk_..."

decision-trainer train \
  --program examples/tickets/naive_program.json \
  --dataset examples/tickets/dataset.jsonl \
  --output examples/tickets/compiled_program.json \
  --report-out examples/tickets/results.json \
  --export-dir examples/tickets \
  --teacher auto
```

### CLI commands

| Command | Purpose |
|---|---|
| `decision-trainer evaluate` | Score a program JSON on `train`, `val`, `test`, or `all` and dump failure records. |
| `decision-trainer train` | Run full end-to-end teacher reflection, side-question generation, L1 fitting, and held-out `test` evaluation. |
| `decision-trainer fit` | Fit L1 weights and `ReAnchor` thresholds on an edited program JSON without calling a teacher API. |
| `decision-trainer predict` | Run one live prediction from the terminal and inspect target probabilities and side-question scores. |
| `decision-trainer export` | Generate standalone zero-dependency `decide.py` and `decide.ts` modules from a compiled JSON spec. |

Test a compiled program on a single JSON record right from the terminal:

```bash
decision-trainer predict \
  --program examples/tickets/compiled_program.json \
  --state '{"plan":"enterprise","subject":"Locked out before monthly invoice run","message":"Team cannot sign in after rotating Okta SAML certs and payroll invoices close today."}'
```

## Bring your own data

You need two small files to train on your own task (`60` to `200` labelled examples is plenty):

### 1. `dataset.jsonl`

One JSON object per line with `id`, `split` (`train`, `val`, or `test`), `state` (any JSON object or string), and `expected` labels:

```json
{"id": "t_001", "split": "train", "state": {"plan": "growth", "subject": "503 on /v1/systemone", "message": "Seeing intermittent 503s in production since 09:10 UTC."}, "expected": {"team": "api_reliability", "urgent": true}}
{"id": "t_002", "split": "val", "state": {"plan": "free", "subject": "VAT number on invoice", "message": "Where do I add our German USt-IdNr before upgrading?"}, "expected": {"team": "billing", "urgent": false}}
{"id": "t_003", "split": "test", "state": {"plan": "enterprise", "subject": "Signed DPA needed", "message": "Legal needs a countersigned DPA before Thursday go-live."}, "expected": {"team": "security_dpa", "urgent": true}}
```

### 2. `naive_program.json`

Define the decision model (`cloudflare/clef-flash` or `cloudflare/clef`) and your target outputs (`choice` or `noul`):

```json
{
  "name": "support_ticket_triage",
  "model": "cloudflare/clef-flash",
  "targets": [
    {
      "name": "team",
      "type": "choice",
      "instructions": "Which team should handle this support ticket?",
      "criteria": {
        "access_sso": "Login, SSO, SAML, MFA, roles, and locked accounts",
        "api_reliability": "5xx errors, timeouts, latency spikes, and service outages",
        "billing": "Invoices, VAT, charges, refunds, and credit balances",
        "security_dpa": "DPA, TOMs, GDPR data residency, and compliance paperwork",
        "product_howto": "SDK setup, parameters, quotas, and general usage questions"
      }
    },
    {
      "name": "urgent",
      "type": "noul",
      "instructions": "Does this ticket block a live production workload or imminent launch?"
    }
  ]
}
```

## Production integration

`decision-trainer` exports standalone `decide.ts` and `decide.py` modules with all compiled prompts, L1 log-odds weights, and confidence thresholds baked in:

```typescript
import { decide } from './examples/tickets/decide';

const result = await decide(
  {
    plan: 'enterprise',
    subject: 'Locked out before monthly invoice run',
    message: 'Our team is locked out after rotating Okta SAML certs and the invoice run is due today.',
  },
  { apiKey: process.env.LYCEUM_API_KEY! },
);

console.log(result.decisions.team);
// { value: 'access_sso', probabilities: { access_sso: 0.96, billing: 0.02, ... }, confidence: 0.96, escalate: false }
```

When `escalate` is `true` (about 5% of traffic), route that item to a frontier chat model or human queue. Handle the other 95% automatically in about 300 ms.

## Operational notes

- **Check your organisation's routing setting.** Decision models currently run on EU partner hardware with zero data retention. If your organisation has **"Lyceum GPUs only"** enabled in [dashboard.lyceum.technology](https://dashboard.lyceum.technology), `/v1/systemone` returns `404 unsupported_model` until you turn that toggle off or use a separate project key.
- **Wire limits.** `/v1/systemone` accepts up to **32 questions** (`targets + side_questions`) and **12,000 bytes** per request body. The compiler enforces both limits automatically.
- **Reproducing the benchmarks.** Both included datasets (`examples/customers` and `examples/tickets`) are 100% synthetic B2B benchmarks with zero customer PII. Re-run live compilation anytime with `LYCEUM_API_KEY=lk_... ./scripts/run_live_benchmarks.sh`.

## Repository layout

```text
decision-trainer/
├── SKILL.md                     # Zero-install agent skill for Claude Code and Codex
├── src/decision_trainer/        # Zero-dependency compiler, L1 solver, client, and exporters
├── examples/
│   ├── customers/               # B2B signup qualification benchmark + compiled clients
│   └── tickets/                 # Multilingual support ticket triage benchmark + compiled clients
├── scripts/                     # Synthetic dataset builder and live benchmark runner
├── site/index.html              # Self-contained interactive benchmark explainer
└── tests/                       # Unit tests for L1 fitting, System One payloads, and exports
```

## Credits and references

- System One API and decision models documentation: [docs.lyceum.technology/docs/inference/decision-models](https://docs.lyceum.technology/docs/inference/decision-models)
- Text-level training recipe in Lyceum Docs: [docs.lyceum.technology/docs/inference/train-decision-models](https://docs.lyceum.technology/docs/inference/train-decision-models)
- `SideQuestions` and `ReAnchor` method for DSPy System One programs by Drew Breunig and Cmpnd: [cmpnd-ai/dspy-side-questions](https://github.com/cmpnd-ai/dspy-side-questions)
- `GEPA` reflective prompt evolution in DSPy: Agrawal et al.

## Licence

Apache 2.0. See [LICENSE](LICENSE).
