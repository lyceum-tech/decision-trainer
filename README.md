# decision-trainer

Train System One decision models (`cloudflare/clef-flash`, `cloudflare/clef`) on the text level with Claude Opus 5.5, side questions, and sparse probability weights.

No weight fine-tuning. No LoRA hosting. The compiled output is a plain JSON schema and a 25-line Python or TypeScript client.

## Why text-level training works on decision models

A System One decision model (`POST https://api.lyceum.technology/v1/systemone`) answers questions with calibrated probabilities instead of generated text. You pay for input tokens only (`$0.05` per million on `cloudflare/clef-flash`, `$0.24` on `cloudflare/clef`), and output tokens are free.

Most teams try a decision model once with a single vague question. When an input carries mixed signals, accuracy drops below Opus 5.5 and they give up.

That happens because a System One model has no chain of thought. It cannot reason across output tokens. Its reasoning has to live in the questions you ask:

1. **One state, up to 32 questions.** The model reads `state` once and scores up to 32 typed questions (`noul`, `choice`, `score`) in one pass.
2. **Opus 5.5 writes yes/no side questions.** At compile time, Opus 5.5 inspects training misses. It adds atomic yes/no clue questions to the same request.
3. **Sparse L1 regression weights the clues.** An embedded proximal-gradient solver fits log-odds weights, drops zero-weight questions, and calibrates thresholds (`ReAnchor`).

Unlike weight fine-tuning, text-level compilation preserves probability calibration and runs immediately on stock serverless endpoints.

## Use it in Claude Code or Codex (zero install)

Paste one prompt into your coding agent (running Claude Opus 5.5):

```text
Train a Clef decision model on ./dataset.jsonl using https://raw.githubusercontent.com/lyceum-tech/decision-trainer/main/SKILL.md
```

Your agent reads [SKILL.md](SKILL.md), benchmarks your baseline, sharpens `criteria`, proposes side questions, fits L1 weights on `val`, and exports `decide.ts` and `decide.py`.

## Use it from the command line

Requires Python 3.11 or newer. The core package uses the Python standard library only, with zero external dependencies.

```bash
git clone https://github.com/lyceum-tech/decision-trainer.git
cd decision-trainer
pip install -e .
```

Set your Lyceum API key (`lk_...` from `dashboard.lyceum.technology`):

```bash
export LYCEUM_API_KEY="lk_..."
```

Run the full compiler with Opus 5.5 (via Claude Code CLI, `ANTHROPIC_API_KEY`, `OPENROUTER_API_KEY`, or an EU-hosted Lyceum teacher):

```bash
decision-trainer train \
  --program examples/customers/naive_program.json \
  --dataset examples/customers/dataset.jsonl \
  --output examples/customers/compiled_program.json \
  --report-out examples/customers/results.json \
  --export-dir examples/customers \
  --teacher auto
```

Or edit `side_questions` yourself and fit the L1 probability combiner directly:

```bash
decision-trainer fit \
  --program examples/tickets/compiled_program.json \
  --dataset examples/tickets/dataset.jsonl \
  --output examples/tickets/compiled_program.json \
  --eval-test
```

## Included benchmarks: customer qualification and ticket triage

The repository ships two complete multi-output benchmarks under `examples/`:

1. **`examples/customers`**: Classifies 132 inbound B2B signups into `tier` (`qualify`, `nurture`, `disqualify`) and `fast_track` (`noul`). Built with title traps such as VC "Head of Platform" roles, competing GPU brokers, German Mittelstand buyers, and modest IC titles.
2. **`examples/tickets`**: Routes 134 English, German, and French support tickets across five teams (`access_sso`, `api_reliability`, `billing`, `security_dpa`, `product_howto`) and scores `urgent` (`noul`). Built with cross-signal traps such as SSO lockouts during invoice runs, client 400 errors vs server 503 outages, and ALL-CAPS free-tier demands.

### Live held-out test benchmarks (`api.lyceum.technology/v1/systemone`, 15 Dec 2026)

Compiled offline with `anthropic/claude-opus-5.5` and evaluated live on untouched `test` splits (`output_tokens = 0` on every call):

| Benchmark | Model & setup | Active questions | Joint pass rate | Mean accuracy | Macro F1 | Mean ECE | Median p50 | Cost / 10k |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Customers** (`n=52`) | `cloudflare/clef-flash` (9B) naive | 2 / 32 | 48.1% | 66.3% | 60.8% | 0.1657 | 247 ms | $0.17 |
| **Customers** (`n=52`) | `cloudflare/clef` (27B, 4.8x price) naive | 2 / 32 | 48.1% | 63.5% | 62.3% | 0.2157 | 339 ms | $0.80 |
| **Customers** (`n=52`) | **`cloudflare/clef-flash` (9B) trained** | **13 / 32** | **90.4%** | **95.2%** | **93.8%** | **0.0566** | **378 ms** | **$0.89** |
| **Tickets** (`n=51`) | `cloudflare/clef-flash` (9B) naive | 2 / 32 | 76.5% | 88.2% | 88.7% | 0.0857 | 246 ms | $0.18 |
| **Tickets** (`n=51`) | `cloudflare/clef` (27B, 4.8x price) naive | 2 / 32 | 78.4% | 89.2% | 89.6% | 0.0663 | 376 ms | $0.85 |
| **Tickets** (`n=51`) | **`cloudflare/clef-flash` (9B) trained** | **8 / 32** | **98.0%** | **99.0%** | **98.9%** | **0.0255** | **314 ms** | **$0.65** |

Upgrading from 9B `clef-flash` to 27B `clef` (4.8x per-token price) barely moved naive joint accuracy (`48.1%` to `48.1%` on customers; `76.5%` to `78.4%` on tickets). Compiling the 9B model on the text level with Opus 5.5 added **+42.3 points** on customers and **+21.6 points** on tickets. It also cut calibration error (ECE) by roughly 3x.

### What training actually cost

Both models above were compiled in **70 seconds total** on a laptop, with zero GPUs rented:

| Benchmark | Train + val rows | Live `clef-flash` compile calls | `clef-flash` compile cost | Opus 5.5 teacher calls | Opus 5.5 cost | Total compile cost |
|---|---:|---:|---:|---:|---:|---:|
| **Customers** | 80 | 320 (`336.5k` input tok) | $0.017 | 3 (`~9.6k` in / `1.8k` out) | $0.074 | **$0.091** |
| **Tickets** | 83 | 249 (`166.8k` input tok) | $0.008 | 2 (`~6.4k` in / `1.2k` out) | $0.050 | **$0.058** |

If you run [SKILL.md](SKILL.md) inside an existing Claude Code session, your coding agent acts as the Opus 5.5 teacher directly. Your only API spend is roughly **$0.01 to $0.02** of `clef-flash` input tokens.

## What the compiled output looks like

`decision-trainer` writes a self-contained JSON spec (`compiled_program.json`) plus zero-dependency runtimes (`decide.ts` and `decide.py`):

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

When `escalate` is `true` (typically the hardest 4% to 6% of inputs), forward that single item to a frontier model or a human reviewer.

## Credits and references

- System One API and `cloudflare/clef` / `cloudflare/clef-flash` docs: [docs.lyceum.technology/docs/inference/decision-models](https://docs.lyceum.technology/docs/inference/decision-models)
- `SideQuestions` and `ReAnchor` method for DSPy System One programs by Drew Breunig and Cmpnd: [cmpnd-ai/dspy-side-questions](https://github.com/cmpnd-ai/dspy-side-questions)
- `GEPA` reflective prompt evolution in DSPy: Agrawal et al.
- Bounded edit and held-out check invariants inspired by `SkillOpt` and `autoresearch`.

## Licence

Apache 2.0. See [LICENSE](LICENSE).
