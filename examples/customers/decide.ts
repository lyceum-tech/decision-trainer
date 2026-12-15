// Auto-generated System One decision client for 'customer_qualification'.
// Compiled with decision-trainer (zero custom weights; runs on stock /v1/systemone).

export const PROGRAM = {
  "name": "customer_qualification",
  "model": "cloudflare/clef-flash",
  "api_base": "https://api.lyceum.technology/v1/systemone",
  "description": "Classify inbound B2B AI cloud signups into qualification tiers and flag urgent sales follow-ups.",
  "targets": [
    {
      "name": "tier",
      "type": "choice",
      "instructions": "Classify the signup by who they are and what they build: company type, role seniority, and intake_note workload. Ignore urgency, call requests, referral source, 'found via AI search', and tool mentions like LiteLLM.",
      "criteria": {
        "qualify": "Technical or business decision-maker (founder, CTO, engineering manager, head of AI/engineering) at a software company running its own AI features or evaluations: endpoints, embeddings, eval harness, upcoming release.",
        "nurture": "Real software company or developer, but the signup is junior or non-engineering (designer, working student, junior dev), a hackathon or side-branch prototype, or a freelancer or consultant doing a tiny client proof-of-concept.",
        "disqualify": "Not an inference buyer: an LLM API or sovereign cloud competitor, a GPU or data-centre supplier or lessor, a recruiter, a VC, PE, or venture studio, a student doing coursework, an affiliate, or a non-software business."
      }
    },
    {
      "name": "fast_track",
      "type": "noul",
      "instructions": "True only if the signup is a qualify-tier buyer (a decision-maker at a software company with its own AI workload) who needs a technical call today, for example for a production deadline or a blocking integration. False for competitors, GPU suppliers, recruiters, investors, students, juniors, designers, and prototypes, even if they say 'urgent' or 'call today'."
    }
  ],
  "side_questions": [
    {
      "name": "company_sells_llm_endpoints_or_gpus",
      "type": "noul",
      "instructions": "Does the company description say the company itself sells, leases, brokers, or finances LLM endpoints, inference APIs, GPU clusters, or GPU hardware?"
    },
    {
      "name": "note_offers_capacity_or_reviews_vendor_catalogue",
      "type": "noul",
      "instructions": "Does the intake_note offer GPU allocation or capacity to us, or only mention checking our schema format, model catalogue, or offering rather than describing the signup's own workload?"
    },
    {
      "name": "note_states_production_token_volume",
      "type": "noul",
      "instructions": "Does the intake_note give a concrete production usage figure, such as a number of daily or monthly tokens, requests, or users?"
    },
    {
      "name": "note_names_dated_deadline_or_this_week",
      "type": "noul",
      "instructions": "Does the intake_note name a specific near-term deadline or timeframe, such as 'this week', 'before Q1 audit', a launch date, or a release date?"
    },
    {
      "name": "company_is_non_software_business",
      "type": "noul",
      "instructions": "Is the company described as a non-software business, such as a utility, manufacturer, retailer, or other traditional industry, rather than a software or AI product company?"
    },
    {
      "name": "note_states_monthly_inference_spend",
      "type": "noul",
      "instructions": "Does the intake_note state a concrete current spend amount on AI or inference APIs, such as a dollar or euro figure per month?"
    },
    {
      "name": "note_says_actively_benchmarking_or_migrating_now",
      "type": "noul",
      "instructions": "Does the intake_note say the signup is benchmarking, evaluating, or migrating models right now or currently, rather than planning to look later?"
    },
    {
      "name": "role_is_staff_senior_or_principal_engineer",
      "type": "noul",
      "instructions": "Does the role title include Staff, Senior, Principal, Lead, or Platform Engineer?"
    },
    {
      "name": "note_only_gathering_info_for_workshop_or_research",
      "type": "noul",
      "instructions": "Does the intake_note say the signup is only gathering information, researching vendors, or preparing a workshop or presentation, with no specific workload described?"
    },
    {
      "name": "role_is_analyst_or_innovation_explorer",
      "type": "noul",
      "instructions": "Is the role title an analyst, innovation, strategy, or research position rather than an engineering or executive position?"
    },
    {
      "name": "note_names_specific_ai_use_case",
      "type": "noul",
      "instructions": "Does the intake_note name a specific AI use case the company runs, such as ticket routing, search, chat support, or document extraction?"
    }
  ],
  "heads": {
    "tier": {
      "target": "tier",
      "question_type": "choice",
      "mode": "side_questions",
      "classes": [
        "qualify",
        "nurture",
        "disqualify"
      ],
      "intercept": [
        -0.23397,
        -0.50151,
        0.73548
      ],
      "base_scale": [
        2.33853,
        1.9089,
        2.50794
      ],
      "side_weights": {
        "company_sells_llm_endpoints_or_gpus": [
          -0.17744,
          0.00369,
          0.17375
        ],
        "note_states_production_token_volume": [
          0.64914,
          -0.34719,
          -0.30195
        ],
        "note_names_dated_deadline_or_this_week": [
          0.55924,
          -0.53663,
          -0.02261
        ],
        "company_is_non_software_business": [
          -0.03323,
          0.07744,
          -0.04421
        ],
        "note_says_actively_benchmarking_or_migrating_now": [
          0.35938,
          -0.41663,
          0.05725
        ],
        "note_only_gathering_info_for_workshop_or_research": [
          -0.05554,
          0.23547,
          -0.17992
        ],
        "role_is_analyst_or_innovation_explorer": [
          -0.18775,
          0.75426,
          -0.56651
        ]
      },
      "threshold": 0.5,
      "escalate_below_confidence": 0.55,
      "l1_penalty": 0.005
    },
    "fast_track": {
      "target": "fast_track",
      "question_type": "noul",
      "mode": "side_questions",
      "classes": [
        "false",
        "true"
      ],
      "intercept": 0.60176,
      "base_scale": 1.38871,
      "side_weights": {
        "company_sells_llm_endpoints_or_gpus": -1.03621,
        "note_offers_capacity_or_reviews_vendor_catalogue": -0.90964,
        "note_states_production_token_volume": 1.87435,
        "note_names_dated_deadline_or_this_week": 1.79812,
        "company_is_non_software_business": -0.72695,
        "note_states_monthly_inference_spend": 1.16356,
        "note_says_actively_benchmarking_or_migrating_now": 0.95058,
        "role_is_staff_senior_or_principal_engineer": 0.65147,
        "note_only_gathering_info_for_workshop_or_research": -1.00373,
        "role_is_analyst_or_innovation_explorer": -0.42972,
        "note_names_specific_ai_use_case": 0.66558
      },
      "threshold": 0.52,
      "escalate_below_confidence": 0.55,
      "l1_penalty": 0.005
    }
  },
  "metadata": {
    "compiled_by": "decision-trainer/0.1.0",
    "teacher": "openrouter:anthropic/claude-opus-5.5",
    "evaluation_source": "live:https://api.lyceum.technology/v1/systemone",
    "compiled_date": "2026-12-15"
  }
} as const;

const EPS = 1e-6;
const clip = (p: number) => Math.min(1 - EPS, Math.max(EPS, p));
const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-Math.min(60, z))) : Math.exp(Math.max(-60, z)) / (1 + Math.exp(Math.max(-60, z))));

function softmax(logits: number[]): number[] {
  const m = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(Math.max(-60, z - m)));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}

export interface DecideOptions {
  apiKey: string;
  apiBase?: string;
  model?: string;
  fetchImpl?: typeof fetch;
}

export function buildRequest(state: unknown, model?: string) {
  const questions: Record<string, Record<string, unknown>> = {};
  for (const q of [...PROGRAM.targets, ...PROGRAM.side_questions]) {
    const entry: Record<string, unknown> = { type: q.type, instructions: q.instructions };
    if ('criteria' in q && q.criteria !== undefined) entry.criteria = q.criteria;
    questions[q.name] = entry;
  }
  return { model: model ?? PROGRAM.model, state, questions };
}

export function scoreAnswers(rawAnswers: Record<string, any>): Record<string, any> {
  const out: Record<string, any> = {};
  const heads: Record<string, any> = PROGRAM.heads ?? {};

  for (const q of PROGRAM.targets as readonly any[]) {
    const head = heads[q.name];
    const ans = rawAnswers[q.name] ?? {};

    if (q.type === 'noul') {
      const p = clip(Number(ans.noul ?? 0.5));
      let pHat = p;
      let thresh = 0.5;
      let esc = 0.55;
      if (head && head.mode !== 'student') {
        let z = Number(head.intercept) + Number(head.base_scale) * Math.log(p / (1 - p));
        if (head.mode === 'side_questions') {
          for (const [sName, w] of Object.entries(head.side_weights ?? {})) {
            const sp = clip(Number(rawAnswers[sName]?.noul ?? 0.5));
            z += Number(w) * (sp - 0.5);
          }
        }
        pHat = sigmoid(z);
        thresh = Number(head.threshold ?? 0.5);
        esc = Number(head.escalate_below_confidence ?? 0.55);
      }
      const value = pHat >= thresh;
      const conf = Math.min(1, 0.5 + (0.5 * Math.abs(pHat - thresh)) / Math.max(value ? 1 - thresh : thresh, EPS));
      out[q.name] = {
        value,
        probability: Number(pHat.toFixed(4)),
        confidence: Number(conf.toFixed(4)),
        escalate: conf < esc,
      };
    } else {
      const labels = q.type === 'choice' ? Object.keys(q.criteria) : q.criteria.map((_: unknown, i: number) => String(i));
      const pmap = ans.probabilities ?? {};
      const rawVec = labels.map((lbl: string) => Math.max(EPS, Number(pmap[lbl] ?? 0)));
      const tot = rawVec.reduce((a: number, b: number) => a + b, 0);
      const baseVec = rawVec.map((v: number) => v / tot);
      let probs = baseVec;
      let esc = 0.55;
      if (head && head.mode !== 'student') {
        const logits = labels.map((_: string, c: number) => Number(head.intercept[c]) + Number(head.base_scale[c]) * Math.log(clip(baseVec[c])));
        if (head.mode === 'side_questions') {
          for (const [sName, wVec] of Object.entries(head.side_weights ?? {}) as [string, number[]][]) {
            const sc = clip(Number(rawAnswers[sName]?.noul ?? 0.5)) - 0.5;
            for (let c = 0; c < labels.length; c++) logits[c] += Number(wVec[c]) * sc;
          }
        }
        probs = softmax(logits);
        esc = Number(head.escalate_below_confidence ?? 0.55);
      }
      let best = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
      const conf = probs[best];
      const probObj: Record<string, number> = {};
      labels.forEach((lbl: string, i: number) => { probObj[lbl] = Number(probs[i].toFixed(4)); });
      out[q.name] = {
        value: q.type === 'choice' ? labels[best] : best,
        probabilities: probObj,
        confidence: Number(conf.toFixed(4)),
        escalate: conf < esc,
      };
    }
  }
  return out;
}

export async function decide(state: unknown, opts: DecideOptions) {
  const fetchFn = opts.fetchImpl ?? fetch;
  const res = await fetchFn(opts.apiBase ?? PROGRAM.api_base, {
    method: 'POST',
    headers: { Authorization: `Bearer ${opts.apiKey}`, 'Content-Type': 'application/json' },
    body: JSON.stringify(buildRequest(state, opts.model)),
  });
  if (!res.ok) throw new Error(`System One ${res.status}: ${(await res.text()).slice(0, 200)}`);
  const payload = (await res.json()) as { answers?: Record<string, any>; usage?: Record<string, number> };
  return { decisions: scoreAnswers(payload.answers ?? {}), usage: payload.usage };
}
