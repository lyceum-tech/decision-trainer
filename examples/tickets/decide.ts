// Auto-generated System One decision client for 'support_ticket_triage'.
// Compiled with decision-trainer (zero custom weights; runs on stock /v1/systemone).

export const PROGRAM = {
  "name": "support_ticket_triage",
  "model": "cloudflare/clef-flash",
  "api_base": "https://api.lyceum.technology/v1/systemone",
  "description": "Route multilingual B2B cloud support tickets to the owning team and flag true urgent blockers.",
  "targets": [
    {
      "name": "team",
      "type": "choice",
      "instructions": "Route by the primary technical blocker, not tone or side mentions. Use HTTP status codes when present: 401/403 or key/role errors go to access_sso; 400/413/422 go to product_howto; 5xx/timeouts go to api_reliability.",
      "criteria": {
        "access_sso": "Login, SSO, dashboard access, roles/permissions, or API key auth failures (401/403, invalid_api_key, key broken after a role or admin change), even when the error appears in API calls.",
        "api_reliability": "Platform-side failures: 5xx errors, timeouts, outages, latency spikes, or intermittent failures on valid requests. Excludes 401/403 auth errors and client-side 400/413/422 errors.",
        "billing": "Invoices, receipts, PDF corrections, charges, refunds, top-ups, credit balance, promo or voucher codes, VAT, and pricing or plan cost questions.",
        "security_dpa": "Privacy, DPA, GDPR, compliance certifications, data retention, security questionnaires, vulnerability reports, and legal terms.",
        "product_howto": "Usage, documentation, and SDK configuration questions, including client-side 400/413/422 errors (invalid_request, request_too_large, unsupported_model), request limits, and how to call endpoints or models."
      }
    },
    {
      "name": "urgent",
      "type": "noul",
      "instructions": "True only if a paid-plan production system is currently down or blocked (5xx outage, production auth lockout). False for billing/invoice/promo admin, how-to or 400/413/422 usage errors, and free-plan non-outage requests, regardless of ASAP/URGENT/caps wording."
    }
  ],
  "side_questions": [
    {
      "name": "mentions_go_live_deadline_within_days",
      "type": "noul",
      "instructions": "Does the message mention a production launch, go-live, or sign-off happening within the next few days (e.g., 'in 48 hours', 'tomorrow', 'by Friday', 'bis Donnerstag')?"
    },
    {
      "name": "requests_dpa_toms_or_subprocessor_docs",
      "type": "noul",
      "instructions": "Does the ticket request legal or compliance documents such as a DPA/AVV, TOMs, subprocessor list, or countersignature?"
    },
    {
      "name": "asks_data_retention_or_storage_location_confirmation",
      "type": "noul",
      "instructions": "Does the ticket ask for confirmation about data retention, prompt logging, cache storage, or the country/location where data is stored?"
    },
    {
      "name": "mentions_regulated_customer_or_sector",
      "type": "noul",
      "instructions": "Does the message mention a regulated customer or sector such as a hospital, healthcare, bank, government, or a data protection officer?"
    },
    {
      "name": "states_launch_blocked_pending_response",
      "type": "noul",
      "instructions": "Does the message say that legal, security, or a data protection officer must receive something before they can proceed or launch?"
    },
    {
      "name": "plan_is_paid_tier",
      "type": "noul",
      "instructions": "Is the plan field set to a paid tier such as growth, pro, business, or enterprise rather than free?"
    }
  ],
  "heads": {
    "team": {
      "target": "team",
      "question_type": "choice",
      "mode": "reanchor",
      "classes": [
        "access_sso",
        "api_reliability",
        "billing",
        "security_dpa",
        "product_howto"
      ],
      "intercept": [
        0.5138,
        -0.19393,
        0.08628,
        -0.09206,
        -0.31409
      ],
      "base_scale": [
        1.67191,
        1.89376,
        1.73523,
        1.82393,
        2.00008
      ],
      "side_weights": {},
      "threshold": 0.5,
      "escalate_below_confidence": 0.55,
      "l1_penalty": 0.0
    },
    "urgent": {
      "target": "urgent",
      "question_type": "noul",
      "mode": "side_questions",
      "classes": [
        "false",
        "true"
      ],
      "intercept": 3.16989,
      "base_scale": 1.53237,
      "side_weights": {
        "mentions_go_live_deadline_within_days": 0.62486,
        "requests_dpa_toms_or_subprocessor_docs": 0.52008,
        "asks_data_retention_or_storage_location_confirmation": 0.37173,
        "mentions_regulated_customer_or_sector": 0.53746,
        "states_launch_blocked_pending_response": 0.49351,
        "plan_is_paid_tier": 1.44794
      },
      "threshold": 0.5,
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
