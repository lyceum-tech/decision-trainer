"""Auto-generated System One decision client for 'customer_qualification'.

Compiled with decision-trainer (zero custom model weights; pure text schema + calibrated sparse log-odds head).
Endpoint: https://api.lyceum.technology/v1/systemone | Model: cloudflare/clef-flash
"""

from __future__ import annotations

import json
import math
import os
from typing import Any
import urllib.request

PROGRAM: dict[str, Any] = json.loads(r"""{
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
}""")

EPS = 1e-6


def _clip(p: float) -> float:
    return min(1.0 - EPS, max(EPS, float(p)))


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-min(60.0, z))) if z >= 0 else math.exp(max(-60.0, z)) / (1.0 + math.exp(max(-60.0, z)))


def _softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(max(-60.0, z - m)) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def build_request(state: Any, model: str | None = None) -> dict[str, Any]:
    questions: dict[str, Any] = {}
    for q in PROGRAM["targets"] + PROGRAM["side_questions"]:
        entry: dict[str, Any] = {"type": q["type"], "instructions": q["instructions"]}
        if "criteria" in q and q["criteria"] is not None:
            entry["criteria"] = q["criteria"]
        questions[q["name"]] = entry
    return {"model": model or PROGRAM["model"], "state": state, "questions": questions}


def score_answers(raw_answers: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for q in PROGRAM["targets"]:
        name, qtype = q["name"], q["type"]
        head = PROGRAM.get("heads", {}).get(name)
        ans = raw_answers.get(name) or {}
        if qtype == "noul":
            p = _clip(float(ans.get("noul", 0.5)))
            if not head or head.get("mode") == "student":
                p_hat, thresh, esc = p, 0.5, 0.55
            else:
                z = float(head["intercept"]) + float(head["base_scale"]) * math.log(p / (1.0 - p))
                if head.get("mode") == "side_questions":
                    for s_name, w in head.get("side_weights", {}).items():
                        sp = _clip(float((raw_answers.get(s_name) or {}).get("noul", 0.5)))
                        z += float(w) * (sp - 0.5)
                p_hat = _sigmoid(z)
                thresh = float(head.get("threshold", 0.5))
                esc = float(head.get("escalate_below_confidence", 0.55))
            val = bool(p_hat >= thresh)
            conf = min(1.0, 0.5 + 0.5 * abs(p_hat - thresh) / max(thresh if not val else (1.0 - thresh), EPS))
            out[name] = {"value": val, "probability": round(p_hat, 4), "confidence": round(conf, 4), "escalate": conf < esc}
        else:
            labels = list(q["criteria"].keys()) if qtype == "choice" else [str(i) for i in range(len(q["criteria"]))]
            pmap = ans.get("probabilities") or {}
            raw_vec = [max(EPS, float(pmap.get(lbl, 0.0))) for lbl in labels]
            tot = sum(raw_vec)
            base_vec = [v / tot for v in raw_vec]
            if not head or head.get("mode") == "student":
                probs, esc = base_vec, 0.55
            else:
                b, w0 = head["intercept"], head["base_scale"]
                logits = [float(b[c]) + float(w0[c]) * math.log(_clip(base_vec[c])) for c in range(len(labels))]
                if head.get("mode") == "side_questions":
                    for s_name, w_vec in head.get("side_weights", {}).items():
                        sc = _clip(float((raw_answers.get(s_name) or {}).get("noul", 0.5))) - 0.5
                        for c in range(len(labels)):
                            logits[c] += float(w_vec[c]) * sc
                probs = _softmax(logits)
                esc = float(head.get("escalate_below_confidence", 0.55))
            best = max(range(len(labels)), key=lambda idx: probs[idx])
            conf = probs[best]
            out[name] = {
                "value": labels[best] if qtype == "choice" else best,
                "probabilities": {labels[i]: round(probs[i], 4) for i in range(len(labels))},
                "confidence": round(conf, 4),
                "escalate": conf < esc,
            }
    return out


def decide(state: Any, api_key: str | None = None, api_base: str | None = None) -> dict[str, Any]:
    key = api_key or os.environ["LYCEUM_API_KEY"]
    url = api_base or PROGRAM["api_base"]
    req = urllib.request.Request(
        url,
        data=json.dumps(build_request(state), ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as res:
        payload = json.loads(res.read().decode("utf-8"))
    return {"decisions": score_answers(payload.get("answers") or {}), "usage": payload.get("usage")}
