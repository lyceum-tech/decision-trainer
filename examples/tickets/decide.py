"""Auto-generated System One decision client for 'support_ticket_triage'.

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
