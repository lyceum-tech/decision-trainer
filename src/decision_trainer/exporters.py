"""Export compiled DecisionProgram JSON into standalone zero-dependency Python and TypeScript clients."""

from __future__ import annotations

import json
from pathlib import Path

from .schema import DecisionProgram


def export_python_module(program: DecisionProgram, out_path: str | Path | None = None) -> str:
    """Generate a self-contained, zero-dependency Python client (`decide.py`) for `program`."""
    prog_json = json.dumps(program.to_dict(), indent=2, ensure_ascii=False)
    code = f'''"""Auto-generated System One decision client for '{program.name}'.

Compiled with decision-trainer (zero custom model weights; pure text schema + calibrated sparse log-odds head).
Endpoint: {program.api_base} | Model: {program.model}
"""

from __future__ import annotations

import json
import math
import os
from typing import Any
import urllib.request

PROGRAM: dict[str, Any] = json.loads(r"""{prog_json}""")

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
    questions: dict[str, Any] = {{}}
    for q in PROGRAM["targets"] + PROGRAM["side_questions"]:
        entry: dict[str, Any] = {{"type": q["type"], "instructions": q["instructions"]}}
        if "criteria" in q and q["criteria"] is not None:
            entry["criteria"] = q["criteria"]
        questions[q["name"]] = entry
    return {{"model": model or PROGRAM["model"], "state": state, "questions": questions}}


def score_answers(raw_answers: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {{}}
    for q in PROGRAM["targets"]:
        name, qtype = q["name"], q["type"]
        head = PROGRAM.get("heads", {{}}).get(name)
        ans = raw_answers.get(name) or {{}}
        if qtype == "noul":
            p = _clip(float(ans.get("noul", 0.5)))
            if not head or head.get("mode") == "student":
                p_hat, thresh, esc = p, 0.5, 0.55
            else:
                z = float(head["intercept"]) + float(head["base_scale"]) * math.log(p / (1.0 - p))
                if head.get("mode") == "side_questions":
                    for s_name, w in head.get("side_weights", {{}}).items():
                        sp = _clip(float((raw_answers.get(s_name) or {{}}).get("noul", 0.5)))
                        z += float(w) * (sp - 0.5)
                p_hat = _sigmoid(z)
                thresh = float(head.get("threshold", 0.5))
                esc = float(head.get("escalate_below_confidence", 0.55))
            val = bool(p_hat >= thresh)
            conf = min(1.0, 0.5 + 0.5 * abs(p_hat - thresh) / max(thresh if not val else (1.0 - thresh), EPS))
            out[name] = {{"value": val, "probability": round(p_hat, 4), "confidence": round(conf, 4), "escalate": conf < esc}}
        else:
            labels = list(q["criteria"].keys()) if qtype == "choice" else [str(i) for i in range(len(q["criteria"]))]
            pmap = ans.get("probabilities") or {{}}
            raw_vec = [max(EPS, float(pmap.get(lbl, 0.0))) for lbl in labels]
            tot = sum(raw_vec)
            base_vec = [v / tot for v in raw_vec]
            if not head or head.get("mode") == "student":
                probs, esc = base_vec, 0.55
            else:
                b, w0 = head["intercept"], head["base_scale"]
                logits = [float(b[c]) + float(w0[c]) * math.log(_clip(base_vec[c])) for c in range(len(labels))]
                if head.get("mode") == "side_questions":
                    for s_name, w_vec in head.get("side_weights", {{}}).items():
                        sc = _clip(float((raw_answers.get(s_name) or {{}}).get("noul", 0.5))) - 0.5
                        for c in range(len(labels)):
                            logits[c] += float(w_vec[c]) * sc
                probs = _softmax(logits)
                esc = float(head.get("escalate_below_confidence", 0.55))
            best = max(range(len(labels)), key=lambda idx: probs[idx])
            conf = probs[best]
            out[name] = {{
                "value": labels[best] if qtype == "choice" else best,
                "probabilities": {{labels[i]: round(probs[i], 4) for i in range(len(labels))}},
                "confidence": round(conf, 4),
                "escalate": conf < esc,
            }}
    return out


def decide(state: Any, api_key: str | None = None, api_base: str | None = None) -> dict[str, Any]:
    key = api_key or os.environ["LYCEUM_API_KEY"]
    url = api_base or PROGRAM["api_base"]
    req = urllib.request.Request(
        url,
        data=json.dumps(build_request(state), ensure_ascii=False).encode("utf-8"),
        headers={{"Authorization": f"Bearer {{key}}", "Content-Type": "application/json"}},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as res:
        payload = json.loads(res.read().decode("utf-8"))
    return {{"decisions": score_answers(payload.get("answers") or {{}}), "usage": payload.get("usage")}}
'''
    if out_path is not None:
        Path(out_path).write_text(code, encoding="utf-8")
    return code


def export_typescript_module(program: DecisionProgram, out_path: str | Path | None = None) -> str:
    """Generate a self-contained, zero-dependency TypeScript client (`decide.ts`) for Workers/Node/Bun."""
    prog_json = json.dumps(program.to_dict(), indent=2, ensure_ascii=False)
    code = f"""// Auto-generated System One decision client for '{program.name}'.
// Compiled with decision-trainer (zero custom weights; runs on stock /v1/systemone).

export const PROGRAM = {prog_json} as const;

const EPS = 1e-6;
const clip = (p: number) => Math.min(1 - EPS, Math.max(EPS, p));
const sigmoid = (z: number) => (z >= 0 ? 1 / (1 + Math.exp(-Math.min(60, z))) : Math.exp(Math.max(-60, z)) / (1 + Math.exp(Math.max(-60, z))));

function softmax(logits: number[]): number[] {{
  const m = Math.max(...logits);
  const exps = logits.map((z) => Math.exp(Math.max(-60, z - m)));
  const sum = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / sum);
}}

export interface DecideOptions {{
  apiKey: string;
  apiBase?: string;
  model?: string;
  fetchImpl?: typeof fetch;
}}

export function buildRequest(state: unknown, model?: string) {{
  const questions: Record<string, Record<string, unknown>> = {{}};
  for (const q of [...PROGRAM.targets, ...PROGRAM.side_questions]) {{
    const entry: Record<string, unknown> = {{ type: q.type, instructions: q.instructions }};
    if ('criteria' in q && q.criteria !== undefined) entry.criteria = q.criteria;
    questions[q.name] = entry;
  }}
  return {{ model: model ?? PROGRAM.model, state, questions }};
}}

export function scoreAnswers(rawAnswers: Record<string, any>): Record<string, any> {{
  const out: Record<string, any> = {{}};
  const heads: Record<string, any> = PROGRAM.heads ?? {{}};

  for (const q of PROGRAM.targets as readonly any[]) {{
    const head = heads[q.name];
    const ans = rawAnswers[q.name] ?? {{}};

    if (q.type === 'noul') {{
      const p = clip(Number(ans.noul ?? 0.5));
      let pHat = p;
      let thresh = 0.5;
      let esc = 0.55;
      if (head && head.mode !== 'student') {{
        let z = Number(head.intercept) + Number(head.base_scale) * Math.log(p / (1 - p));
        if (head.mode === 'side_questions') {{
          for (const [sName, w] of Object.entries(head.side_weights ?? {{}})) {{
            const sp = clip(Number(rawAnswers[sName]?.noul ?? 0.5));
            z += Number(w) * (sp - 0.5);
          }}
        }}
        pHat = sigmoid(z);
        thresh = Number(head.threshold ?? 0.5);
        esc = Number(head.escalate_below_confidence ?? 0.55);
      }}
      const value = pHat >= thresh;
      const conf = Math.min(1, 0.5 + (0.5 * Math.abs(pHat - thresh)) / Math.max(value ? 1 - thresh : thresh, EPS));
      out[q.name] = {{
        value,
        probability: Number(pHat.toFixed(4)),
        confidence: Number(conf.toFixed(4)),
        escalate: conf < esc,
      }};
    }} else {{
      const labels = q.type === 'choice' ? Object.keys(q.criteria) : q.criteria.map((_: unknown, i: number) => String(i));
      const pmap = ans.probabilities ?? {{}};
      const rawVec = labels.map((lbl: string) => Math.max(EPS, Number(pmap[lbl] ?? 0)));
      const tot = rawVec.reduce((a: number, b: number) => a + b, 0);
      const baseVec = rawVec.map((v: number) => v / tot);
      let probs = baseVec;
      let esc = 0.55;
      if (head && head.mode !== 'student') {{
        const logits = labels.map((_: string, c: number) => Number(head.intercept[c]) + Number(head.base_scale[c]) * Math.log(clip(baseVec[c])));
        if (head.mode === 'side_questions') {{
          for (const [sName, wVec] of Object.entries(head.side_weights ?? {{}}) as [string, number[]][]) {{
            const sc = clip(Number(rawAnswers[sName]?.noul ?? 0.5)) - 0.5;
            for (let c = 0; c < labels.length; c++) logits[c] += Number(wVec[c]) * sc;
          }}
        }}
        probs = softmax(logits);
        esc = Number(head.escalate_below_confidence ?? 0.55);
      }}
      let best = 0;
      for (let i = 1; i < probs.length; i++) if (probs[i] > probs[best]) best = i;
      const conf = probs[best];
      const probObj: Record<string, number> = {{}};
      labels.forEach((lbl: string, i: number) => {{ probObj[lbl] = Number(probs[i].toFixed(4)); }});
      out[q.name] = {{
        value: q.type === 'choice' ? labels[best] : best,
        probabilities: probObj,
        confidence: Number(conf.toFixed(4)),
        escalate: conf < esc,
      }};
    }}
  }}
  return out;
}}

export async function decide(state: unknown, opts: DecideOptions) {{
  const fetchFn = opts.fetchImpl ?? fetch;
  const res = await fetchFn(opts.apiBase ?? PROGRAM.api_base, {{
    method: 'POST',
    headers: {{ Authorization: `Bearer ${{opts.apiKey}}`, 'Content-Type': 'application/json' }},
    body: JSON.stringify(buildRequest(state, opts.model)),
  }});
  if (!res.ok) throw new Error(`System One ${{res.status}}: ${{(await res.text()).slice(0, 200)}}`);
  const payload = (await res.json()) as {{ answers?: Record<string, any>; usage?: Record<string, number> }};
  return {{ decisions: scoreAnswers(payload.answers ?? {{}}), usage: payload.usage }};
}}
"""
    if out_path is not None:
        Path(out_path).write_text(code, encoding="utf-8")
    return code
