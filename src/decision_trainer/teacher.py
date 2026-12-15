"""Opus 5.5 teacher & reflection adapters for text-level decision model compilation.

Supports:
1. `claude-code`: local `claude -p --model opus` CLI (zero separate API key needed for Claude Code users).
2. `anthropic`: Anthropic Messages API (`ANTHROPIC_API_KEY`, default `claude-opus-5-5`).
3. `openrouter`: OpenRouter Chat Completions (`OPENROUTER_API_KEY`, default `anthropic/claude-opus-5.5`).
4. `lyceum`: EU-hosted OpenAI-compatible teacher (`LYCEUM_API_KEY`, default `moonshotai/kimi-k3.1-pro`)
   when training inputs cannot leave European data centres even at compile time.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
from typing import Any, Callable
import urllib.request

from .schema import DatasetExample, DecisionProgram, QuestionSpec


def _extract_json_block(text: str) -> Any:
    """Extract the outermost JSON object or array from an LLM response."""
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", text).strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    for start_char, end_char in (("{", "}"), ("[", "]")):
        s = cleaned.find(start_char)
        e = cleaned.rfind(end_char)
        if s != -1 and e != -1 and e > s:
            try:
                return json.loads(cleaned[s : e + 1])
            except json.JSONDecodeError:
                continue
    return json.loads(cleaned)


class TeacherLM:
    """Reflection and gold-labelling teacher LM (defaults to Claude Opus 5.5)."""

    def __init__(
        self,
        backend: str = "auto",
        model: str | None = None,
        api_key: str | None = None,
        custom_fn: Callable[[str, str], str] | None = None,
    ) -> None:
        self.custom_fn = custom_fn
        self.backend, self.model, self.api_key = self._resolve_backend(backend, model, api_key)

    @staticmethod
    def _resolve_backend(backend: str, model: str | None, api_key: str | None) -> tuple[str, str, str]:
        if backend == "custom":
            return "custom", model or "custom", ""

        if backend in ("auto", "anthropic") and (api_key or os.environ.get("ANTHROPIC_API_KEY")):
            return "anthropic", model or "claude-opus-5-5", api_key or os.environ["ANTHROPIC_API_KEY"]

        if backend in ("auto", "openrouter") and (api_key or os.environ.get("OPENROUTER_API_KEY")):
            return "openrouter", model or "anthropic/claude-opus-5.5", api_key or os.environ["OPENROUTER_API_KEY"]

        if backend in ("auto", "claude-code") and shutil.which("claude"):
            return "claude-code", model or "opus", ""

        if backend in ("auto", "lyceum") and (api_key or os.environ.get("LYCEUM_API_KEY")):
            return (
                "lyceum",
                model or "moonshotai/kimi-k3.1-pro",
                api_key or os.environ["LYCEUM_API_KEY"],
            )

        if backend == "auto":
            raise RuntimeError(
                "No teacher LM configured. Set ANTHROPIC_API_KEY (Claude Opus 5.5), OPENROUTER_API_KEY, "
                "install Claude Code (`claude`), or pass --teacher lyceum with LYCEUM_API_KEY."
            )
        return backend, model or "claude-opus-5-5", api_key or ""

    def complete(self, system_prompt: str, user_prompt: str) -> str:
        if self.custom_fn is not None:
            return self.custom_fn(system_prompt, user_prompt)

        if self.backend == "claude-code":
            full_prompt = f"{system_prompt}\n\n{user_prompt}"
            proc = subprocess.run(
                ["claude", "-p", "--model", self.model, full_prompt],
                capture_output=True,
                text=True,
                timeout=180,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"claude -p failed ({proc.returncode}): {proc.stderr[:300]}")
            return proc.stdout.strip()

        if self.backend == "anthropic":
            body = json.dumps(
                {
                    "model": self.model,
                    "max_tokens": 4096,
                    "temperature": 0.2,
                    "system": system_prompt,
                    "messages": [{"role": "user", "content": user_prompt}],
                }
            ).encode("utf-8")
            req = urllib.request.Request(
                "https://api.anthropic.com/v1/messages",
                data=body,
                headers={
                    "x-api-key": self.api_key,
                    "anthropic-version": "2023-06-01",
                    "content-type": "application/json",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=120) as res:
                data = json.loads(res.read().decode("utf-8"))
                blocks = data.get("content") or []
                return "\n".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()

        # OpenAI-compatible (`openrouter` or `lyceum`)
        url = (
            "https://openrouter.ai/api/v1/chat/completions"
            if self.backend == "openrouter"
            else "https://api.lyceum.technology/openai/v1/chat/completions"
        )
        body = json.dumps(
            {
                "model": self.model,
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as res:
            data = json.loads(res.read().decode("utf-8"))
            return str(data["choices"][0]["message"]["content"]).strip()

    def propose_criteria_edits(
        self,
        program: DecisionProgram,
        failure_cases: list[dict[str, Any]],
    ) -> list[QuestionSpec]:
        """Ask Opus 5.5 to sharpen target `instructions` and `criteria` boundaries from failures."""
        sys_prompt = (
            "You optimize System One decision models (like Cloudflare Clef) purely at the text level. "
            "A System One model answers in a single forward pass with zero Chain-of-Thought output tokens. "
            "Your job is to sharpen the target question's `instructions` and `criteria` descriptions so class "
            "boundaries are concrete, mutually exclusive, and anchored to observable facts in `state`. "
            "Keep descriptions concise (under 35 words per option). Never rename target question names or option keys. "
            "Return ONLY valid JSON: {\"targets\": [{\"name\": ..., \"type\": ..., \"instructions\": ..., \"criteria\": ...}]}."
        )
        user_prompt = json.dumps(
            {
                "current_targets": [t.to_dict() for t in program.targets],
                "sample_failures": failure_cases[:18],
            },
            indent=2,
            ensure_ascii=False,
        )
        raw = self.complete(sys_prompt, user_prompt)
        parsed = _extract_json_block(raw)
        out: list[QuestionSpec] = []
        by_name = {q["name"]: q for q in parsed.get("targets", [])}
        for orig in program.targets:
            cand = by_name.get(orig.name)
            if not cand:
                out.append(orig)
                continue
            spec = QuestionSpec(
                name=orig.name,
                type=orig.type,
                instructions=str(cand.get("instructions") or orig.instructions),
                criteria=cand.get("criteria", orig.criteria),
            )
            # Ensure choice option keys never drift
            if orig.type == "choice":
                assert isinstance(orig.criteria, dict)
                if not isinstance(spec.criteria, dict) or set(spec.criteria.keys()) != set(orig.criteria.keys()):
                    spec.criteria = orig.criteria
            elif orig.type == "score":
                assert isinstance(orig.criteria, list)
                if not isinstance(spec.criteria, list) or len(spec.criteria) != len(orig.criteria):
                    spec.criteria = orig.criteria
            spec.validate()
            out.append(spec)
        return out

    def propose_side_questions(
        self,
        program: DecisionProgram,
        failure_cases: list[dict[str, Any]],
        max_new: int = 8,
    ) -> list[QuestionSpec]:
        """Ask Opus 5.5 to invent atomic yes/no `noul` side questions that disambiguate failures."""
        existing_names = {q.name for q in program.targets} | {sq.name for sq in program.side_questions}
        sys_prompt = (
            "You are compiling a System One decision model using the SideQuestions method. "
            "System One models read `state` once and score up to 32 parallel questions with zero reasoning tokens. "
            "Because the model cannot think step by step, it misses multi-signal or deceptive inputs when asked only "
            "the high-level target question. Inspect the misclassified examples below and propose atomic yes/no (`noul`) "
            "side questions about concrete, directly observable clues in `state` that separate the confused classes. "
            "A sparse L1 logistic regression will fit weights across your side questions and drop any that add nothing.\n"
            "Rules:\n"
            f"1. Propose at most {max_new} side questions.\n"
            "2. Each question MUST be `type: \"noul\"` with a short snake_case `name` (e.g. `mentions_saml_or_login_lockout`) "
            "and a crisp 1-sentence `instructions` question ending in `?`.\n"
            "3. Ask about surface evidence present in `state`, never vague composite judgments.\n"
            "4. Return ONLY valid JSON: {\"side_questions\": [{\"name\": \"...\", \"instructions\": \"...\"}]}."
        )
        user_prompt = json.dumps(
            {
                "targets": [t.to_dict() for t in program.targets],
                "existing_side_questions": [sq.to_dict() for sq in program.side_questions],
                "failure_cases": failure_cases[:20],
            },
            indent=2,
            ensure_ascii=False,
        )
        raw = self.complete(sys_prompt, user_prompt)
        parsed = _extract_json_block(raw)
        added: list[QuestionSpec] = []
        for item in parsed.get("side_questions", []):
            raw_name = re.sub(r"[^a-zA-Z0-9_]", "_", str(item.get("name", "")).strip().lower()).strip("_")
            instr = str(item.get("instructions", "")).strip()
            if not raw_name or not instr or raw_name in existing_names:
                continue
            existing_names.add(raw_name)
            added.append(QuestionSpec(name=raw_name, type="noul", instructions=instr))
            if len(added) >= max_new:
                break
        return added

    def label_examples(
        self,
        targets: list[QuestionSpec],
        raw_states: list[Any],
    ) -> list[DatasetExample]:
        """Bootstrap gold labels + 1-line rationales on unlabelled states using Opus 5.5."""
        sys_prompt = (
            "You are generating gold-standard evaluation labels and 1-sentence rationales for a decision dataset. "
            "For each input item, return the exact answer for every target question (`true`/`false` for `noul`, "
            "one exact option key for `choice`, or integer level index 0..L-1 for `score`) plus a brief `rationale`. "
            "Return ONLY valid JSON: {\"labels\": [{\"index\": 0, \"expected\": {...}, \"rationale\": \"...\"}]}."
        )
        out: list[DatasetExample] = []
        batch_size = 15
        for start in range(0, len(raw_states), batch_size):
            chunk = raw_states[start : start + batch_size]
            user_prompt = json.dumps(
                {
                    "targets": [t.to_dict() for t in targets],
                    "items": [{"index": i, "state": st} for i, st in enumerate(chunk)],
                },
                indent=2,
                ensure_ascii=False,
            )
            parsed = _extract_json_block(self.complete(sys_prompt, user_prompt))
            by_idx = {int(row["index"]): row for row in parsed.get("labels", [])}
            for i, st in enumerate(chunk):
                gidx = start + i
                row = by_idx.get(i, {})
                split = "train" if (gidx % 5 in (0, 1)) else ("val" if gidx % 5 == 2 else "test")
                out.append(
                    DatasetExample(
                        id=f"item_{gidx:04d}",
                        state=st,
                        expected=dict(row.get("expected") or {}),
                        split=split,  # type: ignore[arg-type]
                        rationale=str(row.get("rationale") or ""),
                    )
                )
        return out
