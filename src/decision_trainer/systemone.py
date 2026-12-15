"""Resilient System One API client (`POST /v1/systemone`) with caching, retries, and cost metering."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import statistics
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from .schema import DecisionProgram

# Published USD prices per 1M input tokens on Lyceum (output tokens are $0.00)
MODEL_USD_PER_1M: dict[str, float] = {
    "cloudflare/clef-flash": 0.05,
    "cloudflare/clef": 0.24,
}

RETRYABLE_HTTP_CODES = {429, 502, 503, 504}


def resolve_api_key(
    api_key: str | None = None,
    api_key_file: str | Path | None = None,
) -> str:
    """Resolve a System One Bearer key from explicit arg, secret file, env vars, or ~/.lyceum/config.json."""
    if api_key and api_key.strip():
        return api_key.strip()
    if api_key_file:
        val = Path(api_key_file).expanduser().read_text(encoding="utf-8").strip()
        if val:
            return val
    for env_name in ("LYCEUM_API_KEY", "CLEF_API_KEY", "SYSTEMONE_API_KEY"):
        val = os.environ.get(env_name, "").strip()
        if val:
            return val
    cfg = Path("~/.lyceum/config.json").expanduser()
    if cfg.exists():
        try:
            data = json.loads(cfg.read_text(encoding="utf-8"))
            for field_name in ("api_key", "token", "access_token"):
                val = str(data.get(field_name) or "").strip()
                if val.startswith("lk_"):
                    return val
        except Exception:
            pass
    raise RuntimeError(
        "No System One API key found. Set LYCEUM_API_KEY='lk_...' (from https://dashboard.lyceum.technology) "
        "or pass --api-key / --api-key-file."
    )


@dataclass
class BatchTelemetry:
    calls: int = 0
    cache_hits: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    latencies_ms: list[float] | None = None

    def summary(self, model: str, price_per_1m: float | None = None) -> dict[str, Any]:
        lats = sorted(self.latencies_ms or [])
        rate = price_per_1m if price_per_1m is not None else MODEL_USD_PER_1M.get(model.lower(), 0.05)
        total_usd = (self.input_tokens / 1_000_000.0) * rate
        n_total = max(1, self.calls + self.cache_hits)
        avg_tokens = self.input_tokens / max(1, self.calls) if self.calls else 0.0
        cost_per_10k = (avg_tokens * 10_000 / 1_000_000.0) * rate
        return {
            "calls": self.calls,
            "cache_hits": self.cache_hits,
            "total_items": n_total if (self.calls or self.cache_hits) else 0,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "avg_input_tokens": round(avg_tokens, 1),
            "p50_latency_ms": round(statistics.median(lats), 1) if lats else 0.0,
            "p95_latency_ms": round(lats[int(0.95 * (len(lats) - 1))], 1) if lats else 0.0,
            "total_cost_usd": round(total_usd, 6),
            "est_cost_per_10k_usd": round(cost_per_10k, 4),
        }


class SystemOneClient:
    """HTTP client for POST /v1/systemone with content-addressed disk cache and concurrency."""

    def __init__(
        self,
        api_key: str | None = None,
        api_base: str = "https://api.lyceum.technology/v1/systemone",
        cache_dir: str | Path | None = ".decision_cache",
        timeout_s: float = 30.0,
        max_retries: int = 3,
        max_workers: int = 8,
        transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.api_base = api_base
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.max_workers = max_workers
        self.transport = transport
        self._api_key = api_key
        self.cache_path = Path(cache_dir) if cache_dir else None
        if self.cache_path:
            self.cache_path.mkdir(parents=True, exist_ok=True)

    def _key(self) -> str:
        if self._api_key:
            return self._api_key
        self._api_key = resolve_api_key()
        return self._api_key

    def _cache_file(self, payload: dict[str, Any]) -> Path | None:
        if not self.cache_path:
            return None
        canonical = json.dumps({"api_base": self.api_base, "payload": payload}, sort_keys=True, ensure_ascii=False)
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return self.cache_path / f"{digest}.json"

    def call_raw(self, payload: dict[str, Any]) -> tuple[dict[str, Any], float, bool]:
        """Send one System One request. Returns (response_dict, latency_ms, from_cache)."""
        cfile = self._cache_file(payload)
        if cfile and cfile.exists():
            try:
                cached = json.loads(cfile.read_text(encoding="utf-8"))
                return cached["response"], float(cached.get("latency_ms", 0.0)), True
            except Exception:
                pass

        if self.transport is not None:
            t0 = time.perf_counter()
            resp = self.transport(payload)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if cfile:
                cfile.write_text(json.dumps({"response": resp, "latency_ms": dt_ms}), encoding="utf-8")
            return resp, dt_ms, False

        body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers = {
            "Authorization": f"Bearer {self._key()}",
            "Content-Type": "application/json",
            "User-Agent": "lyceum-decision-trainer/0.1.0",
        }

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            req = urllib.request.Request(self.api_base, data=body_bytes, headers=headers, method="POST")
            t0 = time.perf_counter()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as res:
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    parsed = json.loads(res.read().decode("utf-8"))
                    if cfile:
                        cfile.write_text(
                            json.dumps({"response": parsed, "latency_ms": dt_ms}, ensure_ascii=False),
                            encoding="utf-8",
                        )
                    return parsed, dt_ms, False
            except urllib.error.HTTPError as err:
                err_body = err.read().decode("utf-8", errors="ignore")
                if err.code in RETRYABLE_HTTP_CODES and attempt < self.max_retries:
                    time.sleep(min(8.0, 0.5 * (2**attempt)))
                    last_err = RuntimeError(f"System One HTTP {err.code}: {err_body[:240]}")
                    continue
                raise RuntimeError(f"System One HTTP {err.code}: {err_body[:300]}") from err
            except Exception as err:
                if attempt < self.max_retries:
                    time.sleep(min(8.0, 0.5 * (2**attempt)))
                    last_err = err
                    continue
                raise RuntimeError(f"System One request failed: {err}") from err

        raise RuntimeError(f"System One request exhausted retries: {last_err}")

    def run_program_batch(
        self,
        program: DecisionProgram,
        states: list[Any],
        include_all_sides: bool = False,
    ) -> tuple[list[dict[str, Any]], BatchTelemetry]:
        """Evaluate a list of states concurrently against `program`."""
        n = len(states)
        answers_out: list[dict[str, Any]] = [{} for _ in range(n)]
        telemetry = BatchTelemetry(latencies_ms=[])
        assert telemetry.latencies_ms is not None

        payloads = [program.build_request(st, include_all_sides=include_all_sides) for st in states]

        with ThreadPoolExecutor(max_workers=min(self.max_workers, max(1, n))) as pool:
            fut_to_idx = {pool.submit(self.call_raw, payloads[i]): i for i in range(n)}
            for fut in as_completed(fut_to_idx):
                idx = fut_to_idx[fut]
                resp, dt_ms, cached = fut.result()
                answers_out[idx] = dict(resp.get("answers") or {})
                usage = resp.get("usage") or {}
                in_tok = int(usage.get("input_tokens") or 0)
                out_tok = int(usage.get("output_tokens") or 0)
                if cached:
                    telemetry.cache_hits += 1
                    # Keep token counts reflective of single-run execution cost
                    telemetry.input_tokens += in_tok
                    telemetry.output_tokens += out_tok
                    if dt_ms > 0:
                        telemetry.latencies_ms.append(dt_ms)
                else:
                    telemetry.calls += 1
                    telemetry.input_tokens += in_tok
                    telemetry.output_tokens += out_tok
                    telemetry.latencies_ms.append(dt_ms)

        return answers_out, telemetry
