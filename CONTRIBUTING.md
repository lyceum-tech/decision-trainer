# Contributing

Thanks for helping improve `decision-trainer`.

## Design invariants

1. **Zero runtime dependencies.** Everything under `src/decision_trainer/` and every exported `decide.py` or `decide.ts` client must run on the standard library alone (Python 3.11+ or Node 18+ / modern runtimes).
2. **Strict `train` / `val` / `test` separation.** Teacher reflection (`criteria` edits and `side_questions` proposals) may inspect `train` failures only. Hyperparameter and L1 weight selection use `val` only. Never inspect `test` examples when proposing or selecting prompts.
3. **Zero customer data.** Public datasets under `examples/` must stay 100% synthetic and free of personal or proprietary records.
4. **No secrets in code or fixtures.** Never commit API keys (`lk_...`, `sk-...`) or raw response caches (`.decision_cache/`).

## Local checks

```bash
python3 -m pip install -e .
python3 -m unittest discover -s tests -v
```

All contributions are licensed under [Apache 2.0](LICENSE).
