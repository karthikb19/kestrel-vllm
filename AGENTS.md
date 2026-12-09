# Repository guide

Release repo for Kestrel's vLLM plugin. The synced code comes from the (private) training repo, which is the source of truth.

- Never edit `src/kestrel_vllm/{plugin,models,third_party}/` or `tests/synced/` by hand: fix upstream, then run
  `scripts/sync_from_specdec.py`. Hand-written code is `register.py`, `release.py`, `infra/`, `scripts/` and `tests/*.py`.
- Use `uv`: `uv sync`, `uv run pytest`, `uv run ruff format --check .`, `uv run ruff check .`.
- Tests stay CPU-only, offline and fast. GPU work runs on Modal (`infra/modal_release.py`), with a hard `timeout`
  and `scaledown_window=SCALEDOWN_WINDOW_S` (2 s) on every function. Check `modal container list` after each run.
- Ask before any GPU run or any upload to Hugging Face.
