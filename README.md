<p align="center"><img src="assets/kestrel.png" alt="Kestrel" width="280"></p>

# kestrel-vllm

A vLLM plugin that serves **Kestrel**, a speculative-decoding drafter for Qwen3-4B built from
3 × KDA (gated linear attention with a fixed 1 MiB state per layer) + 1 × NoPE full attention. Its
acceptance stays flat on long prompts where an all-attention DSpark drafter's falls. The weights
are at [karthikb19/kestrel-qwen3-4b](https://huggingface.co/karthikb19/kestrel-qwen3-4b)
(`hf/README.md` is their model card), and the prompts τ was measured on are at
[karthikb19/kestrel-eval-prompts](https://huggingface.co/datasets/karthikb19/kestrel-eval-prompts).

## Install and serve

```bash
pip install "kestrel-vllm[vllm] @ git+https://github.com/karthikb19/kestrel-vllm"
```

vLLM finds the plugin through its `vllm.general_plugins` entry point. Nothing else needs importing:

```python
from vllm import LLM

llm = LLM(
    model="Qwen/Qwen3-4B",
    speculative_config={
        "method": "kda_nope_dspark",
        "model": "karthikb19/kestrel-qwen3-4b",
        "num_speculative_tokens": 7,
    },
)
```

The `vllm` extra pins `vllm==0.34.0` and four CUDA compiler packages at 13.5.37. A fresh resolve
picks 13.5.79, which breaks FlashInfer's JIT kernel build at engine start (`CUDA compiler and CUDA
toolkit headers are incompatible`). Installing into an existing vLLM environment? Add those pins.

Needs a CUDA GPU (the KDA kernels are Triton). Only tested on H100 with vLLM 0.34.0.

## Layout

- `src/kestrel_vllm/register.py`: the entry point; registers `KdaNopeDSparkModel` and
  `kda_nope_dspark` with vLLM.
- `src/kestrel_vllm/plugin/`, `models/`, `third_party/`: the drafter's vLLM classes, KDA kernels,
  and the KDA mixer they build on. **Synced, not edited here** (see below).
- `src/kestrel_vllm/release.py`: export checks and smoke-test scoring.
- `src/kestrel_vllm/parity.py`, `dataset.py`: parity scoring, and the eval prompts' rows.
- `infra/modal_release.py`: Modal jobs that upload the weights and the eval prompts, and
  smoke-test and parity-check the plugin.
- `hf/README.md`, `hf/dataset/README.md`: the Hugging Face model and dataset cards;
  `hf/dataset/licenses.json` and `NOTICE.md`: the eval prompts' per-row licences and credits.
- `scripts/build_dataset_notices.py`: rebuilds those two from the prompt ids (GitHub and PMC).
- `scripts/sync_from_specdec.py`: refreshes the synced code from the training repo.

## Synced code

The training repo where Kestrel was trained (private) is the source of truth for the plugin. This repo
is a release snapshot of the KDA + NoPE serving path only. `src/kestrel_vllm/SYNCED_FROM` records the
upstream commit. To refresh:

```bash
uv run --no-project python scripts/sync_from_specdec.py --src <training-repo checkout>
```

The script rewrites `spec_dec.*` module paths to `kestrel_vllm.*`. It refuses to finish if synced code
imports a `spec_dec` module that isn't shipped here. Fix bugs upstream, then sync again.

## Release

Anything that touches Hugging Face (`upload`, `dataset`, and a smoke or parity run of the HF copy)
needs a `huggingface-write` Modal secret holding a write token:

```bash
modal secret create huggingface-write HF_TOKEN=<write token>
```

1. **Smoke-test from the Volume** (before uploading). This builds a fresh `vllm==0.34.0` image,
   pip-installs this package, and serves Qwen3-4B greedily with and without Kestrel on two H100s.
   It passes if τ ≥ 2.5 and the entry point is installed. It also reports, per prompt, where
   Kestrel's greedy output first differs from the target's alone. That is report-only: bf16 verify
   passes flip near-tied argmaxes, so most replies diverge somewhere even when the drafter is
   correct.

   ```bash
   uv run modal run infra/modal_release.py::smoke --drafter volume
   ```

   Then check **parity** against the training repo's own vLLM run of the same checkpoint. This replays its
   350 bench/v1 prompts through the installed package with the same engine settings and passes if
   pooled stop-adjusted τ is within ±1%. The first run on 2026-12-08 gave 3.785 vs 3.778 (+0.19%),
   with 306 of 350 replies byte-identical and every benchmark within 0.6%:

   ```bash
   uv run modal run infra/modal_release.py::parity --drafter volume
   ```

2. **Upload** the export to a private repo. This refuses a public repo, so the published one was
   made public on the Hub after its checks passed:

   ```bash
   uv run modal run infra/modal_release.py::upload --repo-id karthikb19/kestrel-qwen3-4b
   ```

3. **Smoke-test and parity-check from Hugging Face**, end to end. Parity still reads its prompt set
   and reference from the Volume, and checks the HF files are byte-identical to the export:

   ```bash
   uv run modal run infra/modal_release.py::smoke --drafter karthikb19/kestrel-qwen3-4b
   ```

   ```bash
   uv run modal run infra/modal_release.py::parity --drafter karthikb19/kestrel-qwen3-4b
   ```

4. **Publish the eval prompts** (a CPU job) to an HF dataset. It holds the τ prompt sets
   (bench-v1, long-tau-v3, code-tau-v3) as text, one `prompts.jsonl` per set with each row's
   licence, plus the card and `NOTICE.md`. A rebuild removes any other file. Prompts whose source
   had no licence are left out (`withheld` in `licenses.json`). Without `--public` the job builds
   a private repo and refuses a public one; with it, the repo goes public after the commit:

   ```bash
   uv run modal run infra/modal_release.py::dataset --public
   ```

   Regenerate the licences and credits first if the prompt sets change. This needs the three
   prompt-set JSONs from the Volume and a logged-in `gh`:

   ```bash
   uv run python scripts/build_dataset_notices.py --sets <dir with the prompt-set JSONs>
   ```

Outputs and logs go to the `kestrel-release` Modal Volume. The target model is cached in
`kestrel-hf-cache`, so the first GPU run downloads Qwen3-4B once. Every function sets
`scaledown_window=2`; check `modal container list` after a run.

## Development

```bash
uv sync
uv run ruff format --check . && uv run ruff check .
uv run pytest
```

Tests run on CPU: the synced plugin tests, plus registration, sync, release and Modal-settings tests.

## License

Apache-2.0 (`LICENSE`), as are the Kestrel weights on Hugging Face. The eval prompts are not:
they mix sources, some non-commercial, and each row carries its own licence (see their card).
`src/kestrel_vllm/third_party/fla_dhu_reads.py` is derived from flash-linear-attention and keeps its
MIT license and copyright header.
