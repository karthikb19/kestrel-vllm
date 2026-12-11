"""Modal jobs for the release: upload Kestrel's weights to a private HF repo, then smoke-test them.

    uv run modal run infra/modal_release.py::upload --repo-id karthikb19/kestrel-qwen3-4b
    uv run modal run infra/modal_release.py::smoke --drafter karthikb19/kestrel-qwen3-4b
    uv run modal run infra/modal_release.py::smoke --drafter volume
    uv run modal run infra/modal_release.py::parity --drafter karthikb19/kestrel-qwen3-4b
    uv run modal run infra/modal_release.py::parity --drafter volume
    uv run modal run infra/modal_release.py::dataset

`upload` copies the vLLM export from the `specdec-runs` Volume (read-only) and `hf/README.md` in
one commit, and refuses a repo that is public. `smoke` installs this package into a fresh
`vllm==0.34.0` image (so vLLM loads it through its entry point, nothing else of ours), serves
Qwen3-4B greedily with and without Kestrel on two GPUs, checks τ, and reports where outputs fork.
`--drafter volume` serves the Volume's export instead of the HF repo, to test before uploading.
`parity` replays the bench/v1 set (350 prompts) through the installed package with the reference
run's engine settings, and compares stop-adjusted τ, paired by prompt, with the training repo's
own vLLM run of the same checkpoint (±1% pooled). Its prompt set, reference and weight hashes come
from the Volume, and the served files must match the export byte for byte. `dataset` publishes the
τ prompt sets' prompts (text only, each with its licence) to an HF dataset, private unless
`--public`. The training Volume is always mounted read-only, and the `huggingface-write` secret
(`HF_TOKEN`) is attached only when a job touches HF.
"""

import io
import os
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import NamedTuple

import modal

from kestrel_vllm.dataset import DEFAULT_DATASET
from kestrel_vllm.parity import ParityReport
from kestrel_vllm.release import (
    ACCEPTED_METRIC,
    DRAFTS_METRIC,
    RELEASE_FILES,
    SMOKE_PROMPTS,
    TARGET,
    TARGET_REVISION,
    Generation,
    Mode,
    check_export,
    counter,
    render_model_card,
    smoke_report,
)

APP_NAME = "kestrel-release"
ROOT = Path(__file__).resolve().parents[1]
MODEL_CARD = ROOT / "hf" / "README.md"
DATASET_CARD = ROOT / "hf" / "dataset" / "README.md"
DATASET_NOTICE = ROOT / "hf" / "dataset" / "NOTICE.md"
DATASET_LICENSES = ROOT / "hf" / "dataset" / "licenses.json"
VLLM_VERSION = "0.34.0"
# The CUDA compilers in the last image that served Kestrel; 13.5.79 breaks flashinfer's JIT build.
CUDA_COMPILER_PINS = (
    "nvidia-cuda-nvcc==13.5.37",
    "nvidia-cuda-crt==13.5.37",
    "nvidia-nvvm==13.5.37",
    "nvidia-nvjitlink==13.5.37",
)
# Modal's minimum. The default keeps a finished container warm, and billing, for 60 s.
SCALEDOWN_WINDOW_S = 2
# ~1 GB of weights; the upload is network-bound.
UPLOAD_TIMEOUT_S = 30 * 60
# Model load, graph capture and 16 x 256 greedy tokens take a few minutes; this is the hard cap.
SMOKE_TIMEOUT_S = 30 * 60
# Decodes and re-encodes 814 prompts and uploads ~25 MB of text.
DATASET_TIMEOUT_S = 15 * 60
# Reference: 134 s engine build + 20 s decode for 350 prompts; this is the hard cap.
PARITY_TIMEOUT_S = 20 * 60
# The GPU every served τ was measured on; a smaller one would add a second variable.
GPU = "H100!"
MAX_MODEL_LEN = 4096
MAX_NEW_TOKENS = 256

RUNS_MOUNT = "/specdec-runs"
HF_CACHE_MOUNT = "/hf-cache"
RESULTS_MOUNT = "/results"
# The union uniform checkpoint (2 epochs, step 25224), exported for vLLM by the training repo.
EXPORT = "r1/vllm-bench/drafters/D/u2-kdanope-k128-1203-D-k128-kda-nope-step25224"
VOLUME_SOURCE = "volume"
DRAFTER_DIR = "/tmp/kestrel"
PLUGIN_GROUP = "vllm.general_plugins"
PLUGIN_NAME = "kestrel_kda_nope"

app = modal.App(APP_NAME)
specdec_runs = modal.Volume.from_name("specdec-runs")
# Our own cache, so a run needs nothing from the training Volume unless a source is `volume`.
hf_cache = modal.Volume.from_name("kestrel-hf-cache", create_if_missing=True)
results = modal.Volume.from_name("kestrel-release", create_if_missing=True)
# Attached per call (`with_options`), so a run that needs no token works before the secret exists.
hf_write = modal.Secret.from_name("huggingface-write")

upload_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install("huggingface-hub>=1.0", "pydantic>=2.10", "tokenizers>=0.22")
    .env({"HF_HOME": HF_CACHE_MOUNT})
    .add_local_python_source("kestrel_vllm")
)
# Installed as a wheel from this checkout, like a user would: vLLM finds it by entry point only.
vllm_image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(f"vllm=={VLLM_VERSION}", *CUDA_COMPILER_PINS, "huggingface-hub>=1.0")
    .env({"HF_HOME": HF_CACHE_MOUNT})
    .add_local_file(ROOT / "pyproject.toml", "/opt/kestrel-vllm/pyproject.toml", copy=True)
    .add_local_file(ROOT / "README.md", "/opt/kestrel-vllm/README.md", copy=True)
    .add_local_file(ROOT / "LICENSE", "/opt/kestrel-vllm/LICENSE", copy=True)
    .add_local_dir(
        ROOT / "src", "/opt/kestrel-vllm/src", copy=True, ignore=["**/__pycache__", "**/*.pyc"]
    )
    .run_commands("pip install --no-deps /opt/kestrel-vllm")
)


def stamp() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


@app.function(
    image=upload_image,
    cpu=2.0,
    memory=4096,
    timeout=UPLOAD_TIMEOUT_S,
    scaledown_window=SCALEDOWN_WINDOW_S,
    volumes={RUNS_MOUNT: specdec_runs.read_only(), RESULTS_MOUNT: results},
)
def upload_weights(repo_id: str, model_card: str) -> str:
    from huggingface_hub import CommitOperationAdd, HfApi

    export = Path(RUNS_MOUNT) / EXPORT
    check_export(export)
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    if not api.repo_info(repo_id).private:
        raise RuntimeError(f"{repo_id} is public; make it private on the Hub first")
    operations = [CommitOperationAdd(name, str(export / name)) for name in RELEASE_FILES]
    operations.append(CommitOperationAdd("README.md", model_card.encode()))
    commit = api.create_commit(
        repo_id, operations=operations, commit_message=f"Kestrel weights from specdec-runs:{EXPORT}"
    )
    log = Path(RESULTS_MOUNT) / "upload" / f"{stamp()}.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(f"repo {repo_id}\ncommit {commit.oid}\nsource specdec-runs:{EXPORT}\n")
    results.commit()
    return f"{commit.commit_url}\nlog kestrel-release:{log.relative_to(RESULTS_MOUNT)}"


@app.function(
    image=upload_image,
    cpu=2.0,
    memory=8192,
    timeout=DATASET_TIMEOUT_S,
    scaledown_window=SCALEDOWN_WINDOW_S,
    volumes={
        RUNS_MOUNT: specdec_runs.read_only(),
        HF_CACHE_MOUNT: hf_cache,
        RESULTS_MOUNT: results,
    },
)
def build_dataset(repo_id: str, card: str, notice: str, licenses_json: str, public: bool) -> str:
    """Every prompt set's prompts as text with their licences, in one commit that drops every other
    file; with `public`, the repo is made public only after that commit lands."""
    from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi, hf_hub_download
    from tokenizers import Tokenizer

    from kestrel_vllm.dataset import (
        ROWS_FILE,
        SETS,
        RowLicenses,
        check_set,
        plan_visibility,
        repo_path,
        rows_for,
        rows_jsonl,
    )
    from kestrel_vllm.plugin.tau_check import TauPromptSet

    licenses = RowLicenses.model_validate_json(licenses_json)

    runs = Path(RUNS_MOUNT)
    tokenizer = Tokenizer.from_file(
        hf_hub_download(TARGET, "tokenizer.json", revision=TARGET_REVISION)
    )

    def decode(ids: Sequence[int]) -> str:
        return tokenizer.decode(list(ids), skip_special_tokens=False)

    def encode(text: str) -> list[int]:
        return tokenizer.encode(text, add_special_tokens=False).ids

    files: dict[str, bytes] = {"README.md": card.encode(), "NOTICE.md": notice.encode()}
    counts = []
    for eval_set in SETS:
        prompt_set = TauPromptSet.model_validate_json((runs / eval_set.prompts_path).read_bytes())
        check_set(eval_set.name, prompt_set)
        rows = rows_for(prompt_set, decode, encode, licenses)
        files[repo_path(eval_set.name, ROWS_FILE)] = rows_jsonl(rows).encode()
        counts.append(f"{eval_set.name}: {len(rows)}")
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(repo_id, repo_type="dataset", private=True, exist_ok=True)
    flip = plan_visibility(
        repo_id, public, bool(api.repo_info(repo_id, repo_type="dataset").private)
    )
    stale = [
        f
        for f in api.list_repo_files(repo_id, repo_type="dataset")
        if f not in files and f != ".gitattributes"
    ]
    commit = api.create_commit(
        repo_id,
        repo_type="dataset",
        operations=[CommitOperationDelete(f) for f in stale]
        + [CommitOperationAdd(name, data) for name, data in files.items()],
        commit_message="Kestrel eval prompts (text only, per-row licences) from specdec-runs",
    )
    if flip:
        api.update_repo_settings(repo_id, repo_type="dataset", private=False)
    visibility = "public" if public else "private"
    log = Path(RESULTS_MOUNT) / "dataset" / f"{stamp()}.txt"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text(
        f"repo {repo_id} ({visibility})\ncommit {commit.oid}\nremoved {stale}\n"
        f"withheld {len(licenses.withheld)}\n" + "\n".join(counts) + "\n"
    )
    results.commit()
    return f"{commit.commit_url} ({visibility})\nremoved {stale}\n" + "; ".join(counts)


def drafter_path(drafter: str) -> Path:
    if drafter == VOLUME_SOURCE:
        return Path(RUNS_MOUNT) / EXPORT
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(drafter, local_dir=DRAFTER_DIR, token=os.environ["HF_TOKEN"]))


class GpuOptions(NamedTuple):
    volumes: dict[str, modal.Volume]
    secrets: list[modal.Secret]


def gpu_options(sources: Sequence[str]) -> GpuOptions:
    """Mount the training Volume only for a `volume` source, and the HF secret only for an HF one.

    `with_options` replaces a function's volumes and secrets, so this returns the full set.
    """
    volumes = {HF_CACHE_MOUNT: hf_cache, RESULTS_MOUNT: results}
    if VOLUME_SOURCE in sources:
        volumes[RUNS_MOUNT] = specdec_runs.read_only()
    needs_token = any(s != VOLUME_SOURCE for s in sources)
    return GpuOptions(volumes=volumes, secrets=[hf_write] if needs_token else [])


def plugin_installed() -> bool:
    from importlib.metadata import entry_points

    return any(e.name == PLUGIN_NAME for e in entry_points(group=PLUGIN_GROUP))


@app.function(
    image=vllm_image,
    gpu=GPU,
    timeout=SMOKE_TIMEOUT_S,
    scaledown_window=SCALEDOWN_WINDOW_S,
    # Callers set volumes and secrets per run (`gpu_options`).
    volumes={HF_CACHE_MOUNT: hf_cache, RESULTS_MOUNT: results},
)
def generate(mode: Mode, drafter: str, run_id: str) -> str:
    from vllm import LLM, SamplingParams

    from kestrel_vllm.plugin.names import KDA_NOPE_METHOD

    speculative = None
    if mode == "kestrel":
        path = drafter_path(drafter)
        speculative = {
            "method": KDA_NOPE_METHOD,
            "model": str(path),
            "num_speculative_tokens": check_export(path).block_size,
        }
    llm = LLM(
        model=TARGET,
        revision=TARGET_REVISION,
        dtype="bfloat16",
        max_model_len=MAX_MODEL_LEN,
        enable_prefix_caching=False,
        disable_log_stats=False,
        seed=0,
        speculative_config=speculative,
    )
    params = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)
    conversations = [[{"role": "user", "content": p}] for p in SMOKE_PROMPTS]
    outputs = llm.chat(
        conversations, params, use_tqdm=False, chat_template_kwargs={"enable_thinking": False}
    )
    metrics = llm.get_metrics()
    result = Generation(
        mode=mode,
        drafter=drafter if mode == "kestrel" else None,
        plugin_entry_point=plugin_installed(),
        outputs=tuple(tuple(o.outputs[0].token_ids) for o in outputs),
        drafts=counter(metrics, DRAFTS_METRIC),
        accepted=counter(metrics, ACCEPTED_METRIC),
    )
    out = Path(RESULTS_MOUNT) / "smoke" / run_id / f"{mode}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(result.model_dump_json(indent=2))
    results.commit()
    return result.model_dump_json()


@app.function(
    image=vllm_image,
    gpu=GPU,
    timeout=PARITY_TIMEOUT_S,
    scaledown_window=SCALEDOWN_WINDOW_S,
    # Callers set volumes and secrets per run (`gpu_options`).
    volumes={HF_CACHE_MOUNT: hf_cache, RESULTS_MOUNT: results},
)
def parity_decode(drafter: str, run_id: str) -> str:
    """bench/v1 through the installed plugin, decoded as the training real-τ job does."""
    import json

    import vllm
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    from kestrel_vllm.parity import (
        CHUNK_PROMPTS,
        MAX_NUM_SEQS,
        PROMPTS_PATH,
        REFERENCE_PATH,
        TARGET_MAX_POSITIONS,
        check_inputs,
        check_served,
        file_hashes,
        mismatched_files,
        parity_report,
    )
    from kestrel_vllm.plugin.names import KDA_NOPE_METHOD
    from kestrel_vllm.plugin.tau_check import (
        TauPromptSet,
        VllmPromptTau,
        VllmTauReport,
        max_model_len_for,
        pending_chunks,
        prompt_record,
    )

    runs = Path(RUNS_MOUNT)
    export = runs / EXPORT
    prompt_set = TauPromptSet.model_validate_json((runs / PROMPTS_PATH).read_text())
    reference = VllmTauReport.model_validate_json((runs / REFERENCE_PATH).read_text())
    check_inputs(prompt_set, reference)
    exported = json.loads((export / "export_report.json").read_text())
    check_served(reference, exported["checkpoint_sha256"], vllm.__version__, MAX_NUM_SEQS)
    path = drafter_path(drafter)
    block_size = check_export(path).block_size
    if block_size != reference.header.block_size:
        raise ValueError(
            f"block size {block_size} != the reference's {reference.header.block_size}"
        )
    differ = mismatched_files(path, file_hashes(export, RELEASE_FILES))
    if differ:
        raise ValueError(f"{drafter} differs from the Volume export in {differ}")
    max_model_len = max_model_len_for(prompt_set, TARGET_MAX_POSITIONS)
    if max_model_len != reference.header.max_model_len:
        raise ValueError(f"max_model_len {max_model_len} != {reference.header.max_model_len}")
    llm = LLM(
        model=prompt_set.target,
        revision=prompt_set.target_revision,
        dtype="bfloat16",
        max_model_len=max_model_len,
        max_num_seqs=MAX_NUM_SEQS,
        enable_prefix_caching=False,
        seed=0,
        per_request_spec_decode_metrics="detailed",
        speculative_config={
            "method": KDA_NOPE_METHOD,
            "model": str(path),
            "num_speculative_tokens": block_size,
        },
    )
    stops = frozenset(prompt_set.stop_token_ids)
    records: list[VllmPromptTau] = []
    rejected: list[str] = []
    for group in pending_chunks(prompt_set.prompts, set(), CHUNK_PROMPTS):
        params = [
            SamplingParams(
                temperature=0.0,
                max_tokens=p.max_new_tokens,
                detokenize=False,
                # As the reference: only the set's stops end a reply, not the target's EOS ids.
                ignore_eos=True,
                stop_token_ids=list(stops),
            )
            for p in group
        ]
        outputs = llm.generate([TokensPrompt(prompt_token_ids=list(p.ids)) for p in group], params)
        for prompt, output in zip(group, outputs, strict=True):
            completion = output.outputs[0]
            metrics = completion.spec_decode_metrics
            if metrics is None:
                raise RuntimeError(f"{prompt.id}: vLLM returned no per-request spec metrics")
            try:
                records.append(
                    prompt_record(
                        prompt,
                        completion.token_ids,
                        metrics.per_step_accepted,
                        stops,
                        block_size=block_size,
                    )
                )
            except ValueError as err:
                rejected.append(f"{prompt.id}: {err}")
    # Saved before scoring, so a scoring error never loses a finished decode.
    out = Path(RESULTS_MOUNT) / "parity" / run_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "records.json").write_text("[" + ",".join(r.model_dump_json() for r in records) + "]")
    (out / "rejected.txt").write_text("\n".join(rejected) + "\n")
    results.commit()
    report = parity_report(drafter, records, len(rejected), reference)
    (out / "report.json").write_text(report.model_dump_json(indent=2))
    results.commit()
    return report.model_dump_json()


@app.local_entrypoint()
def parity(drafter: str) -> None:
    run_id = stamp()
    options = gpu_options([drafter, VOLUME_SOURCE])
    runner = parity_decode.with_options(volumes=options.volumes, secrets=options.secrets)
    report = ParityReport.model_validate_json(runner.remote(drafter, run_id))
    print(f"kestrel-release:parity/{run_id}/report.json")
    print(report.model_dump_json(indent=2))
    if not report.passed:
        raise SystemExit(1)


@app.local_entrypoint()
def dataset(repo_id: str = DEFAULT_DATASET, public: bool = False) -> None:
    card, notice = DATASET_CARD.read_text(), DATASET_NOTICE.read_text()
    licenses = DATASET_LICENSES.read_text()
    runner = build_dataset.with_options(secrets=[hf_write])
    print(runner.remote(repo_id, card, notice, licenses, public))


@app.local_entrypoint()
def upload(repo_id: str) -> None:
    card = render_model_card(MODEL_CARD.read_text(), repo_id)
    print(upload_weights.with_options(secrets=[hf_write]).remote(repo_id, card))


@app.local_entrypoint()
def smoke(drafter: str) -> None:
    run_id = stamp()
    calls = [("baseline", drafter, run_id), ("kestrel", drafter, run_id)]
    options = gpu_options([drafter])
    runner = generate.with_options(volumes=options.volumes, secrets=options.secrets)
    base, kestrel = (Generation.model_validate_json(r) for r in runner.starmap(calls))
    report = smoke_report(base, kestrel)
    with results.batch_upload() as batch:
        batch.put_file(
            io.BytesIO(report.model_dump_json(indent=2).encode()), f"smoke/{run_id}/report.json"
        )
    print(f"kestrel-release:smoke/{run_id}/report.json")
    print(report.model_dump_json(indent=2))
    if not report.passed:
        raise SystemExit(1)
