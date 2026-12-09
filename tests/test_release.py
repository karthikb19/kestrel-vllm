"""Export checks and smoke-test scoring."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from kestrel_vllm import release as rel


def write_export(path: Path, **overrides: object) -> Path:
    config = {"architectures": ["KdaNopeDSparkModel"], "block_size": 7, "num_hidden_layers": 4}
    config.update(overrides)
    (path / "config.json").write_text(json.dumps(config))
    (path / "model.safetensors").write_bytes(b"weights")
    return path


def gen(
    mode: rel.Mode, outputs: list[list[int]], drafts: int = 0, accepted: int = 0
) -> rel.Generation:
    return rel.Generation(
        mode=mode,
        drafter="volume" if mode == "kestrel" else None,
        plugin_entry_point=True,
        outputs=tuple(tuple(o) for o in outputs),
        drafts=drafts,
        accepted=accepted,
    )


def test_a_complete_export_passes(tmp_path: Path) -> None:
    check = rel.check_export(write_export(tmp_path))
    assert (check.block_size, check.num_hidden_layers) == (7, 4)


def test_an_export_without_weights_is_refused(tmp_path: Path) -> None:
    write_export(tmp_path)
    (tmp_path / "model.safetensors").unlink()
    with pytest.raises(rel.ExportError, match=r"model\.safetensors"):
        rel.check_export(tmp_path)


def test_empty_weights_are_refused(tmp_path: Path) -> None:
    write_export(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"")
    with pytest.raises(rel.ExportError, match="empty"):
        rel.check_export(tmp_path)


def test_a_boolean_block_size_is_refused(tmp_path: Path) -> None:
    write_export(tmp_path, block_size=True)
    with pytest.raises(rel.ExportError, match="block_size"):
        rel.check_export(tmp_path)


def test_an_export_for_another_class_is_refused(tmp_path: Path) -> None:
    write_export(tmp_path, architectures=["Qwen3DSparkModel"])
    with pytest.raises(rel.ExportError, match="architectures"):
        rel.check_export(tmp_path)


def test_an_export_without_a_block_size_is_refused(tmp_path: Path) -> None:
    write_export(tmp_path, block_size=None)
    with pytest.raises(rel.ExportError, match="block_size"):
        rel.check_export(tmp_path)


def test_counter_sums_matching_metrics_only() -> None:
    metrics = [
        SimpleNamespace(name=rel.DRAFTS_METRIC, value=3),
        SimpleNamespace(name=rel.DRAFTS_METRIC, value=4),
        SimpleNamespace(name="other", value=100),
        SimpleNamespace(name=rel.DRAFTS_METRIC),
    ]
    assert rel.counter(metrics, rel.DRAFTS_METRIC) == 7


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        ([1, 2, 3], [1, 2, 3], None),
        ([1, 2, 3], [1, 9, 3], 1),
        ([1, 2], [1, 2, 3], 2),
        ([], [], None),
    ],
)
def test_first_divergence(a: list[int], b: list[int], expected: int | None) -> None:
    assert rel.first_divergence(a, b) == expected


def test_tau_counts_the_bonus_token() -> None:
    assert rel.tau(drafts=10, accepted=28) == pytest.approx(3.8)
    assert rel.tau(drafts=0, accepted=0) is None


def test_a_good_run_passes() -> None:
    report = rel.smoke_report(
        gen("baseline", [[1, 2], [3, 4], [5, 6], [7, 8]]),
        gen("kestrel", [[1, 2], [3, 4], [5, 6], [7, 9]], drafts=10, accepted=28),
    )
    assert report.passed
    assert report.exact_matches == 3
    assert report.first_divergence == (None, None, None, 1)
    assert report.tau == pytest.approx(3.8)


def test_low_tau_fails() -> None:
    report = rel.smoke_report(gen("baseline", [[1]]), gen("kestrel", [[1]], drafts=10, accepted=5))
    assert not report.passed
    assert any("tau" in f for f in report.failures)


def test_no_drafts_fails() -> None:
    report = rel.smoke_report(gen("baseline", [[1]]), gen("kestrel", [[1]]))
    assert report.tau is None and not report.passed


def test_forks_are_reported_but_do_not_fail() -> None:
    report = rel.smoke_report(
        gen("baseline", [[1, 2], [3]]), gen("kestrel", [[1, 9], [4]], drafts=10, accepted=28)
    )
    assert report.passed
    assert (report.exact_matches, report.first_divergence) == (0, (1, 0))


def test_a_missing_entry_point_fails() -> None:
    kestrel = gen("kestrel", [[1]], drafts=10, accepted=28).model_copy(
        update={"plugin_entry_point": False}
    )
    report = rel.smoke_report(gen("baseline", [[1]]), kestrel)
    assert not report.passed


def test_swapped_or_mismatched_runs_are_refused() -> None:
    base, kes = gen("baseline", [[1]]), gen("kestrel", [[1]], drafts=1, accepted=1)
    with pytest.raises(ValueError, match="baseline generation first"):
        rel.smoke_report(kes, base)
    with pytest.raises(ValueError, match="same"):
        rel.smoke_report(base, gen("kestrel", [[1], [2]], drafts=1, accepted=1))
    with pytest.raises(ValueError, match="baseline ran"):
        rel.smoke_report(gen("baseline", [[1]], drafts=1), kes)


ROOT = Path(__file__).resolve().parents[1]


def test_the_model_card_gets_the_repo_id() -> None:
    card = rel.render_model_card((ROOT / "hf/README.md").read_text(), "someone/kestrel")
    assert '"model": "someone/kestrel"' in card
    assert rel.REPO_ID_SLOT not in card


@pytest.mark.parametrize("repo_id", ["kestrel", "/kestrel", "someone/", "a/b/c"])
def test_a_repo_id_without_an_owner_is_refused(repo_id: str) -> None:
    with pytest.raises(ValueError, match="owner"):
        rel.render_model_card(rel.REPO_ID_SLOT, repo_id)


def test_a_card_without_the_slot_is_refused() -> None:
    with pytest.raises(ValueError, match="slot"):
        rel.render_model_card("no slot here", "someone/kestrel")


def test_the_vllm_extra_and_the_image_pin_the_same_compilers() -> None:
    import ast
    import tomllib

    extra = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["optional-dependencies"]
    tree = ast.parse((ROOT / "infra/modal_release.py").read_text())
    pins = next(
        ast.literal_eval(n.value)
        for n in tree.body
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "CUDA_COMPILER_PINS"
    )
    assert set(pins) <= set(extra["vllm"])
    assert "vllm==0.34.0" in extra["vllm"]
