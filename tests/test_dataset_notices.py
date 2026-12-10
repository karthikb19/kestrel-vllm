"""The notices build reads repo licences at each commit, credits PMC articles, and withholds."""

import base64
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("notices", ROOT / "scripts/build_dataset_notices.py")
assert spec and spec.loader
notices = importlib.util.module_from_spec(spec)
sys.modules["notices"] = notices
spec.loader.exec_module(notices)

MIT_TEXT = "MIT License\n\nCopyright (c) 2025 Someone\n"
COMMIT = notices.RepoCommit("own/repo", "abc123")


def b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode()


def fake_gh(responses: dict[str, object]) -> notices.GhApi:
    def gh(path: str) -> object:
        return responses.get(path)

    return gh


def licence_response(spdx: str, text: str = MIT_TEXT) -> dict[str, object]:
    return {"path": "LICENSE", "content": b64(text), "license": {"spdx_id": spdx}}


def test_commits_are_read_from_code_tau_ids() -> None:
    ids = [
        "ct-code_read-4-8k-far-own__repo@abc123",
        "ct-code_edit_patch-8-16k-near-own__repo@abc123",
        "ct-code_edit_rewrite-4-8k-far-a-b__snake_case@ff",
    ]
    assert notices.code_tau_commits(ids) == [
        notices.RepoCommit("a-b/snake_case", "ff"),
        notices.RepoCommit("own/repo", "abc123"),
    ]
    with pytest.raises(notices.NoticeError):
        notices.code_tau_commits(["gsm8k/1"])


def test_pmc_articles_are_deduplicated() -> None:
    ids = ["lt-long_doc-pmc-PMC2.1", "lt-long_doc_edit-pmc-PMC2.1", "lt-long_doc-fr-2025-1"]
    assert notices.pmc_articles(ids) == ["PMC2.1"]


def test_a_licence_and_its_notice_are_read_at_the_commit() -> None:
    gh = fake_gh(
        {
            "repos/own/repo/license?ref=abc123": licence_response("MIT"),
            "repos/own/repo/contents?ref=abc123": [
                {"type": "file", "name": "NOTICE.txt", "path": "NOTICE.txt"},
                {"type": "file", "name": "NOTICE", "path": "NOTICE"},
                {"type": "file", "name": "README.md", "path": "README.md"},
            ],
            "repos/own/repo/contents/NOTICE?ref=abc123": {"content": b64("Notice body")},
        }
    )
    found = notices.repo_license(gh, COMMIT)
    assert found is not None
    assert (found.spdx, found.text, found.notice) == ("MIT", MIT_TEXT, "Notice body")


REACHABLE = {"repos/own/repo/commits/abc123": {"sha": "abc123"}}


@pytest.mark.parametrize("response", [None, licence_response("MIT", text="  \n")])
def test_a_commit_with_no_or_an_empty_licence_has_none(response: object) -> None:
    gh = fake_gh({"repos/own/repo/license?ref=abc123": response, **REACHABLE})
    assert notices.repo_license(gh, COMMIT) is None


def test_an_unreachable_repo_is_an_error_not_unlicensed() -> None:
    with pytest.raises(notices.NoticeError, match="not reachable"):
        notices.repo_license(fake_gh({}), COMMIT)


def test_a_missing_root_listing_is_an_error() -> None:
    gh = fake_gh({"repos/own/repo/license?ref=abc123": licence_response("MIT")})
    with pytest.raises(notices.NoticeError, match="cannot list"):
        notices.repo_license(gh, COMMIT)


@pytest.mark.parametrize("body", [None, {"content": ""}])
def test_a_notice_that_cannot_be_read_is_an_error(body: object) -> None:
    gh = fake_gh(
        {
            "repos/own/repo/license?ref=abc123": licence_response("MIT"),
            "repos/own/repo/contents?ref=abc123": [
                {"type": "file", "name": "NOTICE", "path": "NOTICE"}
            ],
            "repos/own/repo/contents/NOTICE?ref=abc123": body,
        }
    )
    with pytest.raises(notices.NoticeError, match="NOTICE"):
        notices.repo_license(gh, COMMIT)


def test_an_unrecognised_licence_needs_a_review() -> None:
    gh = fake_gh({"repos/own/repo/license?ref=abc123": licence_response("NOASSERTION")})
    with pytest.raises(notices.NoticeError, match="needs a review"):
        notices.repo_license(gh, COMMIT)


def test_a_reviewed_licence_takes_its_reviewed_id() -> None:
    reviewed = notices.RepoCommit("yyfz/Pi3", "08d7288aaf4b")
    gh = fake_gh(
        {
            "repos/yyfz/Pi3/license?ref=08d7288aaf4b": licence_response("NOASSERTION"),
            "repos/yyfz/Pi3/contents?ref=08d7288aaf4b": [],
        }
    )
    found = notices.repo_license(gh, reviewed)
    assert found is not None and found.spdx == notices.REVIEWED[reviewed]


def test_a_reviewed_commit_github_now_recognises_is_stale() -> None:
    reviewed = notices.RepoCommit("yyfz/Pi3", "08d7288aaf4b")
    gh = fake_gh({"repos/yyfz/Pi3/license?ref=08d7288aaf4b": licence_response("GPL-3.0")})
    with pytest.raises(notices.NoticeError, match="stale"):
        notices.repo_license(gh, reviewed)


def test_a_copyleft_licence_is_refused() -> None:
    gh = fake_gh({"repos/own/repo/license?ref=abc123": licence_response("GPL-3.0")})
    with pytest.raises(notices.NoticeError):
        notices.repo_license(gh, COMMIT)


def pmc(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "pmcid": "PMC2",
        "version": 1,
        "title": "A | title",
        "citation": "J. 2026;1:2.",
        "doi": "10.1/x",
        "license_code": "CC BY",
        "pdf_url": "s3://ignored",
    }
    return row | overrides


def test_an_article_is_credited_with_its_metadata() -> None:
    found = notices.article(lambda url: pmc(), "PMC2.1")
    assert (found.title, found.license_code) == ("A | title", "CC BY")


@pytest.mark.parametrize(
    ("row", "match"),
    [(pmc(version=2), "metadata is for"), (pmc(license_code="CC BY-NC"), "not admitted")],
)
def test_a_mismatched_or_non_admitted_article_is_refused(row: object, match: str) -> None:
    with pytest.raises(notices.NoticeError, match=match):
        notices.article(lambda url: row, "PMC2.1")


def repo(sha: str, spdx: str = "MIT") -> notices.RepoLicense:
    return notices.RepoLicense(
        repo="own/repo", sha=sha, spdx=spdx, path="LICENSE", text=MIT_TEXT, notice=None
    )


def test_row_licenses_hold_one_id_per_commit_and_the_withheld_prompts() -> None:
    articles = [notices.article(lambda url: pmc(), "PMC2.1")]
    licenses = notices.row_licenses(
        [repo("a"), repo("b", "Apache-2.0")], articles, ["ct-z", "ct-a"]
    )
    assert licenses.commits == {"own/repo@a": "MIT", "own/repo@b": "Apache-2.0"}
    assert licenses.articles == {"PMC2.1": "CC BY"}
    assert licenses.withheld == ("ct-a", "ct-z")


def test_prompts_from_unlicensed_commits_are_withheld() -> None:
    ids = [
        "ct-code_read-4-8k-far-own__repo@abc123",
        "ct-code_read-4-8k-far-own__repo@def456",
        "ct-code_read-4-8k-far-x-own__repo@abc123",
    ]
    assert notices.unlicensed_prompts(ids, [COMMIT]) == ids[:1]
    assert notices.unlicensed_prompts(ids, []) == []


def write_set(path: Path, name: str, ids: list[str]) -> None:
    prompts = [{"id": i, "group": "g", "ids": [1], "max_new_tokens": 8} for i in ids]
    body = {
        "name": name,
        "target": "t",
        "target_revision": "r",
        "stop_token_ids": [2],
        "prompts": prompts,
    }
    path.write_text(json.dumps(body))


def test_build_licenses_one_commit_of_a_repo_and_withholds_the_other(tmp_path: Path) -> None:
    licensed = "ct-code_read-4-8k-far-own__repo@abc123"
    unlicensed = "ct-code_read-4-8k-far-own__repo@def456"
    write_set(tmp_path / "code-tau-v3.json", "code-tau-v3", [licensed, unlicensed])
    write_set(tmp_path / "long-tau-v3.json", "long-tau-v3", ["lt-long_doc-pmc-PMC2.1"])
    gh_responses: dict[str, object] = {
        "repos/own/repo/license?ref=abc123": licence_response("MIT"),
        "repos/own/repo/contents?ref=abc123": [],
        "repos/own/repo/commits/def456": {"sha": "def456"},
    }
    fixed = {
        f"repos/{s.repo}/license": licence_response("MIT", text=f"{s.name} licence")
        for s in notices.FIXED_SOURCES
        if s.repo is not None
    }
    gh = fake_gh({**gh_responses, **fixed})
    licenses, notice = notices.build(tmp_path, gh, lambda url: pmc())
    assert licenses.commits == {"own/repo@abc123": "MIT"}
    assert licenses.withheld == (unlicensed,)
    assert "### own/repo @ abc123 (MIT)" in notice and "def456" not in notice
    assert "HumanEval licence" in notice and "### GSM8K" in notice


def completed(code: int, stdout: str = "", stderr: str = "") -> subprocess.CompletedProcess[str]:
    return subprocess.CompletedProcess([], code, stdout=stdout, stderr=stderr)


def test_gh_api_maps_404_to_none_and_raises_on_other_errors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    replies = iter(
        [
            completed(0, stdout='{"a": 1}'),
            completed(1, stdout='{"message": "Not Found"}', stderr="gh: Not Found (HTTP 404)"),
            completed(1, stderr="gh: Bad credentials (HTTP 401)"),
        ]
    )
    monkeypatch.setattr(notices.subprocess, "run", lambda *a, **k: next(replies))
    assert notices.gh_api("x") == {"a": 1}
    assert notices.gh_api("x") is None
    with pytest.raises(notices.NoticeError, match="401"):
        notices.gh_api("x")


def test_a_licence_too_large_to_come_inline_is_an_error() -> None:
    too_big = {"path": "LICENSE", "content": "", "size": 2_000_000, "license": {"spdx_id": "MIT"}}
    gh = fake_gh({"repos/own/repo/license?ref=abc123": too_big})
    with pytest.raises(notices.NoticeError, match="too large"):
        notices.repo_license(gh, COMMIT)


def test_the_notice_credits_hansard_articles_and_repos() -> None:
    articles = [notices.article(lambda url: pmc(title="A |\ntitle"), "PMC2.1")]
    fixed = {s.repo: "text" for s in notices.FIXED_SOURCES if s.repo is not None}
    text = notices.render_notice([repo("abc123")], articles, fixed)
    assert notices.HANSARD_STATEMENT in text
    assert "A \\| title" in text
    assert "### own/repo @ abc123 (MIT)" in text
    assert MIT_TEXT.strip() in text
