"""The notices build reads repo licences at each commit, credits PMC articles, and withholds."""

import base64
import importlib.util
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
                {"type": "file", "name": "README.md", "path": "README.md"},
            ],
            "repos/own/repo/contents/NOTICE.txt?ref=abc123": {"content": b64("Notice body")},
        }
    )
    found = notices.repo_license(gh, COMMIT)
    assert found is not None
    assert (found.spdx, found.text, found.notice) == ("MIT", MIT_TEXT, "Notice body")


@pytest.mark.parametrize("response", [None, licence_response("MIT", text="  \n")])
def test_a_commit_with_no_or_an_empty_licence_has_none(response: object) -> None:
    gh = fake_gh({"repos/own/repo/license?ref=abc123": response})
    assert notices.repo_license(gh, COMMIT) is None


def test_an_unrecognised_licence_needs_a_review() -> None:
    gh = fake_gh({"repos/own/repo/license?ref=abc123": licence_response("NOASSERTION")})
    with pytest.raises(notices.NoticeError, match="needs a review"):
        notices.repo_license(gh, COMMIT)


def test_a_reviewed_licence_takes_its_reviewed_id() -> None:
    reviewed = notices.RepoCommit("yyfz/Pi3", "08d7288aaf4b")
    gh = fake_gh({"repos/yyfz/Pi3/license?ref=08d7288aaf4b": licence_response("NOASSERTION")})
    found = notices.repo_license(gh, reviewed)
    assert found is not None and found.spdx == notices.REVIEWED[reviewed]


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


def test_row_licenses_hold_one_id_per_repo_and_the_withheld_prompts() -> None:
    articles = [notices.article(lambda url: pmc(), "PMC2.1")]
    licenses = notices.row_licenses([repo("a"), repo("b")], articles, ["ct-z", "ct-a"])
    assert licenses.repos == {"own/repo": "MIT"}
    assert licenses.articles == {"PMC2.1": "CC BY"}
    assert licenses.withheld == ("ct-a", "ct-z")


def test_a_licence_change_between_commits_is_refused() -> None:
    with pytest.raises(notices.NoticeError, match="differs"):
        notices.row_licenses([repo("a"), repo("b", "Apache-2.0")], [], [])


def test_prompts_from_unlicensed_commits_are_withheld() -> None:
    ids = ["ct-code_read-4-8k-far-own__repo@abc123", "ct-code_read-4-8k-far-own__repo@def456"]
    assert notices.unlicensed_prompts(ids, [COMMIT]) == ids[:1]
    assert notices.unlicensed_prompts(ids, []) == []


def test_the_notice_credits_hansard_articles_and_repos() -> None:
    articles = [notices.article(lambda url: pmc(), "PMC2.1")]
    text = notices.render_notice([repo("abc123")], articles)
    assert notices.HANSARD_STATEMENT in text
    assert "A \\| title" in text
    assert "### own/repo @ abc123 (MIT)" in text
    assert MIT_TEXT.strip() in text
