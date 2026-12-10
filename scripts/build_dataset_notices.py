"""Build the eval-prompts dataset's per-row licences and its NOTICE file from the prompt ids.

    uv run python scripts/build_dataset_notices.py --sets <dir with the prompt-set JSONs>

Each code-tau repository's licence (and any NOTICE file) is read at the exact commits its prompts
were cut from, through the GitHub CLI (`gh api`). Each PubMed Central article's title, citation and
licence come from PMC's keyless Open Data metadata. Writes `hf/dataset/licenses.json` and
`hf/dataset/NOTICE.md`; fails on any licence outside the ones the sets admit.
"""

import argparse
import base64
import json
import re
import subprocess
import urllib.request
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import NamedTuple

from pydantic import BaseModel, ConfigDict

from kestrel_vllm.dataset import (
    ARTICLE_LICENSES,
    CODE_TAU_ID,
    PMC_MARKER,
    RowLicenses,
    article_of,
)
from kestrel_vllm.plugin.tau_check import TauPromptSet

PMC_METADATA_URL = "https://pmc-oa-opendata.s3.amazonaws.com/metadata/{article}.json"
NOTICE_NAME = re.compile(r"^NOTICE(\.(md|txt))?$", re.IGNORECASE)
HANSARD_STATEMENT = (
    "Contains Parliamentary information licensed under the Open Parliament Licence v3.0."
)
# The code-tau search admitted only these SPDX ids.
REPO_LICENSES = frozenset({"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause", "ISC"})


class NoticeError(RuntimeError):
    pass


class RepoCommit(NamedTuple):
    repo: str
    sha: str


# Licence files GitHub reports as NOASSERTION, each read by hand (2026-12-09).
REVIEWED: Mapping[RepoCommit, str] = MappingProxyType(
    {
        # Apache-2.0 terms; the appendix is shortened.
        RepoCommit("ForeactLabs/OpenExecutive", "fe4ac1c85264"): "Apache-2.0",
        # Apache-2.0 text with whitespace or a byte-order mark GitHub's matcher misses.
        RepoCommit("Graphify-Labs/graphify", "d9d475650610"): "Apache-2.0",
        RepoCommit("datalab-to/chandra", "d1cde9b608d6"): "Apache-2.0",
        RepoCommit("foryourhealth111-pixel/Vibe-Skills", "dc0dea83f5d7"): "Apache-2.0",
        RepoCommit("elementalsouls/Claude-BugHunter", "b89d7141427b"): "MIT",
        # A BSD-3-Clause-style licence limited to non-commercial use; its text is in NOTICE.md.
        RepoCommit("yyfz/Pi3", "08d7288aaf4b"): "LicenseRef-Pi3-NonCommercial",
    }
)


class RepoLicense(BaseModel):
    """One repository's licence file (and NOTICE, if any) at one commit."""

    model_config = ConfigDict(frozen=True)

    repo: str
    sha: str
    spdx: str
    path: str
    text: str
    notice: str | None


class Article(BaseModel):
    """The fields of PMC's article metadata a CC BY credit needs."""

    model_config = ConfigDict(frozen=True, extra="ignore")

    pmcid: str
    version: int
    title: str
    citation: str
    doi: str | None = None
    license_code: str


GhApi = Callable[[str], object]
FetchJson = Callable[[str], object]


def code_tau_commits(prompt_ids: Iterable[str]) -> list[RepoCommit]:
    """Every (repo, commit) the code-tau prompts were cut from, sorted."""
    found: set[RepoCommit] = set()
    for prompt_id in prompt_ids:
        match = CODE_TAU_ID.match(prompt_id)
        if match is None:
            raise NoticeError(f"{prompt_id!r} is not a code-tau id")
        sha = prompt_id.rsplit("@", 1)[1]
        found.add(RepoCommit(f"{match.group(1)}/{match.group(2)}", sha))
    return sorted(found)


def pmc_articles(prompt_ids: Iterable[str]) -> list[str]:
    return sorted({article_of(p) for p in prompt_ids if PMC_MARKER in p})


def repo_license(gh: GhApi, commit: RepoCommit) -> RepoLicense | None:
    """The licence at that commit plus any root NOTICE file; None if the commit has no licence."""
    found = gh(f"repos/{commit.repo}/license?ref={commit.sha}")
    if found is None:
        return None
    if not isinstance(found, dict):
        raise NoticeError(f"{commit.repo}@{commit.sha}: unexpected licence response")
    text = base64.b64decode(found["content"]).decode()
    if not text.strip():
        return None
    spdx = (found.get("license") or {}).get("spdx_id")
    if spdx == "NOASSERTION":
        spdx = REVIEWED.get(commit)
    if spdx not in REPO_LICENSES and commit not in REVIEWED:
        raise NoticeError(f"{commit.repo}@{commit.sha}: licence {spdx!r} needs a review")
    listing = gh(f"repos/{commit.repo}/contents?ref={commit.sha}")
    notice = None
    if isinstance(listing, list):
        names = [
            e["path"] for e in listing if e.get("type") == "file" and NOTICE_NAME.match(e["name"])
        ]
        if names:
            body = gh(f"repos/{commit.repo}/contents/{names[0]}?ref={commit.sha}")
            if isinstance(body, dict):
                notice = base64.b64decode(body["content"]).decode()
    return RepoLicense(
        repo=commit.repo, sha=commit.sha, spdx=spdx, path=found["path"], text=text, notice=notice
    )


def article(fetch: FetchJson, article_id: str) -> Article:
    found = Article.model_validate(fetch(PMC_METADATA_URL.format(article=article_id)))
    if f"{found.pmcid}.{found.version}" != article_id:
        raise NoticeError(f"{article_id}: metadata is for {found.pmcid}.{found.version}")
    if found.license_code not in ARTICLE_LICENSES:
        raise NoticeError(f"{article_id}: licence {found.license_code!r} is not admitted")
    return found


def row_licenses(
    repos: Sequence[RepoLicense], articles: Sequence[Article], withheld: Sequence[str]
) -> RowLicenses:
    """One SPDX id per repo (refusing a repo whose licence changed between commits)."""
    by_repo: dict[str, str] = {}
    for r in repos:
        if by_repo.setdefault(r.repo, r.spdx) != r.spdx:
            raise NoticeError(f"{r.repo}: licence differs between the commits used")
    return RowLicenses(
        articles={f"{a.pmcid}.{a.version}": a.license_code for a in articles},
        repos=by_repo,
        withheld=tuple(sorted(withheld)),
    )


def unlicensed_prompts(prompt_ids: Iterable[str], unlicensed: Iterable[RepoCommit]) -> list[str]:
    """The code-tau prompts cut from a commit that had no licence."""
    suffixes = tuple(f"-{c.repo.replace('/', '__', 1)}@{c.sha}" for c in unlicensed)
    return [p for p in prompt_ids if suffixes and p.endswith(suffixes)]


def render_notice(repos: Sequence[RepoLicense], articles: Sequence[Article]) -> str:
    """Credits for PubMed Central and Hansard, then each repo's licence text at each commit used."""
    out = [
        "# Notices for the Kestrel τ eval prompts",
        "",
        "Each row's `license` field gives the terms its prompt is under; the dataset card explains"
        " the fixed sources. This file carries the per-item credits and licence texts those terms"
        " require.",
        "",
        "## UK Parliament Hansard (long-tau-v3)",
        "",
        HANSARD_STATEMENT,
        "",
        "## PubMed Central Open Access articles (long-tau-v3)",
        "",
        "Excerpts and edits of these articles, under each article's licence:",
        "",
        "| PMC id | Title | Citation | Licence |",
        "|---|---|---|---|",
    ]
    for a in articles:
        title, citation = (s.replace("|", "\\|") for s in (a.title, a.citation))
        out.append(
            f"| [{a.pmcid}.{a.version}](https://pmc.ncbi.nlm.nih.gov/articles/{a.pmcid}/)"
            f" | {title} | {citation} | {a.license_code} |"
        )
    out += [
        "",
        "## Code-tau repositories (code-tau-v3)",
        "",
        "Code from these repositories at the commits listed, each under its own licence, reproduced"
        " below with any NOTICE file.",
    ]
    for r in repos:
        out += [
            "",
            f"### {r.repo} @ {r.sha} ({r.spdx})",
            "",
            f"Source: https://github.com/{r.repo}/tree/{r.sha} (`{r.path}`)",
            "",
            "```text",
            r.text.rstrip(),
            "```",
        ]
        if r.notice:
            out += ["", "NOTICE:", "", "```text", r.notice.rstrip(), "```"]
    return "\n".join(out) + "\n"


def gh_api(path: str) -> object:
    done = subprocess.run(["gh", "api", path], capture_output=True, text=True, check=False)
    if done.returncode != 0:
        if "Not Found" in done.stderr or "Not Found" in done.stdout:
            return None
        raise NoticeError(f"gh api {path}: {done.stderr.strip()}")
    return json.loads(done.stdout)


def fetch_json(url: str) -> object:
    with urllib.request.urlopen(url, timeout=30) as resp:
        return json.load(resp)


def build(sets_dir: Path, gh: GhApi, fetch: FetchJson) -> tuple[RowLicenses, str]:
    code = TauPromptSet.model_validate_json((sets_dir / "code-tau-v3.json").read_bytes())
    long = TauPromptSet.model_validate_json((sets_dir / "long-tau-v3.json").read_bytes())
    code_ids = [p.id for p in code.prompts]
    repos: list[RepoLicense] = []
    unlicensed: list[RepoCommit] = []
    for commit in code_tau_commits(code_ids):
        found = repo_license(gh, commit)
        if found is None:
            unlicensed.append(commit)
        else:
            repos.append(found)
    articles = [article(fetch, a) for a in pmc_articles(p.id for p in long.prompts)]
    withheld = unlicensed_prompts(code_ids, unlicensed)
    return row_licenses(repos, articles, withheld), render_notice(repos, articles)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sets", type=Path, required=True, help="dir with the prompt-set JSONs")
    args = parser.parse_args()
    out = Path(__file__).resolve().parents[1] / "hf" / "dataset"
    licenses, notice = build(args.sets.expanduser(), gh_api, fetch_json)
    (out / "licenses.json").write_text(licenses.model_dump_json(indent=1) + "\n")
    (out / "NOTICE.md").write_text(notice)
    print(
        f"{len(licenses.repos)} repos, {len(licenses.articles)} articles,"
        f" {len(licenses.withheld)} prompts withheld -> {out}"
    )


if __name__ == "__main__":
    main()
