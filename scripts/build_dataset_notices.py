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


class FixedSource(NamedTuple):
    """A benchmark whose rows share one licence, credited once in NOTICE.md."""

    name: str
    credit: str
    # GitHub repo whose licence file is reproduced; None if the licence lives only on a card.
    repo: str | None


FIXED_SOURCES = (
    FixedSource("GSM8K", "Cobbe et al. 2021; MIT per the openai/gsm8k dataset card.", None),
    FixedSource("MATH500", "Hendrycks et al. 2021, from the MATH dataset.", "hendrycks/math"),
    FixedSource("MBPP", "Austin et al. 2021; CC BY 4.0 per its dataset card.", None),
    FixedSource("HumanEval", "Chen et al. 2021.", "openai/human-eval"),
    FixedSource(
        "LiveCodeBench", "Jain et al. 2024 (code licence below).", "LiveCodeBench/LiveCodeBench"
    ),
    FixedSource("MT-Bench", "Zheng et al. 2023, in FastChat.", "lm-sys/FastChat"),
    FixedSource("Arena-Hard v2", "Li et al. 2024.", "lmarena/arena-hard-auto"),
    FixedSource("WritingBench", "Wu et al. 2025.", "X-PLUG/WritingBench"),
    FixedSource(
        "DeepSpec", "bench-v1's prompt formatting (eval_datasets).", "deepseek-ai/DeepSpec"
    ),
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


def commit_of(prompt_id: str) -> RepoCommit:
    """The repo and commit a code-tau prompt was cut from."""
    match = CODE_TAU_ID.match(prompt_id)
    if match is None:
        raise NoticeError(f"{prompt_id!r} is not a code-tau id")
    return RepoCommit(f"{match.group(1)}/{match.group(2)}", prompt_id.rsplit("@", 1)[1])


def code_tau_commits(prompt_ids: Iterable[str]) -> list[RepoCommit]:
    """Every (repo, commit) the code-tau prompts were cut from, sorted."""
    return sorted({commit_of(p) for p in prompt_ids})


def pmc_articles(prompt_ids: Iterable[str]) -> list[str]:
    return sorted({article_of(p) for p in prompt_ids if PMC_MARKER in p})


def fixed_license(gh: GhApi, repo: str) -> str:
    """A fixed source's licence text at its default branch."""
    return file_text(gh(f"repos/{repo}/license"), f"{repo} licence")


def file_text(found: object, what: str) -> str:
    """A contents-API file's text; refuses a missing file or one too big to come inline (>1 MB)."""
    if not isinstance(found, dict) or not found.get("content"):
        raise NoticeError(f"{what}: missing, or too large for the contents API")
    return base64.b64decode(found["content"]).decode()


def repo_license(gh: GhApi, commit: RepoCommit) -> RepoLicense | None:
    """The licence at that commit plus any root NOTICE file; None if the commit has no licence."""
    where = f"{commit.repo}@{commit.sha}"
    found = gh(f"repos/{commit.repo}/license?ref={commit.sha}")
    if found is None:
        # A 404 also means a deleted or private repo; only a reachable commit counts as unlicensed.
        if gh(f"repos/{commit.repo}/commits/{commit.sha}") is None:
            raise NoticeError(f"{where}: the repo or commit is not reachable")
        return None
    if not isinstance(found, dict):
        raise NoticeError(f"{where}: unexpected licence response")
    if found.get("size", 0) and not found.get("content"):
        raise NoticeError(f"{where}: licence file too large for the contents API")
    text = base64.b64decode(found.get("content") or "").decode()
    if not text.strip():
        return None
    spdx = (found.get("license") or {}).get("spdx_id")
    if commit in REVIEWED:
        if spdx != "NOASSERTION":
            raise NoticeError(f"{where}: reviewed entry is stale; GitHub now reads {spdx!r}")
        spdx = REVIEWED[commit]
    elif spdx not in REPO_LICENSES:
        raise NoticeError(f"{where}: licence {spdx!r} needs a review")
    listing = gh(f"repos/{commit.repo}/contents?ref={commit.sha}")
    if not isinstance(listing, list):
        raise NoticeError(f"{where}: cannot list the root to look for a NOTICE file")
    names = sorted(
        (e["path"] for e in listing if e.get("type") == "file" and NOTICE_NAME.match(e["name"])),
        key=lambda name: (name != "NOTICE", name),
    )
    notice = None
    if names:
        body = gh(f"repos/{commit.repo}/contents/{names[0]}?ref={commit.sha}")
        notice = file_text(body, f"{where} {names[0]}")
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
    """One SPDX id per licensed commit, so an unlicensed commit of a licensed repo has none."""
    return RowLicenses(
        articles={f"{a.pmcid}.{a.version}": a.license_code for a in articles},
        commits={f"{r.repo}@{r.sha}": r.spdx for r in repos},
        withheld=tuple(sorted(withheld)),
    )


def unlicensed_prompts(prompt_ids: Iterable[str], unlicensed: Iterable[RepoCommit]) -> list[str]:
    """The code-tau prompts cut from a commit that had no licence."""
    skip = set(unlicensed)
    return [p for p in prompt_ids if commit_of(p) in skip]


def render_notice(
    repos: Sequence[RepoLicense],
    articles: Sequence[Article],
    fixed: Mapping[str, str],
) -> str:
    """Credits for PubMed Central and Hansard, then each repo's licence text at each commit used."""
    out = [
        "# Notices for the Kestrel τ eval prompts",
        "",
        "Each row's `license` field gives the terms its prompt is under; the dataset card explains"
        " the fixed sources. This file carries the per-item credits and licence texts those terms"
        " require.",
        "",
        "## Fixed sources (bench-v1, long-tau-v3)",
        "",
        "Each benchmark's credit, then its licence text where the source ships one.",
    ]
    for source in FIXED_SOURCES:
        out += ["", f"### {source.name}", "", source.credit]
        if source.repo is not None:
            out += [
                "",
                f"Licence: https://github.com/{source.repo}",
                "",
                "```text",
                fixed[source.repo].rstrip(),
                "```",
            ]
    out += [
        "",
        "## UK Parliament Hansard (long-tau-v3)",
        "",
        HANSARD_STATEMENT,
        "",
        "## PubMed Central Open Access articles (long-tau-v3)",
        "",
        "Excerpts and edits of these articles, under each article's licence (CC BY, version as"
        " stated on the article: https://creativecommons.org/licenses/). The authors are named on"
        " each linked article page.",
        "",
        "| PMC id | Title | Citation | Licence |",
        "|---|---|---|---|",
    ]
    for a in articles:
        title, citation = (" ".join(s.split()).replace("|", "\\|") for s in (a.title, a.citation))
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
        if "HTTP 404" in done.stderr:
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
    fixed = {s.repo: fixed_license(gh, s.repo) for s in FIXED_SOURCES if s.repo is not None}
    return row_licenses(repos, articles, withheld), render_notice(repos, articles, fixed)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sets", type=Path, required=True, help="dir with the prompt-set JSONs")
    args = parser.parse_args()
    out = Path(__file__).resolve().parents[1] / "hf" / "dataset"
    licenses, notice = build(args.sets.expanduser(), gh_api, fetch_json)
    (out / "licenses.json").write_text(licenses.model_dump_json(indent=1) + "\n")
    (out / "NOTICE.md").write_text(notice)
    print(
        f"{len(licenses.commits)} commits, {len(licenses.articles)} articles,"
        f" {len(licenses.withheld)} prompts withheld -> {out}"
    )


if __name__ == "__main__":
    main()
