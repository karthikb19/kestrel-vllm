---
license: other
pretty_name: Kestrel τ eval prompts
configs:
  - config_name: bench-v1
    data_files: bench-v1/prompts.jsonl
  - config_name: long-tau-v3
    data_files: long-tau-v3/prompts.jsonl
  - config_name: code-tau-v3
    data_files: code-tau-v3/prompts.jsonl
---

# Kestrel τ eval prompts

The three prompt sets Kestrel's acceptance length (τ) was measured on: prompts only, as text.

**Private: mixed sources and licenses.** Each source keeps its own license; see the table below.
Check it before sharing or reusing any prompt.

## Sets

| Set | Prompts | What it measures |
|---|---|---|
| `bench-v1` | 350 | Short prompts: 40 each from GSM8K, MATH500, MBPP, HumanEval, LiveCodeBench, MT-Bench, Alpaca, Arena-Hard v2, and 30 from AIME25. Replies capped at 1,024 tokens. |
| `long-tau-v3` | 320 | Long context at 4–8k, 8–16k and 16–32k prompt tokens: long chat (WildChat), long-document tasks and copy-heavy document edits (Federal Register, PubMed Central, UK Hansard), and long outputs (WritingBench, AIME 2025, HMMT Feb 2025; replies up to 16,384 tokens). |
| `code-tau-v3` | 144 | Coding-agent transcripts at 4–8k, 8–16k and 16–32k prompt tokens: the agent has viewed repository files, and the target file is near or far back. Three tasks, 48 each: read (answer a question about the code), patch (return a diff) and rewrite (return the whole edited function). Each task is a real commit's message, with the code as of its parent commit. Replies capped at 1,024 tokens. |

## Files

One `<set>/prompts.jsonl` per set, one row per prompt:

- `id`, `group` (the benchmark or slice), `bucket` (the length band), `source` (benchmark, document source, or
  GitHub `owner/repo`; a code-tau id also carries the commit and whether the target file is near or far);
- `max_new_tokens`: the reply budget the set was decoded with; `prompt_tokens`: the prompt's length;
- `prompt`: the full prompt text, Qwen3-4B's chat template included (thinking off). Encoding it with that tokenizer
  (no added special tokens) gives back exactly the token ids that were served.

Tokenizer: `Qwen/Qwen3-4B` at revision `1cfa9a7208912126459214e8b04321603b3df60c`.

## Sources

The licenses listed are as recorded when each set was built; confirm each one before any public release.

| Source | Used in | License |
|---|---|---|
| GSM8K, MATH500, AIME25, MBPP, HumanEval, MT-Bench, Arena-Hard v2 | bench-v1 | Each benchmark's own; check before redistributing. |
| LiveCodeBench | bench-v1 | Problems from contest sites; redistribution terms unclear. |
| Alpaca (`tatsu-lab/alpaca`) | bench-v1 | CC BY-NC 4.0 (non-commercial). |
| WildChat | long-tau-v3 `long_chat` | WildChat's terms; real user conversations that may contain personal data. |
| Federal Register | long-tau-v3 documents and edits | US government work, public domain. |
| PubMed Central Open Access | long-tau-v3 documents and edits | Commercial-use subset, CC0 or CC BY (per article). |
| UK Parliament Hansard | long-tau-v3 documents and edits | Open Parliament Licence. |
| WritingBench, AIME 2025, HMMT Feb 2025 | long-tau-v3 `long_output` | Each source's own; check before redistributing. |
| 110 public GitHub repositories | code-tau-v3 | MIT, Apache-2.0, BSD-2/3-Clause or ISC; each was created, and first committed, on or after 2025-06-01, with 50+ stars. Republishing their code needs each repository's copyright and license notice. |
