---
license: other
license_name: mixed-non-commercial
license_link: https://huggingface.co/datasets/karthikb19/kestrel-eval-prompts/blob/main/NOTICE.md
pretty_name: Kestrel τ eval prompts
tags:
  - speculative-decoding
  - evaluation
configs:
  - config_name: bench-v1
    data_files: bench-v1/prompts.jsonl
  - config_name: long-tau-v3
    data_files: long-tau-v3/prompts.jsonl
  - config_name: code-tau-v3
    data_files: code-tau-v3/prompts.jsonl
---

# Kestrel τ eval prompts

These are the three prompt sets that Kestrel's acceptance length (τ) was measured on, as prompt text only.
[Kestrel](https://huggingface.co/karthikb19/kestrel-qwen3-4b) is a speculative-decoding drafter for Qwen3-4B,
served through [kestrel-vllm](https://github.com/karthikb19/kestrel-vllm).

## Licence: mixed, non-commercial use only

The prompts come from many sources, and each row's `license` field gives the terms its text is under. Some rows
allow only non-commercial use: Alpaca (CC BY-NC 4.0), the MathArena AIME and HMMT problems (CC BY-NC-SA 4.0), the
AIME 2025 problems in bench-v1 (copyright MAA), and one code-tau repository (`yyfz/Pi3`, a non-commercial
licence). So the dataset as a whole is for non-commercial
research and evaluation. Further conditions:

- Rows marked `CC-BY-NC-SA-4.0` must be shared under that same licence.
- Every source needs credit. The table and the Credits section below give it, and
  [`NOTICE.md`](NOTICE.md) carries the per-item credits: each PubMed Central article, and each code-tau
  repository's licence text (with any NOTICE file) at the commit used.

The licences are as each source's own card or repository stated them on 2026-12-09. A code-tau row's label is its
repository's main licence; files that repository itself licenses differently (third-party carve-outs listed in its
licence or NOTICE, reproduced in `NOTICE.md`) keep their own terms. Check the source before any use beyond
evaluation.

## Sets

| Set | Prompts | What it measures |
|---|---|---|
| `bench-v1` | 350 | Short prompts: 40 each from GSM8K, MATH500, MBPP, HumanEval, LiveCodeBench, MT-Bench, Alpaca and Arena-Hard v2, and 30 from AIME 2025. Replies are capped at 1,024 tokens. |
| `long-tau-v3` | 320 | Long context at 4–8k, 8–16k and 16–32k prompt tokens. It covers long chat (96 WildChat conversations), long-document tasks and copy-heavy document edits (Federal Register, PubMed Central, UK Hansard), and long outputs (WritingBench, AIME 2025, HMMT Feb 2025; replies up to 16,384 tokens). |
| `code-tau-v3` | 137 | Coding-agent transcripts at 4–8k, 8–16k and 16–32k prompt tokens: the agent has viewed repository files, and the target file is near or far back. There are three tasks: read (answer a question about the code), patch (return a diff) and rewrite (return the whole edited function). Each task is a real commit's message, with the code as of its parent commit. Replies are capped at 1,024 tokens. |

Kestrel's τ for code-tau-v3 was measured on 144 prompts. 7 are left out here because their repository had no
licence file at the commit the prompt was cut from: one each from `pipecat-ai/pipecat-subagents`,
`huggingface/ml-intern`, `TomBadash/Mouser`, `claudioguareschi/opnsense-dashboard-plus`, `lok-i/orcs`,
`tradermonty/claude-trading-skills` and `XortexAI/XMem`.

## Files

Each set has one `<set>/prompts.jsonl`, with one row per prompt:

- `id`, `set`, `group` (the benchmark or slice) and `bucket` (the length band);
- `source`: the benchmark, the document source, or the GitHub `owner/repo`. A code-tau id also carries the commit,
  and whether the target file is near or far;
- `max_new_tokens`: the reply budget the set was decoded with; `prompt_tokens`: the prompt's length;
- `license`: the terms this prompt's text is under (an SPDX id where one exists);
- `prompt`: the full prompt text, Qwen3-4B's chat template included (thinking off). Encoding it with that tokenizer
  (no added special tokens) gives back exactly the token ids that were served.

Tokenizer: `Qwen/Qwen3-4B` at revision `1cfa9a7208912126459214e8b04321603b3df60c`.

## Sources

| Source | Used in | `license` value |
|---|---|---|
| GSM8K ([openai/gsm8k](https://huggingface.co/datasets/openai/gsm8k)) | bench-v1 | `MIT` |
| MATH500 (from [MATH](https://github.com/hendrycks/math)) | bench-v1 | `MIT` |
| AIME 2025 (DeepSpec's eval file) | bench-v1 | `Non-commercial: problems (c) MAA; DeepSpec eval file MIT` |
| MBPP ([google-research-datasets/mbpp](https://huggingface.co/datasets/google-research-datasets/mbpp)) | bench-v1 | `CC-BY-4.0` |
| HumanEval ([openai/openai_humaneval](https://huggingface.co/datasets/openai/openai_humaneval)) | bench-v1 | `MIT` |
| LiveCodeBench ([livecodebench/code_generation_lite](https://huggingface.co/datasets/livecodebench/code_generation_lite)) | bench-v1 | `CC (version unstated); problems from LeetCode, AtCoder, Codeforces` |
| MT-Bench ([FastChat](https://github.com/lm-sys/FastChat)) | bench-v1 | `Apache-2.0` |
| Alpaca ([tatsu-lab/alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca)) | bench-v1 | `CC-BY-NC-4.0` |
| Arena-Hard v2 ([lmarena/arena-hard-auto](https://github.com/lmarena/arena-hard-auto)) | bench-v1 | `Apache-2.0` |
| WildChat ([allenai/WildChat-4.8M](https://huggingface.co/datasets/allenai/WildChat-4.8M)) | long-tau-v3 long chat | `ODC-BY-1.0` |
| Federal Register | long-tau-v3 documents and edits | `Public domain (US government work)` |
| PubMed Central Open Access | long-tau-v3 documents and edits | `CC BY` or `CC0`, per article (all 63 are CC BY; see `NOTICE.md`) |
| UK Parliament Hansard | long-tau-v3 documents and edits | `Open Parliament Licence v3.0` |
| WritingBench ([X-PLUG/WritingBench](https://github.com/X-PLUG/WritingBench)) | long-tau-v3 long outputs | `Apache-2.0` |
| AIME 2025, HMMT Feb 2025 ([MathArena](https://huggingface.co/datasets/MathArena/aime_2025)) | long-tau-v3 long outputs | `CC-BY-NC-SA-4.0` |
| 105 public GitHub repositories | code-tau-v3 | Each repository's own: `MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, or `LicenseRef-Pi3-NonCommercial` for one; texts in `NOTICE.md` |

The bench-v1 prompts are formatted as [DeepSpec](https://github.com/deepseek-ai/DeepSpec) (MIT) formats them in its
`eval_datasets` files.

## Credits

- **GSM8K:** Cobbe et al., "Training Verifiers to Solve Math Word Problems", 2021 (MIT).
- **MATH500:** from MATH, Hendrycks et al., "Measuring Mathematical Problem Solving With the MATH Dataset", 2021 (MIT).
- **MBPP:** Austin et al., "Program Synthesis with Large Language Models", 2021 (CC BY 4.0).
- **HumanEval:** Chen et al., "Evaluating Large Language Models Trained on Code", 2021 (MIT).
- **LiveCodeBench:** Jain et al., "LiveCodeBench: Holistic and Contamination Free Evaluation of Large Language
  Models for Code", 2024.
- **MT-Bench:** Zheng et al., "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena", 2023 (Apache-2.0).
- **Arena-Hard v2:** Li et al., "From Crowdsourced Data to High-Quality Benchmarks: Arena-Hard and BenchBuilder
  Pipeline", 2024 (Apache-2.0).
- **WritingBench:** Wu et al., "WritingBench: A Comprehensive Benchmark for Generative Writing", 2025 (Apache-2.0).
- **DeepSpec:** the bench-v1 prompt formatting (MIT).
- **WildChat:** Zhao et al., "WildChat: 1M ChatGPT Interaction Logs in the Wild", ICLR 2024, released by Ai2
  under ODC-BY. These are real user conversations; Ai2 released them after removing personal information.
- **Alpaca:** Taori et al., "Stanford Alpaca: An Instruction-following LLaMA model", 2023 (CC BY-NC 4.0).
- **MathArena:** the AIME 2025 and HMMT February 2025 problems as MathArena distributes them (CC BY-NC-SA 4.0).
- **UK Hansard:** contains Parliamentary information licensed under the Open Parliament Licence v3.0.
- **Federal Register:** documents from the US Federal Register, a US government work in the public domain.
- **PubMed Central and code-tau repositories:** see [`NOTICE.md`](NOTICE.md), which also reproduces the MIT and
  Apache-2.0 licence texts of the fixed sources above.
