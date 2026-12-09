---
license: apache-2.0
base_model: Qwen/Qwen3-4B
pipeline_tag: text-generation
tags:
  - speculative-decoding
  - draft-model
  - vllm
  - linear-attention
---

# Kestrel: a long-context speculative-decoding drafter for Qwen3-4B

Kestrel is a draft model for speculative decoding with **Qwen/Qwen3-4B** as the target. It follows
DSpark: it drafts a block of 7 tokens in one forward pass, reads the
target's hidden states (layers 1, 9, 17, 25, 33), and has a Markov head and a confidence head. Where
DSpark stacks five attention layers, Kestrel uses four:

- **3 × KDA** (Kimi Delta Attention, a gated linear-attention layer). Each holds a fixed 1 MiB state
  (32 heads × 128 × 128, bf16) instead of a KV cache that grows with the context.
- **1 × full attention without positional encoding (NoPE).**

Because most of its memory is fixed-size, Kestrel's acceptance stays flat as prompts get longer, while
an all-attention drafter's falls.

## Results

Served in vLLM 0.34.0 with the `kestrel-vllm` plugin, greedy, on one H100. τ is the mean number of
tokens committed per target verification pass, the bonus token included. The baseline is a
DSpark-style drafter (5 × attention) trained on the same data.

| Prompt set | Kestrel τ | DSpark-style τ |
|---|---|---|
| Short prompts: chat, code and math (350) | 3.78 | 3.82 |
| Long context, pooled (318) | 3.67 | 3.36 |
| Long context, 16–32k tokens | 3.42 | 2.60 |
| Long-document edits | 4.91 | 2.31 |
| Code edits (144) | 3.66 | 3.14 |

End-to-end throughput relative to the DSpark-style drafter on the same GPU: 0.95–0.99× on short
prompts, 1.08–1.10× at 4–8k tokens, 1.23–1.34× at 8–16k, 1.2–1.4× at 16–32k, and about 1.0× on
long outputs.

## Usage

Kestrel's layers are not built into vLLM. Install the plugin, which registers the
`KdaNopeDSparkModel` class and the `kda_nope_dspark` method through vLLM's plugin entry point:

```bash
pip install "kestrel-vllm[vllm] @ git+https://github.com/karthikb19/kestrel-vllm"
```

```python
from vllm import LLM, SamplingParams

llm = LLM(
    model="Qwen/Qwen3-4B",
    speculative_config={
        "method": "kda_nope_dspark",
        "model": "{{repo_id}}",
        "num_speculative_tokens": 7,
    },
)
params = SamplingParams(temperature=0.0, max_tokens=256)
messages = [{"role": "user", "content": "Explain KV caches."}]
outputs = llm.chat(messages, params, chat_template_kwargs={"enable_thinking": False})
print(outputs[0].outputs[0].text)
```

## Limitations

- Needs a CUDA GPU: the KDA kernels are Triton. Only tested on H100 with vLLM 0.34.0.
- Trained and measured with Qwen3-4B's thinking mode off.
- Speculative decoding does not change what the target would output, up to bf16 rounding
  differences between a verification pass and a plain decoding step.
