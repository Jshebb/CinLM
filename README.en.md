# CinLM

[Português](README.md) · **English**

**A Brazilian Portuguese language model I trained from scratch to see what I could build with one cloud GPU and a laptop.**

CinLM started as a personal project. I wanted to understand how a model learns Portuguese, why it sometimes repeats itself, and what changes when I modify part of its architecture. Building one myself was a way to explore those questions and have fun with the process.

The result was **CinLM-1B-A200M**, an experimental model with **1.01 billion parameters**, about **204 million of them active per token**. I pretrained it on **2 billion tokens in 30.6 hours** on a single NVIDIA A100. I then used a laptop to test the chat model, optimize inference, and experiment with longer context and direct interventions in the model's memory.

[Weights on Hugging Face](https://huggingface.co/jhse/CinLM-1B-A200M-Chat-V5-ACT-DPO) · [Technical report](paper/)

## Try the chat

From the repository root, install the package and download the chat checkpoint. The BF16 weights are about **1.92 GB** on disk.

```bash
python -m pip install -e .
python -c "from huggingface_hub import snapshot_download; snapshot_download('jhse/CinLM-1B-A200M-Chat-V5-ACT-DPO', local_dir='artifacts/cinlm_1b_v5_act_dpo_hf')"
```

Start the server and open [localhost:8088](http://127.0.0.1:8088) to chat in your browser. The server also exposes an OpenAI-compatible `/v1/chat/completions` endpoint.

```bash
python scripts/serve_chat.py --port 8088 --model cinlm-1b-v5-act-dpo-hf
```

To chat from the terminal, run the interactive script.

```bash
python scripts/chat_ptbr.py --checkpoint artifacts/cinlm_1b_v5_act_dpo_hf
```

Try asking for a short explanation in Portuguese, then ask for a revision in a specific format. The model still struggles with asking clarifying questions, correcting its own answers, and following some formats.

## What I tried

### How much faster could inference run on a laptop?

After profiling the code on an RTX 5070 Ti, I brought a 120-case evaluation down from **356.9 s to 55.8 s**. That was a **6.4× speedup** over my PyTorch reference implementation on the same evaluation.

In a separate test, the **SFT checkpoint** generated **29.4 tokens/s** in FP16 on a MacBook Neo with an A18 Pro, with peak process memory of **3.39 GB**.

### What changes when I update a small fraction of the weights?

I tried LoRA and ACT-DPO to improve the model's replies in Portuguese. The published chat version raised the average score across categories from **15.3% to 21.2%** on 80 conversation cases. The final score gives a sense of how much room there is to improve. The examples are available in the [conversation benchmark](benchmarks/conversation_ptbr/).

### What happens with a longer context?

I applied YaRN and LoRA to the five global attention layers to extend an experimental variant from **2,048 to 8,192 tokens**. In a synthetic test, it retrieved associations across distances of up to **7,168 tokens**. The published chat checkpoint has a **2,048-token** context window.

### Can I edit what the model retrieves from memory?

I tried transferring representations of facts between models and writing new associations directly into Engram memory. The transfer got fewer answers right when I rephrased the questions, and the direct writes failed. This was one of my favorite experiments because I could see where each idea broke down. [Experiment script](scripts/platos_key_scale.py) · [Technical report](paper/)

I also compared **CinLM-Base** with other models on a small sample of six Portuguese Wikipedia articles. CinLM scored **0.8380 bits per byte** (lower is better), compared with **0.8961** for Qwen3-0.6B-Base and **0.8113** for Tucano-160m. I used that sample as a reference for how well the model predicted Portuguese text.

## Explore the code

- [Model](src/cinlm/) combines local and global attention, Engram memory for n-gram lookups, and a sparse ReLU² MoE with two routed experts per token and one shared expert.
- [Interpretability](src/cinlm/interpretability.py) includes tools to inspect how components contribute to logits and test interventions.
- [Presets](src/cinlm/config.py) include a **260-million-parameter** model with about **101 million active per token**, plus smaller configurations for experimenting with attention, memory, and experts.
- [Colab notebook](notebooks/CinLM_Colab_G4.ipynb) is a starting point for training with the 260M preset.
- [Scripts](scripts/) cover training, chat, evaluation, and profiling.
- [Technical report](paper/) covers the architecture, evaluation methods, and figures.

<details>
<summary>Commands for exploring the experiments</summary>

The evaluation, context extension, and memory scripts use a local `.pt` checkpoint and tokenizer at the paths below. The chat download above provides weights in `safetensors` format.

```bash
# Evaluate on the 120-case conversation development split
python scripts/eval_conversation.py --bench benchmarks/conversation_ptbr/dev.jsonl --checkpoints V5DPO=checkpoints/v5_act_dpo.pt --tokenizer data/cinlm_bpe_32k.json

# Extend the context window from 2K to 8K
python scripts/extend_context_8k.py --init-from checkpoints/v5_act_dpo.pt --tokenizer data/cinlm_bpe_32k.json --out-ckpt checkpoints/v5_act_dpo_8k.pt

# Test fact transfer and direct writes to Engram memory
python scripts/platos_key_scale.py --checkpoint checkpoints/v5_act_dpo.pt --tokenizer data/cinlm_bpe_32k.json

# Generate the figures for the report
python paper/generate_figures.py
```

To run the test suite, install the development dependencies and run pytest.

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
```

</details>

## License

[Apache 2.0](LICENSE).
