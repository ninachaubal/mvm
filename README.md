# Model Vending Machine (`mvm`)

[![Version: v0.8.0](https://img.shields.io/badge/version-v0.8.0-2a6fdb)](CHANGELOG.md)
[![HF Downloads](https://img.shields.io/badge/dynamic/json?url=https%3A%2F%2Fhuggingface.co%2Fapi%2Fmodels%2Fninachaubal%2Fmvm-theta3b%3Fexpand%3DdownloadsAllTime&query=%24.downloadsAllTime&label=%F0%9F%A4%97%20downloads&color=ffb000)](https://huggingface.co/ninachaubal/mvm-theta3b)
[![License: MIT](https://img.shields.io/badge/license-MIT-4b8b3b)](LICENSE)

> **Experimental Research Prototype:** `mvm` explores how far spec-to-weight synthesis and function-preserving model growth can go on a single desktop GPU on top of a frozen weight-space autoencoder ([`weightspacelabs/theta-3B`](https://huggingface.co/weightspacelabs/theta-3B)). Expect rough edges, honest negative results, and active iteration.

**Model Vending Machine (`mvm`)** turns a natural-language prompt or an **`8,192`-token Markdown specification** into standalone `1B–3B` language models, `86M–150M` multimodal classifiers, and PEFT LoRA adapters — with **zero external training dataset**. On `< 50M` models (`v0.1–v0.5`), `mvm` generated full weights in one `Theta-3B` forward pass with zero optimizer steps; at `1B+`, frozen `Theta-3B` cannot round-trip full dense weights without degrading fluency (`Qwen3-0.6B` NLL `2.36 → 14.35`), so `mvm v0.6–v0.8` uses a **hybrid weight-space + local self-distillation pipeline** around canonical pretrained trunks ($W = W_{\text{trunk}} + \Delta W$):

1. **Weight-space geometry (`Theta-3B` latent flow + isometric expansion):** `< 50 ms` `--arch auto` trunk routing, `--optimize-for` capability steering across `80` profiled `1B` fine-tunes, function-preserving $P_{\text{iso}} \perp P_\perp$ width/depth growth (`26 + 6k` hybrid-RoPE block splicing on `Gemma-3`), and seeding new orthogonal subspaces with `Theta-3B`-synthesized specialist tangents *(pass `--pure-flow` to run `0` gradient steps and isolate flow-only synthesis)*.
2. **Local `AdamW` context distillation (`24–90` steps, no external dataset or teacher):** Compiles strict output schemas (`{"tool_calls": ...}`), `K=5` self-verified consensus rollouts (`maj@5` math, `ast.parse` Python, RFC-8259 JSON), and `--docs` reference facts into the new tangent or orthogonal parameters while KL-anchoring trunk behavior.

![Model Vending Machine (mvm) Architecture](assets/mvm_architecture.png)

Pass a one-line `--prompt` or a multi-page `--prompt-file spec.md` (compiled in a single native forward pass by [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2)), and `mvm` dispenses standard Hugging Face `transformers` or `peft` directories ready to run anywhere without `mvm` installed:

- **Eval-steered `1B`-class causal language models (`AutoModelForCausalLM`, `trust_remote_code=False`):** Synthesizes standalone **`Llama-3.2-1B`** (`1.24B`), **`Gemma-3-1B`** (`1.00B`), **`Qwen3-0.6B`** (`0.60B`), and **`OLMo-2-1B`** (`1.48B`) checkpoints across `80` 9-axis-profiled wild `1B` fine-tunes (`MC`, `MBPP`, `HumanEval`, `GSM8K`, `BBH`, `BFCL` active/irrelevance function calling, `google/IFEval`, conciseness). By default (`--arch auto`), `mvm` ranks all four trunks in `< 50 ms` via `LatentEvalHead` and steers the 32-step ODE toward `--optimize-for` targets — or pin any specific family/license with `--arch {llama,gemma,qwen,olmo}` (`qwen` and `olmo` are Apache-2.0; `llama` and `gemma` carry upstream community licenses).
- **Zero-roster-overlap vision, text, and audio classifiers (`AutoModelFor*Classification`, `trust_remote_code=False`):** Synthesizes `224×224` **`ViT-Base`** (`85.8M`), `8,192`-context **`ModernBERT-Base`** (`149.6M`), and `16kHz` **`Whisper-Small`** (`88.4M`) classifiers across custom arbitrary-$K$ class lists (`--labels`) as a cross-modality generalization proof-of-concept (`57.5%–65.0%` binary accuracy on unseen domains with zero training-roster overlap, tapering toward chance by `K=4`).
- **Joint width & depth outpainting (`1B → 2B / 3B / 4B`, `2×` depth) & `--docs` absorption:** Grows synthesized `1B` seeds wider (`--hidden-size`), deeper (`--layers`, including `26 + 6k` hybrid-RoPE block splicing on `Gemma-3` and middle-band RePaint OT block inpainting), or both simultaneously (`--params 3B`) with **zero external training data and zero external teacher**. Seeds `RMSNorm`-disjoint orthogonal slices $P_1 \perp \dots \perp P_K \subset P_\perp$ ($P_{\text{iso}}^\top P_k = 0$, step-0 logit drift $= 0$) with `Theta-3B` specialist tangents, compensates post-sublayer `RMSNorm` variance in closed form, and runs `72–90` local `AdamW` context-distillation steps on `K=5` self-verified rollouts (and `--docs` manuals) with KL-anchor locking.
- **Closed-loop eval harness (`--eval`, `--candidates N`, `--json`) & coding-agent skill ([skills/mvm/SKILL.md](skills/mvm/SKILL.md)):** Evaluates `## Eval` Markdown rubrics and built-in `val`/`test`-isolated public benchmark suites (`ARC-E`, `ARC-C`, `PIQA`, `HellaSwag`, `BBH`, `MBPP`, `HumanEval`, `GSM8K`, `docs_recall`, `BFCL v3`, `google/IFEval`, `EuroSAT`, `Banking77`, `ESC-50` WAV), ranking $N$ candidate seeds strictly on `val` (`--eval-split val` by default so locked `test` stays hidden during iteration) and auditing the final winner once on `test` (`--eval-dir <dir> --eval-split test`).
- **Universal `AutoLoRA` (`--lora --base-model <any-hf-repo>`):** Auto-discovers linear projections on any Hugging Face CausalLM (from `0.6B–1B` models up to `26.4B–35B` dense, looped-MoE, and hybrid DeltaNet+MoE models on a single `< 36 GiB` GPU), compiles your prompt or `8K` spec into rank-`r` PEFT weights via self-supervised spec context distillation (zero external dataset), and writes standard `adapter_config.json` + `adapter_model.safetensors`.

Every output directory also includes a static **50,000-model `Theta-3B` latent-space map (`theta_atlas.png`)** marking where the synthesized weights landed relative to 50,000 public Hugging Face models.

## Installation

**Requirements:** Python `>= 3.11` and a CUDA or ROCm GPU with **`>= 9 GB` VRAM** for native `1B` synthesis (`~8.5 GB` peak with staged CPU offloading; `12–16 GB` recommended for `2B–4B` width/depth outpainting; CPU fallback works via `--device cpu` with `~16 GB` RAM).

```bash
git clone https://github.com/ninachaubal/mvm.git
cd mvm
python3 -m venv .venv
source .venv/bin/activate

# Install PyTorch >= 2.2 for your platform (CUDA, ROCm, or CPU) first, then install mvm:
pip install -e .
```
*(ROCm users: install your ROCm `torch` wheel before `pip install -e .` so `pip` does not pull a CUDA wheel; see [AGENTS.md](AGENTS.md).)*

On first run, `mvm` downloads [`ninachaubal/mvm-theta3b`](https://huggingface.co/ninachaubal/mvm-theta3b) (`flow` weights + lazy on-demand per-family `bases/<family>.safetensors` shards), [`weightspacelabs/theta-3B`](https://huggingface.co/weightspacelabs/theta-3B), [`google/embeddinggemma-2`](https://huggingface.co/google/embeddinggemma-2), and the requested family trunk into `~/.cache/huggingface`.

## Quick Start

```bash
# 1. Default auto-routing: picks the best 1B trunk (<50ms), steers toward target skills, and searches 3 candidates on val:
mvm --prompt-file ./spec.md --optimize-for "coding,math" --eval --candidates 3 --out ./runs/my-best-1b

# 2. Pin an architecture, outpaint jointly wider + deeper (1B -> 3B), double depth (32L), or absorb --docs:
mvm --arch gemma --params 3B --prompt-file ./spec.md --out ./runs/my-embiggened-gemma-3b
mvm --arch llama --layers 32 --prompt-file ./spec.md --out ./runs/my-llama-32l
mvm --arch llama --hidden-size 3072 --docs ./api_docs/ --prompt-file ./spec.md --out ./runs/my-llama-2p6b

# 3. Synthesize a 224x224 ViT vision, 8K-context ModernBERT text, or 16kHz Whisper audio classifier:
mvm --arch vit --labels "forest,river,residential" \
  --prompt "3-class satellite land-use classifier: forest, river, residential" \
  --out ./runs/my-vit
mvm --arch modernbert --labels "card arrival,lost or stolen card" \
  --prompt "Binary retail banking customer intent classifier: card arrival vs lost or stolen card" \
  --out ./runs/my-modernbert

# 4. Compile a spec-distilled PEFT AutoLoRA adapter for any Hugging Face CausalLM:
mvm --lora --base-model unsloth/Llama-3.2-1B-Instruct --lora-rank 4 \
  --prompt-file ./tool_agent_spec.md --out ./runs/my-llama-lora
```

Load any vended model directory directly in plain `transformers` (`trust_remote_code=False`):

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

tok = AutoTokenizer.from_pretrained("./runs/my-llama-1b", trust_remote_code=False)
llm = AutoModelForCausalLM.from_pretrained(
    "./runs/my-llama-1b", dtype=torch.bfloat16, device_map="auto", trust_remote_code=False
)
```

See **[RECIPES.md](RECIPES.md)** for full CLI & Python recipes (`8K` Markdown spec templates, `## Eval` rubrics, `--arch auto`, `--optimize-for`, `--docs` orthogonal outpainting, `--layers` depth sliding, multimodal classifiers, and `AutoLoRA` attachment with `peft`), **[skills/mvm/SKILL.md](skills/mvm/SKILL.md)** for autonomous coding-agent iteration, or run `mvm --list-menu` to inspect all supported families.

### Output Directory Layout

- `model.safetensors` — synthesized standalone `AutoModel` weights (`bfloat16` for `1B` LLMs, `float32` for classifiers) or PEFT adapter tensors
- `config.json` — standard `transformers` `PretrainedConfig` (`id2label` / `label2id` populated on classifiers), accompanied by official `tokenizer.json` or `preprocessor_config.json` and `mvm_metadata.json`
- `adapter_config.json` + `adapter_model.safetensors` — emitted on `--lora` runs for direct loading via `peft.PeftModel.from_pretrained`
- `eval_report.json` — emitted on `--eval` / `--candidates N` runs (`val` trace, single locked `test` evaluation, rubric gate checks, and actionable iteration recommendations)
- `theta_atlas.png` — static 50,000-model `Theta-3B` t-SNE map highlighting the vended model and its nearest public neighbors
- `verification.json` — `Theta-3B` round-trip manifold audit (`on_theta_manifold`, `roundtrip_global_r2`, `roundtrip_matrix_r2`, 128-d fingerprint, and 50k neighbor lineage)

## Published Checkpoints & Benchmarks

All `v0.8` demo checkpoints are grouped in the **[`mvm v0.8 Demo Checkpoints` Hugging Face Collection](https://huggingface.co/collections/ninachaubal/mvm-v08-demo-checkpoints-6b27363efa481a4771190fd1)**. Full benchmark charts, per-revision public evaluation tables (`MC Avg`, `BBH`, `GSM8K`, `MBPP`, `HumanEval`, `BFCL v3`, `google/IFEval`, and zero-overlap `EuroSAT`/`Banking77`/`ESC-50`), `--pure-flow` ablations, and the `~2×–3×` zero-data scaling analysis live in **[BENCHMARKS.md](BENCHMARKS.md)** (historical tables in **[CHANGELOG.md](CHANGELOG.md)**, raw reports in [`benchmarks/`](benchmarks/), and lab logs in **[JOURNAL.md](JOURNAL.md)**):

| Checkpoints on Hugging Face | Lineage & Topologies | Headline Public Benchmark Highlights |
| --- | --- | --- |
| **[`ninachaubal/embiggened-gemma`](https://huggingface.co/ninachaubal/embiggened-gemma)** | `Gemma-3-1B-IT` grown jointly wider + deeper (`26 + 6k` RoPE blocks: `1.00B` $\to$ `1.89B` $\to$ `3.02B` $\to$ `3.80B`) | Holds `MC Avg` steady across all rungs (`57.43%–57.75%` vs. `57.01%` stock); `3B` (`38L·1856`) hits **`54.50%` `BBH`** (`+2.50` > stock), `1B` / `4B` lift **`BFCL v3` `8.50% → 21.50% / 27.00%`** |
| **[`ninachaubal/Llama-3.2-Slama`](https://huggingface.co/ninachaubal/Llama-3.2-Slama)** | `Llama-3.2-1B-Instruct` outpainted to `1.85B` (`2B`), `2.21B` (`32L`, `2×` depth), and `3.91B` (`4B`) | `2B` (`16L·2560`) hits **`58.48%` `MC Avg`**, **`50.50%` `BBH`** (`+3.00` > stock), **`30.50%` `GSM8K`** (`+3.50` > stock), **`27.44%` `HumanEval`**, and **`35.50%` / `36.50%` native `BFCL v3`** (vs. `21.00%` / `19.50%` stock); `32L` hits **`50.15%` `IFEval`** |
| **[`ninachaubal/solmo`](https://huggingface.co/ninachaubal/solmo)** | Raw unaligned `OLMo-2-0425-1B` Base outpainted to `2.19B` (`2B`), `2.56B` (`32L`, `2×` depth), and `4.01B` (`4B`) | `32L` and `4B` lift **`BFCL v3` from `2.50%` raw Base to `12.50%` and `11.50%`** (ahead of AI2's `OLMo-2-1B-Instruct` at `11.00%`) while holding **`63.08%–63.81%` `MC Avg`** (vs. `62.62%` Base) |
| **[`ninachaubal/mvm-autolora`](https://huggingface.co/ninachaubal/mvm-autolora)** | `9` rank-4 PEFT LoRAs (`0.012%–0.036%` params) on `Inkling-2-Mini` (`26.4B`), `Gemma-4-31B-it` (`31B`), & `Qwen4-35B-A3B` (`35B`) | `0` system tokens at inference (`R² = 0.822–0.829`): **`63.33%–80.00%` strict / `70.00%–86.67%` lenient `BFCL v3`** (`90.0%` irrelevance abstention), **`86.67%–93.33%` strict `####` `GSM8K`**, and **`67.39%–80.43%` `google/IFEval`** |

**Key empirical takeaways (details in [BENCHMARKS.md](BENCHMARKS.md)):**
- **Flow-only vs. hybrid compilation (`--pure-flow`):** `0`-gradient-step `Theta-3B` tangent flow routes trunks in `< 50 ms` (`qwen_0p6b` reaches `63.50%` `BFCL v3`) and preserves `1B` general capability (`20.50%` `BFCL v3` on `Llama-3.2-1B`), while `24–32` local self-distillation steps lift `BFCL v3` to `37.50%` (`29.32% → 56.39%` active AST).
- **`~2×–3×` zero-data outpainting sweet spot:** Without external data or a larger teacher, growing a `1B` seed peaks around `~2B–3B` before hitting the finite self-teaching signal of a `1B` seed; supplying external `--docs` manuals removes that ceiling (`37.5% → 75.0% → 79.2%` closed-book recall across `1.24B → 1.85B → 2.58B`), while eliminating local `AdamW` distillation altogether motivates native multi-scale (`1B–70B+`) weight-space generator training.

## Architecture

1. **Single-Pass `8,192`-Token Specification Compiler (`PromptEncoder`, `google/embeddinggemma-2`):**
   Encodes short CLI prompts or multi-page `--prompt-file` Markdown documents (role, system constraints, JSON tool schemas, `## Eval` rubrics, I/O calibration examples, and class definitions) in one native `8,192`-token `bfloat16` forward pass (`768`-d), pooling both a global document vector and `64` ordered contiguous span tokens via 1D adaptive span pooling alongside `task: classification` per-row label vectors.
2. **Eval-Steered Tangent-Manifold `Theta-3B` Synthesis (`src/mvm/tangent_manifold.py`, `src/mvm/flow_generator.py`):**
   - `mvm v0.8` expands the generator zoo to **`108` gauge-verified public checkpoints across 7 families** (`80` `1B` CausalLMs profiled across 9 capability axes — `mc_reasoning`, `coding`, `math`, `tool_active`, `tool_abstain`, `ifeval`, `conciseness`, `humaneval`, `bbh` — plus `28` zero-overlap `ViT`/`ModernBERT`/`Whisper` classifiers and `710` combinatorial `K=2..10` head sub-tasks), factored around canonical trunks ($W = W_{\text{trunk}} + \Delta W$) into row-wide `[12, D]` balanced SVD tangents normalized to `Theta-3B`'s `0.030` amplitude (modular checkpoint with lazy `bases/<family>.safetensors` and staged CPU offloading keeping `1B` GPU peak at `~8.5 GB`).
   - `SlidingBlockFlowNet` conditions on `EmbeddingGemma 2` spec spans and normalized 9-axis capability deltas while co-training a differentiable **`LatentEvalHead`** $\hat{R}_\psi(c_t, t, \text{bp})$ (with area-pooled block resampling across arbitrary slid depths `L`). At dispense time, $\nabla_{c_t} \langle w, \hat{R}_\psi \rangle$ steers the 32-step midpoint ODE velocity toward `--optimize-for` targets, powers `< 50 ms` **`--arch auto`** trunk selection, and drives RePaint masked OT block inpainting when expanding `--layers`.
3. **Unified 3-Mode Recursive Weight-Filling (`--hidden-size`, `--layers`, `--params`, `--docs`), `Network of Theseus` CKA, & Universal `AutoLoRA` (`src/mvm/outpaint.py`, `src/mvm/theseus.py`, `src/mvm/autolora.py`):**
   - One recursive self-audit, `K=5` self-verified consensus rollout (`maj@5` math, `ast.parse` Python, RFC-8259 JSON, `IFEval`), and KL-anchor-locking loop adapts CausalLM weights across width expansion, depth expansion, joint width+depth growth, and compression (`lm_head` and `embed_tokens` frozen):
     - *Width expansion (`d_target > d_guide`, e.g. `1152 → 1856`, `2048 → 2560 / 3840`):* Mounts multi-draw `Theta-3B` specialist readers (`coding`, `tool_json`, `math`, `reasoning_ifeval`) onto residue-class-disjoint orthogonal slices $P_1, \dots, P_R \subset P_\perp$ ($P_{\text{iso}}^\top P_k = 0$, $P_j^\top \text{diag}(\gamma) P_k \equiv 0$, exact `0.0000` step-0 logit drift) paired with zero-init writer gates and closed-form post-sublayer-norm variance compensation ($\kappa_l = \sqrt{1 + \|\Delta W_k\|_F^2 / \|W\|_F^2}$) on `Gemma-3`.
     - *Depth & joint width+depth expansion (`l_target > l_guide`, e.g. `16L → 32L`, `26L → 32L / 38L`):* Preserves 100% of anchor blocks 1-to-1 (`0.0000` step-0 drift), splices new interstitial blocks into the middle reasoning band (snapping `Gemma-3` `--params` scale-ups to complete `26 + 6k` hybrid-RoPE epochs with phase-matched local/global Q/K & post-norm init and non-overcomplete `n_heads * head_dim <= hidden_size` GQA), and unlocks interstitial depth after orthogonal width rounds.
     - *Compression (`d_target < d_guide`, e.g. `2048 → 1536`):* Preserves `100%` of pretrained attention heads via stock decoupled `head_dim` across `Llama`/`Qwen3`/`Gemma-3`/`OLMo-2` with `RMSNorm`-folded 3-matrix `SwiGLU` spectral warm-start, then recursively re-packs high-KL skills and `--docs` across progressive block stages (`ViT` / encoder morphing uses stage-wise `Network of Theseus` Linear CKA).
   - `--lora` auto-discovers linear projections inside any Hugging Face CausalLM (including `< 36 GiB` single-GPU loaders for `26.4B` `Inkling-2-Mini`, `31B` `Gemma-4-31B-it`, and `35B` `Qwen4-35B-A3B`), distills specifications via self-supervised context distillation, and applies exact thin-QR SVD + PEFT gauge equilibration $(c B, c A, \alpha / c^2)$ onto `Theta-3B`'s `0.030` manifold.

## Verification & Security

Every dispense (or `mvm --verify-dir <path>`) runs an automatic data-free audit saved to `verification.json` and `theta_atlas.png`, with remote code execution disabled by default (`USE_HUB_KERNELS=0`, `trust_remote_code=False` across all `transformers` loaders, and pickle-free `safetensors` Hub checkpoints):
- **Native `transformers` Reload & Smoke Generation:** Reloads every standalone model strictly via `AutoConfig` + `AutoModel*.from_pretrained(out_dir, trust_remote_code=False)` (checking 100% parameter finiteness and running a live sample completion on causal LMs).
- **Stratified & Full `Theta-3B` Round-Trip (`ŵ → z' → w̃`):** Checks 100% `LAPE` store resolution across every tensor and runs a full (`≤ 40M` params) or key-order-preserving first/last-block stratified (`> 40M` params, `< 8s` on `1.24B` `Llama`) `Theta-3B` encode-decode round-trip, verifying `roundtrip_global_r2`, `roundtrip_matrix_r2`, `roundtrip_weight_cosine`, and `latent_token_norm_mean` near `Theta-3B`'s $\sqrt{128} \approx 11.31$ shell.
- **50,000-Model Atlas Projection:** Queries the pooled 128-d fingerprint against Weight Space Labs' 50,000-model `theta-embeddings` corpus and renders the neighborhood beacon in `theta_atlas.png`.
- **`--eval` Code-Execution Subprocess Note:** Like standard `human-eval` / `MBPP` harnesses, `mvm --eval` executes model-generated Python completions (`MBPP`, `HumanEval`, and custom `python_assert` probes) in a local timed `subprocess` without container isolation; run `--eval` inside a container or VM when evaluating untrusted specifications or third-party checkpoints.

## Upstream Attribution & Derivative Model Licenses

`mvm`'s source code and `LapeFlowTransformer` generator architecture are MIT-licensed. Canonical family trunks are downloaded separately from their upstream Hugging Face repositories on demand (`weightspacelabs/theta-3B`, `google/embeddinggemma-2`, Meta `Llama 3.2`, Google `Gemma 3`, Alibaba `Qwen3`, AI2 `OLMo 2`, Google `ViT`, Answer.AI `ModernBERT`, and OpenAI `Whisper`). Standalone models or adapters vended onto `Llama 3.2` or `Gemma 3` trunks inherit the upstream **Meta Llama 3.2 Community License** (including its `"Llama"` prefix naming rule for distributed derivatives) or **Google Gemma Terms of Use**, respectively.

## References

- **Theta-3B (Weight-Space Autoencoder & 50k Model Atlas):** Weight Space Labs & University of St. Gallen (2026) — [weightspacelabs.ai/theta](https://weightspacelabs.ai/theta/) · [huggingface.co/weightspacelabs/theta-3B](https://huggingface.co/weightspacelabs/theta-3B)
- **EmbeddingGemma (`google/embeddinggemma-2` Long-Context Spec Conditioning):** Google DeepMind — [huggingface.co/google/embeddinggemma-2](https://huggingface.co/google/embeddinggemma-2) · [arXiv:2509.20354](https://arxiv.org/abs/2509.20354)
- **SANE (Sequential Autoregressive Neural Embeddings):** Konstantin Schürholt, Michael W. Mahoney, and Damian Borth — *Towards Scalable and Versatile Weight Space Learning* (ICML 2024) — [arXiv:2406.09997](https://arxiv.org/abs/2406.09997)
- **Network of Theseus (Stage-Wise Architecture Morphing):** *Network of Theseus* (2025) — [arXiv:2512.04198](https://arxiv.org/abs/2512.04198)
- **Centered Kernel Alignment (CKA):** Simon Kornblith, Mohammad Norouzi, Honglak Lee, and Geoffrey Hinton — *Similarity of Neural Network Representations Revisited* (ICML 2019) — [arXiv:1905.00414](https://arxiv.org/abs/1905.00414)
- **Rectified Flow & Flow Matching:**
  - Xingchao Liu, Chengyue Gong, and Qiang Liu — *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow* (ICLR 2023) — [arXiv:2209.03003](https://arxiv.org/abs/2209.03003)
  - Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le — *Flow Matching for Generative Modeling* (ICLR 2023) — [arXiv:2210.02747](https://arxiv.org/abs/2210.02747)
- **Diffusion Transformers (DiT / AdaLN-Zero):** William Peebles and Saining Xie — *Scalable Diffusion Models with Transformers* (ICCV 2023) — [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)
- **Graph HyperNetworks (GHN-3):** Boris Knyazev, Doha Hwang, and Simon Lacoste-Julien — *Can We Scale Transformers to Predict Parameters of Diverse ImageNet Models?* (ICML 2023) — [arXiv:2303.04143](https://arxiv.org/abs/2303.04143)
- **Permutation Symmetry & Gauge Alignment (Git Re-Basin):** Samuel K. Ainsworth, Jonathan Hayase, and Siddhartha Srinivasa — *Merging Models modulo Permutation Symmetries* (ICLR 2023) — [arXiv:2209.04836](https://arxiv.org/abs/2209.04836)
- **Log-$N$ QK Attention Scaling for Stretched Context Windows:** David Chiang and Peter Cholak — *Overcoming a Theoretical Limitation of Self-Attention* (ACL 2022) — [arXiv:2202.12172](https://arxiv.org/abs/2202.12172)
- **LoRA (Low-Rank Adaptation):** Edward J. Hu, Yelong Shen, Phillip Wallis, Zeyuan Allen-Zhu, Yuanzhi Li, Shean Wang, Lu Wang, and Weizhu Chen — *Low-Rank Adaptation of Large Language Models* (ICLR 2022) — [arXiv:2106.09685](https://arxiv.org/abs/2106.09685)
