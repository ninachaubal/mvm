# `mvm` Benchmarks, Scaling Studies, & Published Checkpoints (`v0.8.0`)

All evaluation numbers across `mvm` and its published checkpoints come from **established public benchmarks** (`bfloat16`, `trust_remote_code=False`, `USE_HUB_KERNELS=0`, zero home-made tasks):
- **`MC Avg` (`n=5,010`):** Byte-length-normalized log-likelihood (`acc_norm`) averaged across `ARC-Easy` (`n=1,000`), `ARC-Challenge` (`n=1,172`), `PIQA` (`n=1,838`), and `HellaSwag` (`n=1,000`).
- **`BBH` (`n=200`):** `lukaemon/bbh` locked-test (`split="test"`).
- **`GSM8K` (`n=200` standalone / `n=30` `26B–35B` `AutoLoRA`):** `openai/gsm8k` exact numeric match (4-shot CoT on standalone `1B–4B` models; 0-shot strict `#### <number>` on `26.4B–35B` `AutoLoRA`).
- **`MBPP` (`n=150`):** `google-research-datasets/mbpp` (`sanitized`) 3-shot Python execution `pass@1`.
- **`HumanEval` (`n=164`):** Full `openai/openai_humaneval` execution `pass@1`.
- **`BFCL v3` (`n=200` standalone / `n=30` `26B–35B` `AutoLoRA`):** `gorilla-llm/Berkeley-Function-Calling-Leaderboard` locked-test AST (`simple`, `multiple`, `parallel`, and `irrelevance` abstention).
- **`IFEval` (`n=225` standalone / `n=30` `26B–35B` `AutoLoRA`):** `google/IFEval` locked-test across all `24` deterministic rule families.
- **Zero-overlap multimodal classifiers:** `timm/eurosat-rgb` (`ViT`), `mteb/banking77` (`ModernBERT`), and uncompressed `16kHz` RIFF WAV `ashraq/esc50` (`Whisper`).

*(Note on sample variance: 1–3 point differences on `n=150..225` suites are within sample noise. Per-version historical tables live in [CHANGELOG.md](CHANGELOG.md) and lab notes live in [JOURNAL.md](JOURNAL.md).)*

---

## 1. Published Hugging Face Checkpoint Families ([`mvm v0.8 Demo Checkpoints` Collection](https://huggingface.co/collections/ninachaubal/mvm-v08-demo-checkpoints-6b27363efa481a4771190fd1))

| Repository | Lineage / Base | Rungs / Revisions | What It Tests |
| --- | --- | --- | --- |
| **[`ninachaubal/embiggened-gemma`](https://huggingface.co/ninachaubal/embiggened-gemma)** | `unsloth/gemma-3-1b-it` (`Gemma-3` license) | `main` (`3B`: `3.02B, 38L·1856`), `1B` (`1.00B`), `2B` (`1.89B, 32L·1536`), `4B` (`3.80B, 38L·2048`) | Simultaneous width + `26 + 6k` hybrid-RoPE block depth growth (`1B → 4B`) from one Markdown spec |
| **[`ninachaubal/Llama-3.2-Slama`](https://huggingface.co/ninachaubal/Llama-3.2-Slama)** | `unsloth/Llama-3.2-1B-Instruct` (`Llama 3.2` license) | `main` (`2B`: `1.85B, 16L·2560`), `1B` (`1.24B`), `32L` (`2.21B, 2×` depth), `4B` (`3.91B, 16L·3840`) | Orthogonal width outpainting (`d=2048 → 2560 / 3840`) vs. `2×` middle-band depth unrolling (`16L → 32L`) |
| **[`ninachaubal/solmo`](https://huggingface.co/ninachaubal/solmo)** | `allenai/OLMo-2-0425-1B` Raw Base (`Apache-2.0`) | `main` (`32L`: `2.56B, 2×` depth), `1B` (`1.48B`), `2B` (`2.19B, 16L·2560`), `4B` (`4.01B, 16L·3584`) | Growing an unaligned raw pretrained base (`chat_template=None`) into a `2.2B–4.0B` tool-calling & reasoning model |
| **[`ninachaubal/mvm-autolora`](https://huggingface.co/ninachaubal/mvm-autolora)** | `Inkling-2-Mini` (`26.4B`), `Gemma-4-31B-it` (`31B`), `Qwen4-35B-A3B` (`35B`) (`MIT` adapters) | `9` rank-4 PEFT subfolders (`adapters/<model>-{ifeval,bfcl,gsm8k}`, `0.012%–0.036%` params) | Zero-data spec context distillation into `< 36 GiB` single-GPU `26.4B–35B` LoRAs (`0` system tokens at inference) |
| **[`ninachaubal/mvm-theta3b`](https://huggingface.co/ninachaubal/mvm-theta3b)** | `weightspacelabs/theta-3B` + `google/embeddinggemma-2` (`MIT`) | `main` / `@v0.8` (`@v0.3`–`@v0.7` archived) | Unified 9-axis eval-steered `LapeFlowTransformer` + `LatentEvalHead` + modular 7-family tangent bases (`193 MiB`) |

---

## 2. Embiggened-Gemma (`1B → 4B` Joint Width & Depth Outpainting)

![Embiggened-Gemma: 1B to 4B Width & Depth Outpainting](assets/mvm_v08_embiggened_gemma.png)

| Checkpoint ([`ninachaubal/embiggened-gemma`](https://huggingface.co/ninachaubal/embiggened-gemma)) | Topology | Params | `Theta-3B` $R^2$ | `MC Avg` | `BBH` | `GSM8K` | `MBPP` | `HumanEval` | `BFCL v3` | `IFEval` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `gemma-3-1b-it` *(Stock Trunk)* | `26L · d=1152` (`4Q/1KV`) | `1.00B` | — | `57.01%` | `52.00%` | `29.00%` | `50.00%` | `27.44%` | `8.50%` | `48.97%` |
| **`embiggened-gemma-1B`** *(`1B`)* | `26L · d=1152` (`4Q/1KV`) | `1.00B` | `0.930` | `56.37%` | `50.50%` | `23.50%` | `46.00%` | `25.61%` | `21.50%` | `48.08%` |
| **`embiggened-gemma-2B`** *(`2B`)* | `32L · d=1536` (`4Q/1KV`, `+6L`) | `1.89B` | `0.926` | `57.53%` | `48.00%` | `22.50%` | `34.00%` | `23.78%` | `18.00%` | `42.77%` |
| **`embiggened-gemma-3B`** *(`main` / `3B`)* | `38L · d=1856` (`4Q/1KV`, `+12L`) | **`3.02B`** | `0.931` | **`57.75%`** | **`54.50%`** | `24.00%` | `40.67%` | `22.56%` | `7.50%` | `43.95%` |
| **`embiggened-gemma-4B`** *(`4B`)* | `38L · d=2048` (`8Q/2KV`, `+12L`) | `3.80B` | `0.930` | `57.43%` | `49.50%` | `22.00%` | `34.00%` | `24.39%` | **`27.00%`** | `40.41%` |

- **`26 + 6k` Hybrid-RoPE Block Splicing:** `Gemma-3` alternates 5 local sliding-window layers (`theta=1e4`) + 1 global full-attention layer (`theta=1e6`) per 6-layer block. Stepping depth in `+6` increments (`32L`, `38L`) splices complete `[5 local + 1 global]` blocks into the middle reasoning layers with phase-matched Q/K & post-norm reference gains while closed-form post-sublayer-norm variance compensation prevents orthogonal $P_\perp$ energy from damping trunk circuits.
- **Reasoning Retention (`3B`) vs. Function-Calling Capacity (`4B`):** Keeping `d < 2048` at `~3B` (`38L · d=1856`) preserves native `4Q/1KV` attention heads (`4 × 256 <= d`), giving the strongest general-reasoning & coding retention among the expanded rungs (`57.75%` `MC Avg`, `54.50%` `BBH`, `40.67%` `MBPP`, `43.95%` `IFEval`), whereas widening to `~4B` (`38L · d=2048`) unlocks the highest function-calling gain on `BFCL v3` (`27.00%` overall vs. `8.50%` stock; `61.19%` vs. `20.90%` on `BFCL_v3_simple` and `39.39%` vs. `6.06%` on `BFCL_v3_multiple`).

---

## 3. `Slama` (`Llama-3.2`) & `solmo` (`OLMo-2` Raw Base): `2×` Depth & `~4B` Width

![Scaling Synthesized 1B LLMs to 2x Depth & 4B Width](assets/mvm_v08_release.png)

### `Llama-3.2-Slama` ([`ninachaubal/Llama-3.2-Slama`](https://huggingface.co/ninachaubal/Llama-3.2-Slama))

| Checkpoint (`revision=`) | Topology | Params | `Theta-3B` $R^2$ | `MC Avg` | `BBH` | `GSM8K` | `MBPP` | `HumanEval` | `BFCL v3` *(native)* | `IFEval` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Llama-3.2-1B-Instruct` *(Stock Trunk)* | `16L · d=2048` | `1.24B` | — | `58.42%` | `47.50%` | `27.00%` | `52.00%` | `26.83%` | `21.00%` *(`19.50%`)* | `48.97%` |
| **`Llama-3.2-Slama-1B`** *(`1B`)* | `16L · d=2048` | `1.24B` | `0.925` | `58.08%` | `44.50%` | `25.50%` | `50.00%` | `26.22%` | **`37.50%`** | `46.31%` |
| **`Llama-3.2-Slama-32L`** *(`32L`)* | `32L · d=2048` (`2×` depth) | `2.21B` | `0.925` | `58.10%` | `46.00%` | `27.50%` | `42.00%` | `22.56%` | `36.00%` *(`35.00%`)* | **`50.15%`** |
| **`Llama-3.2-Slama-2B`** *(`main` / `2B`)* | `16L · d=2560` | **`1.85B`** | `0.909` | **`58.48%`** | **`50.50%`** | **`30.50%`** | `48.67%` | **`27.44%`** | `35.50%` *(`36.50%`)* | `46.02%` |
| **`Llama-3.2-Slama-4B`** *(`4B`)* | `16L · d=3840` | `3.91B` | `0.902` | `58.32%` | `48.50%` | `28.50%` | `46.67%` | `26.83%` | `22.50%` *(`36.00%`)* | `48.38%` |

### `solmo` ([`ninachaubal/solmo`](https://huggingface.co/ninachaubal/solmo))

| Checkpoint (`revision=`) | Topology | Params | `Theta-3B` $R^2$ | `MC Avg` | `BBH` | `GSM8K` | `MBPP` | `HumanEval` | `BFCL v3` | `IFEval` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `OLMo-2-0425-1B` *(Stock Raw Base Trunk)* | `16L · d=2048` | `1.48B` | — | `62.62%` | `43.00%` | `31.00%` | `15.33%` | `7.93%` | `2.50%` | `38.94%` |
| `OLMo-2-0425-1B-Instruct` *(AI2 Post-Trained Ref.)* | `16L · d=2048` | `1.48B` | — | `62.29%` | `48.50%` | `58.50%` | `25.33%` | `15.24%` | `11.00%` | `64.31%` |
| **`solmo-1B`** *(`1B`)* | `16L · d=2048` | `1.48B` | `0.900` | `63.24%` | `44.50%` | `30.00%` | `12.00%` | `8.54%` | `0.00%` | `27.14%` |
| **`solmo-32L`** *(`main` / `32L`)* | `32L · d=2048` (`2×` depth) | **`2.56B`** | `0.900` | `63.08%` | `44.00%` | `30.50%` | `12.67%` | `3.66%` | **`12.50%`** | `33.63%` |
| **`solmo-2B`** *(`2B`)* | `16L · d=2560` | `2.19B` | `0.922` | **`63.81%`** | `39.50%` | `29.00%` | `8.67%` | `4.27%` | `7.00%` | `26.55%` |
| **`solmo-4B`** *(`4B`)* | `16L · d=3584` | `4.01B` | `0.937` | `63.46%` | `41.00%` | `28.50%` | `11.33%` | `5.49%` | `11.50%` | `30.68%` |

### Why Zero-Data Outpainting Peaks Around `~2×–3×` Seed Size (`~2B–3B`)

Across `Embiggened-Gemma`, `Slama`, and `solmo`, outpainting a `1B` seed with **zero external data and zero teacher distillation** consistently yields real gains up to **`~2B–3B` (`1.5×–3×` the `1B` trunk)** and then plateaus or softens slightly at `~4B`:

1. **Finite self-teaching information budget ($K = 0$):** Without external data or a larger teacher, every new orthogonal subspace is populated from `Theta-3B`'s `1B` tangent bank (`3–4` learned capability directions) and `~10–12` self-verified consensus rollouts (`~1.5K` tokens) sampled from the `1B` seed itself. At `~2B–3B`, three orthogonal specialist slices (`coding`, `tool_json`, `math`) fill real capacity without colliding with trunk circuits. By `~4B`, there is no new signal left to write into the extra rank, so optimizing larger adapters against the same short rollouts overfits to rollout phrasing rather than adding general knowledge.
2. **GQA head-cloning threshold (`4Q → 8Q` at `d >= 2048` on `Gemma-3`):** Below `d=2048` (`1B`, `~2B`, and `~3B` at `d=1856`), `Gemma-3` keeps its native `4Q/1KV` heads (`4 × 256 <= d`). Stepping to `d=2048` (`~4B`) doubles GQA to `8Q/2KV`; without large-scale pretraining data to break symmetry between cloned twin heads, gradient signal splits across duplicate heads.
3. **Adding external content (`--docs`) removes the ceiling — and motivates native multi-scale weight-space training:** When `--docs` supplies real new information to pack into the added orthogonal width (e.g. a 24-entry unseen systems manual with `0.0%` stock recall and zero manual text in the test prompt), closed-book exact recall keeps climbing with width (**`37.5%` at `1.24B` $\to$ `75.0%` at `1.85B` $\to$ `79.2%` at `2.58B`** on `val`, and **`33.3% → 50.0%`** exact / **`48.2% → 63.9%`** token recall on held-out `test` phrasings) alongside `MBPP` (**`51.0% → 52.0% → 54.0%`**). Eliminating the local `AdamW` self-distillation bridge altogether and generating `3B–70B+` weights directly in one pass requires training a weight-space foundation model natively across multi-scale checkpoints rather than sitting on top of a frozen `1B`-bounded prior.

---

## 4. `AutoLoRA` on Frozen `26.4B–35B` Open-Weight LLMs ([`ninachaubal/mvm-autolora`](https://huggingface.co/ninachaubal/mvm-autolora))

![AutoLoRA Spec-Compiled Rank-4 PEFT Adapters on 26B–35B LLMs](assets/mvm_v08_autolora.png)

`mvm --lora` compiles declarative Markdown specifications into rank-4 PEFT LoRA weights (`0.012%–0.036%` of base parameters, `9/9` `on_theta_manifold=True`, `R² = 0.822–0.829`) on a single `< 36 GiB` GPU via packed NVFP4/MXFP8 (`thinkingmachines/Inkling-2-Mini` `26.4B`), shard-streamed per-row Int8 (`google/gemma-4-31B-it` `31B`), and OS-`mmap` PLE (`Qwen/Qwen4-35B-A3B` `35B`), running at inference time with **`0` system prompt tokens**:

| Subfolder (`ninachaubal/mvm-autolora`) | Frozen Base Model | Task (`n=30`) | LoRA Params | `Theta` $R^2$ | Unprompted (`0` tok) | Minimal-Prompt Base | Full-Spec Prompted Base | **`+ AutoLoRA` (`0` tok)** |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `adapters/inkling2-mini-bfcl` | `Inkling-2-Mini` (`26.4B`) | `BFCL v3` | `3.08M` (`0.012%`) | `0.8245` | `0.00%` *(`10.0%` len.)* | `70.00%` *(`88` tok; `70.0%` irrel.)* | `76.67%` *(`2242` tok; `90.0%` irrel.)* | **`73.33%`** *(`80.0%` len., `90.0%` irrel.)* |
| `adapters/inkling2-mini-gsm8k` | `Inkling-2-Mini` (`26.4B`) | `GSM8K` | `3.08M` (`0.012%`) | `0.8246` | `0.00%` `####` *(`80.0%` math)* | `90.00%` *(`26` sys, `99` out)* | `93.33%` *(`1317` sys, `65` out)* | **`93.33%`** *(`0` sys, `58` out)* |
| `adapters/inkling2-mini-ifeval` | `Inkling-2-Mini` (`26.4B`) | `google/IFEval` | `3.08M` (`0.012%`) | `0.8234` | `63.33%` / `67.39%` | — *(in user prompt)* | `70.00%` / `78.26%` *(`1922` tok)* | **`60.00%` / `67.39%`** |
| `adapters/gemma-4-31b-it-bfcl` | `Gemma-4-31B-it` (`31B`) | `BFCL v3` | `11.25M` (`0.036%`) | `0.8293` | `0.00%` *(`10.0%` len.)* | `80.00%` *(`71` tok; `90.0%` irrel.)* | `76.67%` *(`1778` tok; `90.0%` irrel.)* | **`80.00%`** *(`86.7%` len., `90.0%` irrel.)* |
| `adapters/gemma-4-31b-it-gsm8k` | `Gemma-4-31B-it` (`31B`) | `GSM8K` | `11.25M` (`0.036%`) | `0.8287` | `0.00%` `####` *(`53.3%` math)* | `20.00%` *(`26` sys, `187` out)* | `96.67%` *(`1297` sys, `75` out)* | **`90.00%`** *(`0` sys, `82` out)* |
| `adapters/gemma-4-31b-it-ifeval` | `Gemma-4-31B-it` (`31B`) | `google/IFEval` | `11.25M` (`0.036%`) | `0.8283` | `70.00%` / `78.26%` | — *(in user prompt)* | `93.33%` / `93.48%` *(`1679` tok)* | **`76.67%` / `80.43%`** |
| `adapters/qwen4-35b-a3b-bfcl` | `Qwen4-35B-A3B` (`35B`) | `BFCL v3` | `4.79M` (`0.014%`) | `0.8224` | `0.00%` *(`33.3%` len.)* | `73.33%` *(`68` tok; `90.0%` irrel.)* | `80.00%` *(`1716` tok; `90.0%` irrel.)* | **`63.33%`** *(`70.0%` len., `90.0%` irrel.)* |
| `adapters/qwen4-35b-a3b-gsm8k` | `Qwen4-35B-A3B` (`35B`) | `GSM8K` | `4.79M` (`0.014%`) | `0.8237` | `0.00%` `####` *(`60.0%` math)* | `43.33%` *(`27` sys, `169` out)* | `96.67%` *(`1309` sys, `80` out)* | **`86.67%`** *(`0` sys, `89` out)* |
| `adapters/qwen4-35b-a3b-ifeval` | `Qwen4-35B-A3B` (`35B`) | `google/IFEval` | `4.79M` (`0.014%`) | `0.8220` | `36.67%` / `50.00%` | — *(in user prompt)* | `53.33%` / `63.04%` *(`1701` tok)* | **`63.33%` / `67.39%`** |

---

## 5. Held-Out `1B` Routing, `--pure-flow` Ablation, `--docs` Absorption, & Zero-Overlap Classifiers

All `mvm --eval` metrics enforce strict `val` (even-indexed items) vs. **locked `test` (odd-indexed items, evaluated once)** isolation. The `--pure-flow` row separates `0`-gradient-step `Theta-3B` tangent flow from post-decode self-supervised spec compilation on `BFCL v3`, and the classifier rows evaluate strictly on **zero-roster-overlap** benchmarks (`timm/eurosat-rgb`, `mteb/banking77`, and uncompressed `16kHz` `ashraq/esc50` WAV — included as an honest non-memorization baseline, above chance on binary/`K=3` splits while tapering near chance at `K=4`):

| Pillar / Family | Loader / Flags | Params | Locked `split="test"` Public Benchmark Results | Manifold $R^2$ |
| --- | --- | ---: | --- | ---: |
| **Eval-Steered `1B` LLMs & `--arch auto`** | `AutoModelForCausalLM` (`llama`, `gemma`, `qwen`, `olmo`) | `0.60B – 1.48B` | `--arch auto` routes coding $\to$ `gemma` ($R^2 = \mathbf{0.930}$), math & function-calling $\to$ `qwen` ($R^2 = \mathbf{0.973}$); locked `test`: **`qwen_0p6b`** **`47.22%` MBPP / `35.00%` strict `####` GSM8K / `63.50%` BFCL v3 (`82.09%` simple, `84.85%` multiple, `59.70%` irrelevance) / `48.65%` IFEval** ($R^2 = \mathbf{0.973}$); **`olmo_1b`** **`63.24%` MC (`76.61%` PIQA, `43.60%` ARC-C) / `44.50%` BBH** ($R^2 = \mathbf{0.900}$); **`llama_1b`** **`58.08%` MC / `50.00%` MBPP / `37.50%` BFCL v3** ($R^2 = \mathbf{0.925}$) | **0.900 – 0.973** |
| **`0`-Step `--pure-flow` vs. Spec Compilation** | `AutoModelForCausalLM` (`--pure-flow` vs. full) | `1.24B` | On `Llama-3.2-1B`: `--pure-flow` (`0` `AdamW` steps) holds **`55.62%` MC / `50.00%` MBPP / `25.00%` GSM8K / `20.50%` BFCL v3** (`29.32%` active AST, $R^2 = \mathbf{0.925}$); adding `24–32` local self-distillation steps lifts **`BFCL v3` `20.50% → 37.50%`** (**`29.32% → 56.39%` active AST**, `38.81% → 76.12%` `BFCL_v3_simple`) | **0.925** |
| **Recursive Orthogonal Outpainting + `--docs`** | `AutoModelForCausalLM` (`--hidden-size 2560/3072 --docs`) | `1.85B – 2.58B` | `0` doc Q/A pairs in `spec.md`, $\max |P_{\text{iso}}^\top P_k| \le 10^{-8}$, $\max |P_j^\top P_k| \le 7\times 10^{-8}$: `1.85B` (`d=2560`, `3` slices) hits **`0.0% → 100.0%` direct & `100.0%` unseen paraphrased** `Kilo-7` protocol recall (`0` sys tok) while holding **`55.62%` MC (`55.62%` stock)** and **lifting `MBPP` to `55.56%` (vs. `52.78%` stock)** ($R^2 = \mathbf{0.909}$); `2.58B` (`d=3072`) hits **`100.0%` direct / `75.0%` unseen** ($R^2 = \mathbf{0.910}$) | **0.909 – 0.910** |
| **Closed-Loop Best-of-$N$ Search (`--eval`)** | `--arch auto --eval --candidates 3` | `0.60B` | Ranks 3 seeds strictly on `val` (`33.94` & `35.06` failing probe on `gemma` $\to$ **`57.12` passing all gates + `100%` probe on `qwen`**); single locked `test` audit hits **`56.81` (`passed_locked_test = true`)** | **0.973** |
| **Zero-Overlap `ViT`, `ModernBERT`, `Whisper`** | `AutoModelFor*Classification` (`EuroSAT`, `Banking77`, `ESC-50` WAV) | `85.8M – 149.6M` | `0` training-roster overlap: `ViT` on Sentinel-2 `EuroSAT` **`65.00%`** binary (`50%` chance; `50.00%` unflipped), **`44.00%`** `K=3` (`33.3%`), **`32.50%`** `K=4` (`25%`) ($R^2 = \mathbf{0.902–0.903}$); `ModernBERT` on `Banking77` **`57.50%`** binary (`50%` chance; `50.00%` unflipped), **`35.00%`** `K=3` (`33.3%`), `22.78%` `K=4` (`25%`) ($R^2 = \mathbf{0.863}$); `Whisper` on real `16kHz` `ESC-50` WAV **`57.50%` / `52.50%` flipped** `dog/rain` (`50%`), at chance on `K=3,4` ($R^2 = \mathbf{0.951–0.957}$, `3/4` `on_theta_manifold`) | **0.863 – 0.957** |
