# Mistral 5 Nano (NemoChonk 95B-A7B Preview) on one DGX Spark: vLLM, 1M context, MTP, hybrid INT4/MXFP8 trunk

**Status: updated (2026-12-17).** The model serves on a single DGX Spark at its full 1,048,576-token context with MTP, reasoning, tool calling and vision. Our default config (`VARIANT=E32`) quantizes the memory-bound BF16 projections, dense FFNs, shared experts, MTP linears, and `lm_head` to MSE-clipped asymmetric INT4 (`g32`) on Humming (`HummingLinearKernel`), keeps SparseMQA attention and MoE latent projections in 8-bit MXFP8 on `HummingMxfp8LinearKernel`, replaces the Humming MoE ReLU^2 input-processing kernel with a bit-exact Triton kernel, and fuses all MTP draft steps into a single CUDA graph — reaching **71.5 tok/s** single-user (**2.44x** stock, **+37.5%** over 8-bit variant B), **90.8 tok/s** 4-user aggregate, **294/300 (98.0%)** on GSM8K-300 (ahead of stock's 291/300), **17/17** functional checks, and **PASS** on 131K and 523K needle retrieval.

Mistral's reference engine for [Mistral 5 Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) is a [vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) that supports Hopper (sm_90) and Blackwell datacenter GPUs (sm_100/103) only. The DGX Spark's GB10 is sm_121: no tcgen05, so the fork's Blackwell MoE kernel cannot run. This recipe sends GB10 down the Hopper route with Humming's SM12x MXFP4 MoE kernels, runs in the vllm-omni nightly container (the matching torch and FlashInfer for aarch64), and adds opt-in online quantization (`INT4-asym` / `MXFP8` / `NVFP4`) plus GB10-specific kernel and CUDA-graph optimizations.

For the other platform, see [tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090](https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-4x-RTX3090) (four RTX 3090s, tensor parallel 4).

Unofficial community recipe. Not affiliated with Mistral AI or NVIDIA. This repo has no weights.

| | E32 (default) | E (INT4-g16, lower KL) | B (8-bit MXFP8) | Stock (as shipped) |
|---|---|---|---|---|
| Launch | `./scripts/start.sh` | `VARIANT=E ./scripts/start.sh` | `VARIANT=B ./scripts/start.sh` | `VARIANT=stock ./scripts/start.sh` |
| What changes | GDP/FFN/shared/MTP/`lm_head` INT4-g32 + MSE clip (`Humming`); SparseMQA + latent MXFP8 (`HummingMxfp8`); Triton MoE act; fused MTP CUDA graph | Same as E32 with INT4 group size 16 | GDP + latent + `lm_head` MXFP8 (`b12x`) | Nothing (BF16 + CUTLASS MXFP8 trunk) |
| Bytes read / decoded token (`tools/bytes_est.py`) | **3.87 GB** | 4.34 GB | 5.41 GB | 8.21 GB |
| Context per request | 1,048,576 | 1,048,576 | 1,048,576 | 1,048,576 |
| KV pool (MTP 3, `GMU=0.75`) | **5,060,578–5,418,328** tokens | 4,969,709 tokens | 4,161,407–4,526,010 tokens | 4,257,355 tokens |
| Decode, 1 user, temp 0 (MTP 3) | **71.5 tok/s** | 68.1 tok/s | 52.0 tok/s | 29.3 tok/s |
| Decode, 1 user, temp 0 (no MTP) | **52.3 tok/s** | 48.2 tok/s (fast subset) | 36.6 tok/s | 17.5 tok/s |
| Decode per user / aggregate, 4 users (MTP 3) | **43.2 / 90.8 tok/s** | 43.2 / 81.8 tok/s | 36.0 / 74.9 tok/s | 25.4 / 51.2 tok/s |
| Time to first token, short prompt (MTP 3) | **0.36 s** | 0.36 s | 0.38 s | 0.45 s |
| Cold prefill (8.2K / 32.7K tokens) | **3,208 / 3,341 tok/s** | **3,225 / 3,362 tok/s** | — | 2,520 / 2,570 tok/s |
| MTP acceptance (3 draft tokens) | 2.32 to 2.36 | 2.30 to 2.36 | 2.37 to 2.38 | 2.37 to 2.40 |
| Top-1 agreement vs stock / mean KL | 0.9453 / 0.02775 | 0.9541 / 0.01972 | 0.9653 / 0.0101 | 0.9769 / 0.00466 (noise floor) |
| GSM8K-300 / GSM8K-50 (effort low) | **294/300 (98.0%)** / 48/50 | — / 49/50 | 293/300 (97.7%) / 48/50 | 291/300 (97.0%) / 49/50 |
| Functional checks | **17/17** | **17/17** | **17/17** | **17/17** |
| Long-context needle retrieval | **131K & 523K PASS** | — | 131K & 527K PASS | — |

Weights in memory (`Model loading took`): `E32` uses **53.9 GiB** (no MTP) / **55.6 GiB** (MTP 3), compared to `58.1 / 59.8 GiB` stock (`25 GiB` system RAM still available while serving with `GMU=0.75`).

As of 2026-12-17 our Spark serves `VARIANT=E32` with MTP 3 (`MTP_TOKENS=3`) at 1,048,576 context on its OpenAI API. `./scripts/start.sh` defaults to `E32`; `VARIANT=E`, `VARIANT=B`, and `VARIANT=stock` (rollback) remain one env var away.

**Concurrency benchmark (E32, MTP 3, 1 to 16 users):** 72 tok/s per user with 1 user. Combined throughput is 60, 89, 126, 168 and 220 tok/s at 1, 2, 4, 8 and 16 users. The 1M needle passes at 1,048,085 prompt tokens. Full results: [`results/concurrency/README.md`](results/concurrency/README.md).

**Two DGX Sparks (TP=2, community notes):** the recipe runs unmodified across two Sparks over the CX7 link with `--tensor-parallel-size 2 --nnodes 2` passed to `start.sh`, given `VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0` (the fused all-reduce only works within one machine) and the RDMA device in the container. With `stock`/`S2` weights that gives a 9.5M-token KV pool at 1M context, 44.8 tok/s single-user with `S2` and `MTP_TOKENS=2`, and NCCL at ~7% of a decode step: [`results/two_spark_tp2/README.md`](results/two_spark_tp2/README.md).

## 1. The model

- **Mistral 5 Nano Preview** (NemoChonk family), jointly pretrained by Mistral and NVIDIA, released 2026-12-17 (model card changelog). 95.2B total parameters, 6.7B active. 1,048,576-token context. Text and image in, text out. Tool calling. Reasoning effort `low`, `high` or `max`.
- 72 sublayers: 32 GDP linear-attention layers, 8 sparse-MQA ("DSA") attention layers with one KV head and a top-2048 indexer, 28 MoE layers (512 routed experts, top 10, plus a shared expert, with latent down/up projections) and 4 dense FFN layers. One MTP layer used for 3 draft tokens. A 30-layer vision encoder. 262,144-token vocabulary.
- Checkpoint: [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview), 63.3 GB (4 safetensors shards, `params.json`, `tekken.json`). The routed experts are packed MXFP4. Part of the trunk carries MXFP8 block scales and is served as MXFP8; the GDP projections, the latent MoE projections and the `lm_head` are BF16 with no scales. `E32`/`E` quantize the bandwidth-heavy GDP projections, dense FFNs, shared experts, MTP projections and `lm_head` to MSE-clipped asymmetric INT4 at load while keeping SparseMQA attention (`qkv_proj`/`o_proj`), `indexer.wq_b`, and the routed expert latent projections in MXFP8.
- The model card's hardware: 1x H100 or H200. License: Mistral 5 Ecosystem Open-Weight License, a modified MIT license (see `MODEL_LICENSE.md`).

```bash
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview --local-dir ~/models/NemoChonk-Nano-95B-A7B-Preview
(cd ~/models/NemoChonk-Nano-95B-A7B-Preview && sha256sum -c /path/to/this/repo/scripts/weights.sha256)
```

## 2. Hardware and software (as tested)

| Item | Value |
|---|---|
| System | DGX Spark, GB10 (sm_121), 128 GB unified memory |
| OS | Ubuntu 24.04.5 LTS, kernel 7.0.0-1025-nvidia |
| Driver / CUDA | 580.178.04 / 13.0 |
| Container image | `vllm/vllm-omni:nightly-f6e0087788a977e906200deb77e2605f5a9ca5d1`: Python 3.12, torch 2.14.0+cu132, flashinfer 0.7.6.post1 with the sm121a JIT cache, humming-kernels 0.1.20, nvidia-cutlass-dsl 4.8.0 |
| Python env | a venv inside the container with `--system-site-packages` (reuses the image's packages); the fork adds mistral_common 2.0.0rc1, huggingface_hub 2.8.0, meteorjson |
| Engine | Mistral's fork at `16916ca8d880553d3fa46e40715654c1b6d2f2c3`, editable install on the precompiled aarch64 CUDA 13.2 kernels pinned by the model card (`5443de9e975463966b139b7d0432f074b3f0cfc2`; `_C` has sm_120 SASS, which runs on sm_121) + `patches/all_patches.diff` |

## 3. Install

```bash
git clone https://github.com/tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark.git
cd Mistral5-NemoChonk-Nano-DGX-Spark
NEMO_HOME=~/nemochonk MODEL_DIR=~/models/NemoChonk-Nano-95B-A7B-Preview ./scripts/install.sh
```

`install.sh` clones the fork into `$NEMO_HOME/src` at the pinned commit, applies `patches/all_patches.diff`, pulls the image and creates a long-lived container named `nemochonk` (mounts: `$NEMO_HOME` at `/work`, the weights read-only at `/model`, this repo read-only at `/recipe`), makes a venv inside it that reuses the image's packages, and installs the fork editable on the precompiled kernels. Nothing is compiled. Settings live in `scripts/common.sh`; all of them can be overridden from the environment. The serve scripts expect the GPU to be free.

**Things the model card's install does not cover:**

1. **The patches.** The fork's Blackwell MoE kernel (CuTe-DSL W4A8) needs tcgen05, which GB10 does not have. `patches/all_patches.diff` sends sm_121 down the Hopper route with Humming's SM12x kernels, lets sparse MQA run its Triton kernels and fuse MTP draft decode into one CUDA graph, adds opt-in online INT4-asym / MXFP8 / NVFP4 load paths, speeds up MoE clamped ReLU^2 activation in Triton, and lowers `prompt_logprob` warmup memory (`CHUNK_SIZE = 128`). See `patches/README.md`.
2. **The vllm-omni nightly image.** The fork wants torch 2.14.0 and FlashInfer 0.7.6.post1; that image has exactly those for aarch64, plus FlashInfer's sm121a JIT cache. `scripts/constraints.txt` pins the image's versions so pip leaves them alone.
3. **`VLLM_MAIN_CUDA_VERSION=13.2`** next to `VLLM_USE_PRECOMPILED=1`, so pip picks the aarch64 CUDA 13.2 precompiled wheel. No CUDA compile.
4. **`PYTHONPATH=/work/src`.** Otherwise the image's own vLLM 0.35 wins over the editable install.
5. **`VLLM_PLUGINS=""`** so the vllm-omni and LMCache plugins in the image do not load.
6. **`git config --global --add safe.directory /work/src`** inside the container (root in the container, your uid on the clone).
7. **`--mm-encoder-attn-backend TORCH_SDPA`.** The precompiled FlashAttention for the vision encoder only has PTX built by CUDA 13.2; driver 580 is CUDA 13.0, so it fails with `cudaErrorUnsupportedPtxVersion`.

## 4. Run

```bash
./scripts/start.sh                  # VARIANT=E32 (default): INT4-g32 + SparseMQA/latent MXFP8, MTP 3, 1M context, port 8000
VARIANT=E ./scripts/start.sh        # INT4-g16 + SparseMQA/latent MXFP8 (lower KL, 68.1 tok/s)
VARIANT=B ./scripts/start.sh        # 8-bit MXFP8 GDP + latent + lm_head on b12x (52.0 tok/s)
VARIANT=A ./scripts/start.sh        # 8-bit MXFP8 GDP + latent on b12x, BF16 lm_head
VARIANT=S2 ./scripts/start.sh       # stock weights, MXFP8 trunk moved to b12x
VARIANT=stock ./scripts/start.sh    # stock weights & stock kernels (rollback)
MTP=0 ./scripts/start.sh            # any variant without MTP
./scripts/stop.sh
```

(`scripts/start_fp8.sh` is kept as a backwards-compatible wrapper that also defaults `VARIANT=E32` and delegates to `scripts/start.sh`.)

`start.sh` runs `scripts/serve.sh` inside the container and waits for the server. Env overrides: `VARIANT` (`E32`), `PORT` (`8000`), `MAXLEN` (`1048576`), `MAXSEQS` (`16`), `MAXBATCHED` (`8192`), `GMU` (`0.75`), `MTP` (`1`), `MTP_TOKENS` (`3`). Logs go to `$NEMO_HOME/logs/`, newest at `serve_latest.log`. Weights load in about 52 to 73 s.

| Flag or setting | Why |
|---|---|
| `--tokenizer-mode mistral --config-format mistral --load-format mistral` | The checkpoint ships Mistral-format `params.json` and `tekken.json`, as the model card runs it. |
| `--max-model-len 1048576` | The model's full context. |
| `--gpu-memory-utilization 0.75` | Leaves about a quarter of the 128 GB unified memory to the OS and everything else, and gives a **5.1M to 5.4M-token KV pool** on `E32` (~5x a full 1M-token request). |
| `--speculative-config '{"method": "mtp", "num_speculative_tokens": 3}'` | The checkpoint's own MTP layer. `MTP_TOKENS=3` is faster on GB10 than `MTP_TOKENS=4` (`71.5 / 90.8` vs `70.0 / 77.8` tok/s). |
| `--mm-encoder-attn-backend TORCH_SDPA` | Section 3. |
| `--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice` | Reasoning in `message.reasoning`, OpenAI-style tool calls. |
| `VLLM_ML5_ONLINE_INT4=1`, `VLLM_ML5_INT4_LM_HEAD=1`, `VLLM_ML5_INT4_GROUP_SIZE=32`, `VLLM_ML5_KEEP_ATTN=1`, `VLLM_ML5_KEEP_LATENT=1` | Set by `start.sh` for `E32` (`16` for `E`): quantizes BF16/MXFP8 trunk + `lm_head` to MSE-clipped asymmetric INT4 (`HummingLinearKernel`) while retaining SparseMQA & latent projections in MXFP8 (`patches/README.md`). |
| `VLLM_ML5_FAST_MOE_ACT=1`, `VLLM_ML5_INT4_MSE_CLIP=1` | Enabled by default when the patch is applied: bit-exact Triton `CLAMPED_RELU2_NO_MUL` MoE activation and vectorized load-time INT4 MSE range clipping (`=0` disables). |
| `VLLM_DISABLED_KERNELS=...` | For `E32`/`E`, disables CUTLASS/CutEDSL/Marlin/B12x/Emulation MXFP8 & NVFP4 kernels so quantized INT4 layers select `HummingLinearKernel` and retained MXFP8 layers select `HummingMxfp8LinearKernel` (~48 us on small shapes vs ~71–85 us on b12x). |

The KV cache stays small for a 1M context because only the 8 sparse-MQA layers (plus the MTP layer) and their indexers keep a per-token cache (one KV head, `fp8_ds_mla`); the 32 GDP layers keep a fixed-size state per request.

Backends `E32` reports at startup (`55.63 GiB` loaded, `5.06M–5.42M` KV tokens with MTP 3): `HummingIndexedExperts [w=float4e2m1]` x28 (+1 MTP), `HummingLinearKernel` (INT4-g32 asym) x129 (+3 MTP including `logits_int4`), `HummingMxfp8LinearKernel` x80 (+5 MTP: SparseMQA `qkv_proj`/`o_proj`, `indexer.wq_b`, and `routed_expert_{down,up}_proj`), `MISTRAL_SPARSE_MQA [kv_cache=fp8_ds_mla]` x8 (+1 MTP), `DEEPSEEK_V32_INDEXER` x8 (+1 MTP), `GDN_ATTN` x32, vision `TORCH_SDPA` x30.

### Using it

OpenAI-compatible at `http://<host>:8000/v1`, model id `nemochonk-nano`. Mistral recommends `temperature 1.0`, `top_p 1.0`, `min_p 0.005`; pass them per request. Through the Mistral tokenizer path, `reasoning_effort` accepts `low`, `high` and `max` only, and `chat_template_kwargs` is rejected, so set the effort with `reasoning_effort`.

```bash
curl http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{
  "model": "nemochonk-nano",
  "messages": [{"role": "user", "content": "How many primes are there below 100?"}],
  "reasoning_effort": "low", "temperature": 1.0, "top_p": 1.0, "min_p": 0.005}'
```

## 5. Test harness (`eval/`)

All scripts talk to `$NANO_URL` (default `http://localhost:8000`) and use the standard library only, except `checks.py` (Pillow, for the vision test image; `suite.sh` runs it inside the container, which has Pillow).

| Script | What it measures |
|---|---|
| `checks.py` | 17 functional checks: chat (math, code, plain), 9 tool-calling cases (auto, forced function, `required`, two parallel calls, no tool needed, `tool_choice: none`, tool-result follow-up, streaming), reasoning effort `none` (must return HTTP 400), `low`, `high`, `max`, and vision (a generated image with shapes and text). |
| `gsm8k.py` + `gsm8k50.json` | GSM8K test items, temp 0, `reasoning_effort: low`, 8 at a time (we also ran 300-item sweeps on `stock`, `B`, and `E32`). |
| `bench_categories_mistral.py` | Real-prompt speed and auto-graded quality: 8 categories (coding with hidden tests, reasoning, JSON, HTML, prose, narrative, summary, format), streaming. `--per-cat N` keeps N prompts per category. Sends `reasoning_effort` instead of `chat_template_kwargs`. |
| `kl.py` + `kl_prompts50.json` | Logit agreement vs stock: `gen` (stock server, temp 0, 256 tokens per prompt), `score` (any server, `prompt_logprobs=20` over prompt + generation), `cmp` (top-1 agreement and KL over the top 20, renormalized). |
| `suite.sh <variant> <mtp\|nomtp>` | Everything for one running server: no MTP = KL score + C1/C4 bench; MTP = C1/C4/C1 temp 0.3 bench + GSM8K + checks. Writes `results/<variant>/`. |
| `drive.sh "<variant>:<mtp\|nomtp> ..."` | Restarts the server for each step and runs `suite.sh` (this is how `results/` was made). |
| `prefill.py` | Cold prefill: unique prompts of a given length, `max_tokens 1`, request wall time. |
| `wall.py` | End to end: one 1,000-token essay at temp 0, 0.3 and 1.0, tokens divided by wall time including TTFT. |
| `needle.py` | Long-context retrieval: a code hidden at a given depth in N tokens of filler (verified at 131K and 523K). |
| `quick.py` | One request, prints reasoning and content. |

To reproduce the comparison: start stock with `VARIANT=stock MTP=0 ./scripts/start.sh`, run `python3 eval/kl.py gen eval/kl_prompts50.json $NEMO_HOME/kl/kl_ref_tokens.json` once, then `eval/drive.sh "stock:nomtp S2:nomtp A:nomtp B:nomtp E:nomtp E32:nomtp stock:mtp S2:mtp A:mtp B:mtp E:mtp E32:mtp"`.

What the bench numbers mean:

- **Decode tok/s** = (completion tokens - 1) / (last token time - first token time), per request; the tables show the median over the prompts. Reasoning tokens count (`low` effort used 37 to 51 reasoning tokens on the bat-and-ball check).
- **TTFT** = time to the first streamed token, reasoning or content.
- **4-user aggregate** = all completion tokens in a batch of 4 different prompts divided by that batch's wall time; median over the batches.
- **MTP acceptance length** = 1 + accepted / (drafted / 3), from vLLM's `SpecDecoding metrics` log lines during the run.
- **Auto score** checks each answer where it can be checked. It sits at 0.87 to 0.91 in the 600-token runs (E32: 0.875 C1/C4, 0.894 no-MTP). Nearly every item below 1.00 is one of the longer prose and story prompts cut off at the 600-token cap while still reasoning; with a 2,000-token cap stock scores 1.000.
- The summary prompts read five documents from a `bench-docs/` folder at the repo root (`NOTES.md`, `REPORT.md`, `x_article_paste.txt`, `README.md`, `tweet.md`, cut to 3,000 to 7,000 characters). We do not ship ours; without them the prompt says "(document missing)". Our runs had documents in place, so the summary prompts are a few thousand tokens long.

## 6. Results

24 prompts (3 per category), 600-token cap, `reasoning_effort: low`, temp 0 unless noted. Raw logs: `results/` (one folder per variant, plus `drive.log` with Pass 1 server logs).

Variants: **stock** = the checkpoint as shipped; **S2** = stock weights, MXFP8 trunk moved from FlashInfer CUTLASS to b12x; **A** = S2 + GDP and latent projections to MXFP8 at load; **B** = A + `lm_head` in MXFP8; **E** = INT4-g16 + MSE clip on GDP/FFN/shared/MTP/`lm_head` + SparseMQA/latent kept in MXFP8 on `HummingMxfp8` + fast MoE act + fused MTP CUDA-graph; **E32** = same as **E** with INT4 group size `32` (default).

| Variant | MTP | Decode 1 user | 1 user, temp 0.3 | Per user, 4 users | Aggregate, 4 users | TTFT 1 / 4 users | MTP acceptance (C1 / C4 / C1 t0.3) | KV pool at 1M |
|---|---|---|---|---|---|---|---|---|
| stock | off | 17.5 | | 16.9 | 38.4 | 0.39 / 1.13 s | | 5,467,077 |
| stock | 3 | 29.3 | 27.6 | 25.4 | 51.2 | 0.45 / 1.19 s | 2.37 / 2.40 / 2.38 | 4,257,355 |
| S2 | off | 21.3 | | 20.2 | 44.8 | 0.39 / 1.08 s | | 5,720,518 |
| S2 | 3 | 32.7 | 32.8 | 27.9 | 54.2 | 0.44 / 1.21 s | 2.38 / 2.34 / 2.41 | 4,202,528 |
| A | off | 30.6 | | 24.5 | 56.3 | 0.35 / 1.05 s | | 5,752,546 |
| A | 3 | 38.5 | 36.5 | 30.6 | 61.5 | 0.42 / 1.18 s | 2.40 / 2.36 / 2.33 | 4,526,010 |
| B | off | 36.6 | | 26.6 | 61.4 | 0.34 / 1.02 s | | 5,270,730 |
| B | 3 | 52.0 | 50.2 | 36.0 | 74.9 | 0.38 / 1.11 s | 2.38 / 2.37 / 2.38 | 4,161,407 |
| E (g16) | off | 48.2* | | — | — | 0.34 s* | | 6,326,269 |
| E (g16) | 3 | 68.1 | — | 43.2 | 81.8 | 0.36 / 1.00 s | 2.30 / 2.36 / — | 4,969,709 |
| **E32 (g32)** | off | **52.3** | | **34.6** | **83.3** | **0.33 / 1.00 s** | | **6,485,017** |
| **E32 (g32)** | **3** | **71.5** | **67.7** | **43.2** | **90.8** | **0.36 / 1.09 s** | **2.32 / 2.36 / 2.33** | **5,060,578–5,418,328** |

(*`E` no-MTP speed from fast 2-per-cat subset; all full 24-prompt numbers are from `suite.sh`.)

Quality (KL on the no-MTP server: 50 prompts, 9,872 scored positions, reference = stock temp-0 generations; GSM8K and checks on the MTP 3 server):

| Variant | Top-1 agreement vs stock | Mean KL | p99 KL | Max KL | GSM8K-50 | GSM8K-300 | Checks |
|---|---|---|---|---|---|---|---|
| stock vs stock (noise floor) | 0.9769 | 0.00466 | 0.061 | 0.233 | 49/50 | 291/300 (97.0%) | 17/17 |
| S2 (kernel switch only) | 0.9755 | 0.0047 | 0.060 | 0.269 | 49/50 | — | 17/17 |
| A (GDP + latent MXFP8) | 0.9676 | 0.0092 | 0.116 | 0.802 | 49/50 | — | 17/17 |
| B (A + `lm_head` MXFP8) | 0.9653 | 0.0101 | 0.118 | 0.823 | 48/50 | 293/300 (97.7%) | 17/17 |
| E (INT4-g16 + keep MXFP8) | 0.9541 | 0.01972 | 0.2243 | 0.960 | 49/50 | — | 17/17 |
| **E32 (INT4-g32 + keep MXFP8)** | **0.9453** | **0.02775** | **0.2951** | **1.176** | **48/50** | **294/300 (98.0%)** | **17/17** |

- **Why E32 beats NVFP4 (`C`) and full INT4 (`D`)**: On idle GB10 microbenchmarks (`tools/t_gemm_bw.py`), both `HummingNvFp4LinearKernel` (217–234 GB/s) and asymmetric `HummingLinearKernel` INT4 (228–234 GB/s) achieve roughly 2x the bandwidth speed of `B12xNvFp4W4A16LinearKernel` on decode shapes and roughly half the latency of `B12xMxfp8LinearKernel` on `lm_head` (`1,997 us` vs `3,825 us`), but asymmetric INT4 has much lower quantization error than NVFP4 (`relerr 0.0806` at `g32` / `0.0692` at `g16` vs `0.094–0.095` for NVFP4). Keeping SparseMQA attention (`qkv_proj`/`o_proj`, `indexer.wq_b`) and MoE latent `down/up` projections in MXFP8 cuts KL roughly in half (from `0.0516` in NVFP4 `C` and `0.0410` in unclipped INT4 `D` down to `0.0197` in `E` and `0.0278` in `E32`) while retaining full speed by routing those small retained shapes to `HummingMxfp8LinearKernel` (~48 us vs b12x's ~71–85 us floor).
- **GSM8K-300**: Every variant misses item 12 (answers 12, expected 13), as the RTX 3090 runs do. On the full 300-item test (`reasoning_effort: low`), `E32` scores **294/300 (98.0%, 212s)**, ahead of `B` (**293/300**, 243s) and `stock` (**291/300**, 301s).
- **Why `MTP_TOKENS=3` stays default**: `E32` with `MTP_TOKENS=4` achieved higher mean acceptance (`2.53 / 2.47`) but lower end-to-end throughput (`70.0 tok/s` C1, `77.8 tok/s` C4 agg) than `MTP_TOKENS=3` (`71.5 / 90.8 tok/s`).
- **Cold prefill** (`eval/prefill.py`): `E32` reaches **3,208 tok/s** at 8,177 tokens (`2.55 s`) and **3,341 tok/s** at 32,666 tokens (`9.78 s`); `E` reaches **3,225 / 3,362 tok/s** (stock: `2,520 / 2,570 tok/s`).
- **Long-context needle retrieval** (`eval/needle.py`):
  - `E32` (MTP 3): `130,754 tok`, depth `0.5` -> **PASS** (`46.6 s`); `522,946 tok`, depth `0.3` -> **PASS** (`272.5 s`).
  - `B` (MTP 3): `130,754 tok` -> **PASS** (`48.7 s`); `526,560 tok`, depth `0.3` -> **PASS** (`277 s`).
- **Weights in memory** (vLLM's `Model loading took`): `E32` uses **53.91 GiB** (no MTP) / **55.63 GiB** (MTP 3), down from `58.1 / 59.8 GiB` stock (`B` took `57.1 / 58.8 GiB` before BF16 `lm_head` freeing). Together with `CHUNK_SIZE=128` in `prompt_logprob.py`, the KV pool grows to **5.06M–5.42M tokens** (MTP 3) and **6.49M tokens** (no MTP).

## 7. Known limits

- **The Spark is memory-bandwidth bound, and the checkpoint keeps its biggest per-token reads in BF16.** Stock reads ~8.21 GB of weights per decoded token (`tools/bytes_est.py`). An eager no-MTP decode profile (~50 ms GPU time/token) put ~23 ms in cuBLAS BF16 GEMVs for the 32 GDP layers' projections and latent MoE projections, ~9 ms in the BF16 `lm_head` (`262144 x 3072`), ~16 ms in the MXFP8 trunk on FlashInfer CUTLASS, and ~7 ms in the Humming MoE (`2.35 ms/tok` in `humming::launch_process_input` for clamped ReLU^2, now replaced by `_clamped_relu2_bf16_exact_into`). Quantizing GDP/FFN/shared/MTP/`lm_head` to INT4-g32 in `E32` cuts checkpoint bytes/token to **3.87 GB/tok** while holding 98.0% GSM8K-300 accuracy.
- **GB10 kernel selection notes (`tools/t_gemm_bw.py`, `tools/t_b12x.py`, idle GB10, microseconds per call):**
  - FlashInfer's CUTLASS MXFP8 linear reaches only 60–100 GB/s at decode on GB10; b12x MXFP8 hits ~200–217 GB/s on large matrices, and `HummingLinearKernel` INT4-g32 hits **228–234 GB/s** (`140.9 us` on `18432x3072`, `1,997 us` on `lm_head 262144x3072` vs `3,825 us` on `b12x` and `9,386 us` BF16 cuBLAS).
  - On small retained MXFP8 matrices (`512x3072` to `4608x3072`), `B12xMxfp8LinearKernel` hits a ~71–85 us floor, whereas `HummingMxfp8LinearKernel` runs in ~48 us — which is why `E`/`E32` disable `B12xMxfp8LinearKernel` in `VLLM_DISABLED_KERNELS`.
- **Marlin kernels are not an option with the precompiled wheel.** Their repack kernels use CUDA 13.2 PTX and fail on driver 580 (`cudaErrorUnsupportedPtxVersion`). Our patch clears `force_kernel` in `init_nvfp4_linear_kernel` when listed in `VLLM_DISABLED_KERNELS`.
- **Quantized `lm_head` (`logits_int4` / `logits_nvfp4` / `logits_mxfp8`) is TP=1 only**, computes logits in BF16 and upcasts to FP32 for sampling (stock accumulates the head in FP32). Our patch frees the BF16 `lm_head.weight` (~1.61 GiB) once the quantized head is built.
- **Reasoning cannot be switched off.** `reasoning_effort: "none"` returns HTTP 400: through the Mistral tokenizer path only `low`, `high` and `max` are accepted (the model's `tekken.json` settings), and `chat_template_kwargs` is rejected. `low` is the cheapest.
- **Not tested yet:** image-heavy prompts beyond the vision check, and 300-item GSM8K on `E` (`g16`). The full 1M-token needle (1,048,085 prompt tokens) and 1 to 16 concurrent users are covered in [`results/concurrency/README.md`](results/concurrency/README.md).

## 8. Files

```
patches/BASE_COMMIT                     fork commit the patches are made against
patches/all_patches.diff                full sm_121 + INT4/MXFP8/Triton-MoE/fused-MTP patch (what install.sh applies)
patches/sm121_dispatch.diff             historical Pass 1 subset: GB10 Hopper MoE route + sparse MQA on sm_12x
patches/online_mxfp8_and_lm_head.diff   historical Pass 1 subset: opt-in MXFP8 + lm_head switches
patches/README.md                       notes on each patch component and env switch
scripts/common.sh                       settings (sourced by the others)
scripts/install.sh                      fork + patches + container + venv
scripts/start.sh, serve.sh              main launcher (VARIANT=E32 default; VARIANT=E|B|A|S2|stock selectable)
scripts/start_fp8.sh                    backwards-compatible wrapper (defaults VARIANT=E32, forwards to start.sh)
scripts/stop.sh
scripts/constraints.txt                 pins the image's torch / FlashInfer / CUDA packages for pip
scripts/weights.sha256                  sha256 of the 4 weight shards and tekken.json (match Hugging Face)
eval/                                   test harness (section 5)
tools/                                  decode-shape GEMM microbenchmarks and the bytes-per-token estimate
results/                                stock/, S2/, A/, B/, E/, E32/, full_bench_2000tok/, drive.log, stock_*.log
```

Paths and ports in the logs were made generic (`$NEMO_HOME`, `$PORT`). The per-prompt JSON outputs of the bench and the raw KL score files are not included.

## Credits

- [Mistral AI](https://mistral.ai) for Mistral 5 Nano and the [NemoChonk vLLM fork](https://github.com/mistral/Mistral5-NemoChonk-Preview) (Apache-2.0); NVIDIA, Mistral's pretraining partner on this model.
- The [vLLM](https://github.com/vllm-project/vllm) project (Apache-2.0) and the vllm-omni nightly image.
- [FlashInfer](https://github.com/flashinfer-ai/flashinfer) (CUTLASS and b12x MXFP8 GEMMs), Humming kernels (SM12x MXFP4 MoE, INT4 asym, and MXFP8), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention) (GDP recurrence), [Triton](https://github.com/triton-lang/triton).
- [GSM8K](https://github.com/openai/grade-school-math) (Cobbe et al., 2021) for test items in `eval/`.

## License

Our patches, scripts and harness are Apache-2.0 (`LICENSE`), the same license as vLLM and Mistral's fork, since the patches modify that fork. See `NOTICE`. This repo contains no model weights; the weights are under the Mistral 5 Ecosystem Open-Weight License, reproduced in `MODEL_LICENSE.md`. The quantized variants (`E32`, `E`, `B`, `A`, etc.) are built in GPU memory at load time from those weights and fall under the same license.
