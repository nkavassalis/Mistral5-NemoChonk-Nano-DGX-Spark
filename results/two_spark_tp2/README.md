# Two DGX Sparks at TP=2 (stock and S2 weights only)

Community notes from running this recipe, unmodified at `340d87d`, across **two** DGX Sparks connected by their ConnectX-7
200G link (RoCE), with tensor parallel 2. Measured 2026-12-18/19. We only ran the variants that keep the checkpoint's weights
(`stock` and `S2`), so nothing here says anything about `E32`/`E`/`B`/`A`. The wrapper scripts, raw result files and the full
write-up are in [nkavassalis/spark-tuning](https://github.com/nkavassalis/spark-tuning) (`NEMOCHONK.md`, `nemochonk/`).

## How it runs on two nodes

`start.sh` passes extra arguments to `vllm serve`, so no script changes are needed. Rank 0 runs on the head and rank 1 headless
on the worker:

```bash
# head (rank 0)
VARIANT=S2 MTP_TOKENS=2 ./scripts/start.sh --tensor-parallel-size 2 --nnodes 2 \
  --master-addr <head-cx7-ip> --master-port 29500 --node-rank 0
# worker (rank 1), after the head's port 29500 is listening
VARIANT=S2 MTP_TOKENS=2 ./scripts/start.sh --tensor-parallel-size 2 --nnodes 2 \
  --master-addr <head-cx7-ip> --master-port 29500 --node-rank 1 --headless
```

The container needs three things that `common.sh`'s single-node container doesn't have (we recreate it with these flags):

1. **`VLLM_MISTRAL_FUSED_AR_WIDE_RESIDUAL=0`.** Without it, model init dies with `RuntimeError: Failed to send fd`. For TP 2–8 the fork
   uses a fused CuTe-DSL all-reduce + wide-residual kernel. Its workspace is torch symmetric memory, shared between processes by passing
   file descriptors, so it only works within one machine. The variable is the fork's own switch to the unfused NCCL all-reduce.
2. **The RDMA device:** `--device /dev/infiniband`, plus `--ulimit memlock=-1`.
3. **NCCL over the CX7 link:** `VLLM_HOST_IP=<this node's cx7 ip>`, `NCCL_SOCKET_IFNAME` and `GLOO_SOCKET_IFNAME=<cx7 iface>`,
   `NCCL_IB_HCA==<cx7 hca>`, `NCCL_IB_GID_INDEX=3`, `NCCL_NET=IB`, `NCCL_IB_ROCE_VERSION_NUM=2`, `NCCL_CUMEM_ENABLE=0`,
   `NCCL_NVLS_ENABLE=0`.

## Results

### TP=2 vs TP=2 + expert parallel (stock, MTP 3, GMU 0.75)

| | TP=2 | TP=2 + EP |
|---|---|---|
| Decode, effort low / high, tok/s | **35.6 / 37.6** | 34.0 / 35.4 |
| Engine steps/s | **17.5** | 17.2 |
| Cold prefill 28K / 57K tokens, tok/s | 3,716 / 3,651 | 3,711 / 3,665 |
| KV pool at 1M context | **9.44–9.50M tokens** (9× a full 1M request) | 9.46M |

EP works on GB10 (256 of the 512 experts per node) but is ~2% slower, and the fork hasn't validated it, so plain TP is the better choice.
With one KV head, TP can't split the KV cache: each node holds all of it. TP=2 still doubles the pool against one Spark (4.26M) because each
node holds only half the weights (31.25 GiB).

Decode method for every table on this page: 500 tokens (`ignore_eos`), median of 3, on code / TypeScript / edit prompts at 1K and
128K characters of context, effort `high` unless stated.

### MTP draft length (stock, TP=2)

| `MTP_TOKENS` | tok/s T=0 | tok/s T=0.6 | accepted length | ms per engine step |
|---|---|---|---|---|
| 1 | 39.7 | 38.8 | 1.66 / 1.62 | 41.7 |
| **2** | **39.8** | **38.7** | 1.99 / 1.94 | 50.1 |
| 3 (default) | 38.2 | 36.4 | 2.19 / 2.08 | 57.4 |
| 4 | 34.3 | 33.2 | 2.21 / 2.13 | 64.3 |

Each extra draft costs ~7.5 ms per step, and the third draft is accepted only ~15% of the time. With stock weights, 1 or 2 drafts
beat 3 by 4–6%. This may not carry over to `E32`: its quantized `lm_head` and fused MTP graph make drafts much cheaper, and your
`MTP_TOKENS=4` test there was the right comparison. `MTP_TOKENS=2` on `E32` might still be worth a try.

### S2 at TP=2 (2 drafts)

| Variant | tok/s T=0 | tok/s T=0.6 | ms per step | MXFP8 trunk GEMMs per step (profile) |
|---|---|---|---|---|
| stock | 39.8 | 38.7 | 50.1 | 10.3 ms (FlashInfer CUTLASS) |
| **S2** | **44.8** | **44.1** | **44.1** | **4.1 ms** (b12x) |

That's +13–14%, in line with your single-Spark +12%. Quality on S2 vs stock, at the card's sampling (1.0 / 1.0 / `min_p` 0.005) with a 32K
budget, paired per problem: LiveCodeBench-80 73.8 vs 73.8 (3 / 3 differing problems), HumanEval+ 94.5 vs 94.5, MBPP+ (effort low) 79.1 vs 78.3
(p=0.65), long-context retrieval 99.3 vs 99.3 (same single miss).

### Where a TP=2 decode step goes (stock, 2 drafts, torch profiler, CUDA graphs on)

| Kernel group | ms per step |
|---|---|
| MXFP8 trunk on FlashInfer CUTLASS (S2: 4.1) | 10.3 |
| BF16 `lm_head`, 2 draft passes (cuBLAS GEMV, ~4.6 ms each) | 9.6 |
| BF16 `lm_head`, verify pass | 3.6 |
| BF16 GEMMs over 80 µs (mostly the GDP projections) | 8.5 |
| Humming MXFP4 MoE + routing | 8.2 |
| **NCCL all-reduce / all-gather over the CX7 link** (~118 per step, ~30 µs each) | **3.6** |
| Everything else | 7.5 |
| Total | 51.3 (measured step: 50.1) |

The cross-node all-reduce costs only ~7% of a step. Beyond the trunk kernel, the BF16 `lm_head` read on every draft pass is the next cost on two nodes.

### Quality (stock, TP=2, card sampling, 32K budget)

| Test | Score |
|---|---|
| LiveCodeBench, 80 problems 2025-01..04 (effort high) | 73.8% |
| AtCoder, 147 problems newer than the model's training data, sample tests (high) | 69.4% |
| HumanEval+ (high / low) | 94.5 / 93.9 |
| MBPP+ (low) | 78.3 |
| GSM8K full 1,319 (low) | 96.8 |
| Long-context retrieval, 144 items at 64K/128K (low) | 99.3 |

One run per cell. Harness and per-problem files are in the repo linked above.
