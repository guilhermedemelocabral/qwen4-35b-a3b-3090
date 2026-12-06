# Qwen4-35B-A3B on RTX 3090s (sm_86) with vLLM

Measurements of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on two and four 24 GB Ampere cards, taken on 2026-12-05 and 2026-12-06, two days after the model came out:

1. **KV pools and speed** for 13 serving configurations: TP2 on two cards, TP4 and TP2×PP2 on four, BF16 vs FP8 KV cache, MTP off vs 2 draft tokens, n-gram table in RAM vs on disk.
2. **Full-vocabulary KL** (248,320 tokens) against the BF16 model for the official FP8 checkpoint, a uniform 4-bit RTN quant and a hybrid 8-bit/4-bit quant of my own, at 512, 4K and 32K tokens.
3. **An opt-in vLLM patch** that removes the decode penalty of the FP8 KV cache on pre-sm_89 cards.

**Status: preliminary.** Every speed number is one request (or one batch) on one server boot. The quality numbers have known problems, listed under [What these numbers do not show](#what-these-numbers-do-not-show). The raw files are in [`results/`](results/), so you can check every figure below.

**TL;DR**
- **KV pool:** FP8 KV fits 1.11M tokens on two cards and 4.86M on four (TP2×PP2), with the vision tower loaded. BF16 KV fits 575K and 2.61M.
- **Four cards without P2P:** TP2×PP2 gave 2.04× the KV pool and 1.9× the prefill speed of TP4, and +10% at 16 streams. TP4 was 8% faster on a single stream.
- **FP8 KV on stock vLLM costs about 6% decode on sm_86.** With the patch, single-stream decode matched the BF16-KV run (123.5 vs 123.7 tok/s on two cards, 120.6 vs 120.6 on four).
- **MTP with 2 draft tokens:** +36% to +49% on one stream with thinking off, +75% to +78% with `reasoning_effort=low`, +5% to +12% at 16 streams. It costs 23% to 31% of the KV pool.
- **Quality:** on KL and top-1 agreement the hybrid quant lands between uniform 4-bit and the official FP8 at every length. On the 32K slice its NLL is worse than the uniform 4-bit quant, so I do not call it "FP8 quality".

## Setup

| | |
|---|---|
| GPUs | 3× RTX 3090 + 1× RTX 3090 Ti, 24 GB each, sm_86, power limits 250 / 230 / 230 / 250 W, [gpu-unlock](https://github.com/Zagitta/gpu-unlock) loaded |
| Links | PCIe Gen3 (x16 / x8 / x16 / x16), no P2P between any pair |
| Host | 188 GiB ECC DDR4; EDAC corrected/uncorrected error counts were 0 before and after every run |
| Engine | vLLM wheel `0.35.0rc1.dev267+g937ab3837` (the merge of PR #71659), torch 2.14.0+cu132 |
| Two-card runs | GPU 2 (3090) + GPU 3 (3090 Ti) |

Flags common to every run: `--dtype bfloat16`, `--attention-config '{"indexer_kv_dtype":"bf16"}'`, `--gpu-memory-utilization 0.95`, `--max-num-seqs 16`, `--max-num-batched-tokens 4096`, `--enable-prefix-caching`, `--no-enable-extensible-kv-cache`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`, vision tower loaded. The n-gram (PLE) table is the official FP8 one, held in pinned host RAM (`--engram-config '{"cpu_offload":true,"disk_offload":false}'`) unless the row says disk.

### The checkpoint behind the speed numbers

All 13 speed runs use one checkpoint, a hybrid quant of the routed experts only:

- 14 layers at **W8A16**, int8 per output channel: layers 0, 12, 13, 14, 17, 18, 20, 21, 22, 23, 24, 26, 36, 39;
- 26 layers at **W4A16**, int4 symmetric, group size 32;
- everything else in BF16: attention and its sparse indexer, the Gated DeltaNet layers, shared experts, routers, hyper-connections, embeddings, `lm_head`, vision tower, MTP head;
- rounding tuned with SignRound (AutoRound-style), 250 iterations, 256 × 4096 calibration tokens.

It is 48.3 GiB on disk and loads at 14.34 GiB per card in TP2, or 7.17 to 7.30 GiB per card in TP2×PP2. The recipe is in [`recipe/recipe-c1-final.json`](recipe/recipe-c1-final.json). **The weights are not published.** The official FP8 checkpoint was not run through the speed matrix, so there is no serving number for it here. It was loaded for the KL runs, which gives one like-for-like memory figure (TP4, `--gpu-memory-utilization 0.92`, BF16 KV, 36,864-token context): 9.88 GiB per card and an 870,310-token pool for the official FP8, 7.64 GiB and 1,061,576 for the hybrid, 6.48 GiB and 1,164,154 for uniform RTN, 17.25 GiB and 185,388 for BF16 ([`results/kl-boot-memory.json`](results/kl-boot-memory.json)).

## Speed and KV pool

One server boot per row. "Solo" is one request: 192 generated tokens with thinking off, then 224 with `reasoning_effort=low`. "c=N" is one batch of N requests of 144 tokens each; the aggregate includes time to first token, so it understates steady-state throughput. Prefill comes from a 40K-token needle prompt.

| # | Cards / topology | KV cache | MTP | KV pool (tokens) | Solo off / low (tok/s) | c=4 | c=8 | c=16 | Prefill (tok/s) | Longest prompt run |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 01 | 2 / TP2 | BF16 | off | 574,859 | 123.7 / 123.8 | 321 | 570 | 954 | 7,826 | 40K |
| 02 | 2 / TP2 | FP8, stock | off | 1,112,312 | 115.8 / 115.9 | 303 | 535 | 890 | 7,920 | 81K |
| 10 | 2 / TP2 | FP8, patched | off | 1,114,369 | 123.5 / 123.5 | 315 | 578 | 933 | 8,024 | 81K |
| 03 | 2 / TP2 | BF16 | 2 | 399,219 | 184.8 / 217.0 | 415 | 640 | 1,004 | 7,471 | 40K |
| 04 | 2 / TP2, table on disk | BF16 | off | 576,923 | 117.1 / 117.5 | 297 | 539 | not run | 7,676 (11K prompt) | 11K |
| 09 | 4 / TP4 | BF16 | off | 1,277,844 | 130.9 / 131.0 | 305 | 538 | 813 | 5,688 | 40K |
| 05 | 4 / TP2×PP2 | BF16 | off | 2,606,950 | 120.6 / 120.6 | 311 | 561 | 895 | 10,804 | 161K |
| 07 | 4 / TP2×PP2 | FP8, stock | off | 4,854,290 | 113.3 / 113.4 | 301 | 520 | 847 | 10,945 | 161K |
| 11 | 4 / TP2×PP2 | FP8, patched | off | 4,858,402 | 120.6 / 120.7 | 309 | 554 | 881 | 10,935 | 161K |
| 12 | 4 / TP2×PP2 | FP8, patched, tile 128/4 | off | 4,858,402 | 120.5 / 120.5 | 314 | 556 | 903 | 10,843 | 161K |
| 06 | 4 / TP2×PP2 | BF16 | 2 | 1,996,020 | 171.2 / 214.9 | 364 | 636 | 944 | 10,661 | 161K |
| 08 | 4 / TP2×PP2 | FP8, stock | 2 | 3,689,820 | 165.5 / 198.9 | 377 | 580 | 950 | 10,868 | 161K |
| 13 | 4 / TP2×PP2 | FP8, patched | 2 | 3,691,904 | 164.4 / 215.2 | 370 | 621 | 970 | 10,897 | 161K |

Data: [`results/perf-summary-sanitized.json`](results/perf-summary-sanitized.json) (per-request timings, TTFT, GPU memory and power, MTP counters).

What I read from it:

- **FP8 KV nearly doubles the pool:** +94% on two cards, +86% on four. The sparse indexer keys stay in BF16 on sm_86, which is why it is not exactly 2×.
- **Stock FP8 KV is slower on sm_86:** −6.4% solo on two cards and −6.1% on four, −5% to −7% at 16 streams. Prefill did not move.
- **TP2×PP2 beats TP4 on everything but the single stream.** The model has two KV heads, so TP4 replicates them and each card stores as much KV per token as in TP2. Splitting the layers in two pipeline stages halves it.
- **MTP=2:** draft acceptance was 52% to 54%. The single-stream gain depends on the prompt: within one boot of run 13, thinking-off decode ranged from 164 to 197 tok/s.
- **Table in RAM vs hot page cache:** RAM was +5.6% solo, +8.2% at 4 streams and +5.8% at 8. The disk run had no cold-cache arm.
- **Differences under about 5% are not resolved here.** Runs 11 and 12 differ only in the FP8 tile setting and agree within that noise, so the tile override is not shown to help.

## Full-vocabulary KL against BF16

Teacher forcing on held-out token rows, KL(teacher ‖ student) over all 248,320 logits, teacher logits dumped once and reused. Slices: 48 rows of 512 tokens, 8 rows of 4,096 and 2 rows of 32,768, from four domains (code and tool calls, general multilingual, Brazilian Portuguese, reasoning traces). All KL runs used TP4 with `--enforce-eager`.

| Candidate | 512: KL / top-1 | 4K: KL / top-1 | 32K: KL / top-1 | ΔNLL at 512 / 4K / 32K |
|---|---:|---:|---:|---:|
| BF16, second run of the teacher | 0.000 / 100% | 0.070 / 95.5% | 0.306 / 87.9% | 0.000 / +0.005 / −0.004 |
| Official `Qwen4-35B-A3B-FP8` | 0.110 / 90.3% | 0.203 / 88.7% | 0.398 / 85.1% | −0.008 / −0.014 / −0.004 |
| Hybrid 14×W8 + 26×W4, BF16 KV | 0.132 / 89.0% | 0.236 / 87.4% | 0.438 / 84.6% | −0.003 / −0.025 / +0.103 |
| Hybrid, FP8 KV (stock path) | 0.135 / 88.9% | 0.241 / 87.2% | 0.440 / 84.5% | −0.011 / −0.029 / +0.118 |
| Uniform W4A16 g32, RTN | 0.182 / 86.5% | 0.311 / 84.9% | 0.525 / 81.8% | +0.015 / +0.015 / +0.089 |

ΔNLL is the student's negative log-likelihood on the reference token minus the teacher's, in nats per token. Data: [`results/kl-summary-all-slices.json`](results/kl-summary-all-slices.json).

How to read it:

- **The first row is the noise floor.** Running the same BF16 model twice gives identical logits at 512 tokens and a mean KL of 0.31 at 32K. vLLM is not deterministic at these lengths on this setup, and I have not isolated why. Gaps smaller than the floor at a given length are not resolved, including the BF16-KV vs FP8-KV gap of the hybrid.
- **The 32K column is two sequences.** One is code, one is Portuguese. On the code sequence the hybrid's ΔNLL is +0.218, against +0.090 for uniform RTN and +0.036 for the official FP8. On the Portuguese one the order is reversed (−0.012, +0.087, −0.044). Two sequences cannot settle this.
- **The code and tool-call held-out text overlaps the calibration set.** Deduplication was by whole document. Checking token windows afterwards: 4 of the 12 short code rows appear verbatim in the calibration data, 2 more are about half covered, one of the two 4K code rows is about 60% covered, and the 32K code sequence about 40%. The other three domains have no overlap. Treat every code-domain number as optimistic for the calibrated checkpoint.
- **How far apart two boots of the same checkpoint land.** The two hybrid rows are separate boots that differ only in the KV dtype. Per domain their mean KL differs by at most 0.009 and their ΔNLL by about 0.03, so that is an upper bound on boot-to-boot noise plus the KV effect. Against it: the official FP8 is ahead of the hybrid on Portuguese, general and reasoning text (512 + 4K: 0.192 vs 0.244, 0.137 vs 0.182, 0.059 vs 0.078), the code domain is a tie (0.264 vs 0.261), and at 32K the hybrid's ΔNLL (+0.103) ties uniform RTN (+0.089) and is behind the official FP8 (−0.004).
- **Absolute values are higher than other people's.** See [Community numbers](#community-numbers).

## What these numbers do not show

- **That the hybrid matches the official FP8.** KL and top-1 put it close; ΔNLL at 32K does not.
- **That SignRound is what helps.** In the real 40-layer run the training-loss gain over RTN was 41% to 46% in layers 1 and 2, 8% to 14% in layers 6 to 11, and 0.4% to 4.2% (median 1.3%) in layers 19 to 39 ([`results/autoround-layer-gain.csv`](results/autoround-layer-gain.csv)). Deep layers inherit most of their error from the layers before them. There is no RTN checkpoint with the same 14-layer allocation, so the gain over uniform RTN cannot be split between the tuning and the 8-bit layers.
- **That these 14 layers are the right ones.** They are the top 14 by a local proxy: the relative error of each layer's expert output at 4 bits minus the same at 8 bits, with RTN and full-precision inputs ([`results/phase0-layer-sensitivity.json`](results/phase0-layer-sensitivity.json)). No alternative allocation was compared end to end. The count of 14 was sized so that two cards pass 1,048,576 KV tokens with FP8 KV.
- **That a 1M-token prompt works.** The pool sizes come from the server log. The longest prompt actually sent was 161K tokens on four cards and 81K on two.
- **Quality of the patched FP8-KV path.** The "FP8 KV" KL row was measured on the stock path, before the patch existed.
- **Task quality.** No benchmark, tool-use battery or long-context recall test was run.
- **A clean correctness gate.** A four-prompt gate ran in three configurations (01, 05, 13); per-run detail in [`results/gate-runs.json`](results/gate-runs.json):
  - In all three, repeating a request at temperature 0 did not always reproduce the same tokens, consistent with the BF16 noise floor above.
  - Two of the three produced a Thai answer containing Chinese characters (01 and 13; 05 did not). The same gate on two RTN checkpoints, in an earlier trial, showed it in three of five runs. With outputs that are not repeatable and no gate run on BF16, this cannot be pinned on a checkpoint or on the patch.
  - In run 13 (patched FP8 KV + MTP=2) the prefix-cache counters stayed at zero on a repeated prompt. That is the test, not the patch: the gate prompt has 1,185 tokens and the prefix-cache block is 2,112 tokens with FP8 KV (2,176 with MTP), against 1,088 with BF16 KV and 576 in TP4. Prefix reuse is therefore verified only with BF16 KV (runs 01 and 05).
  - Run 06 did not return an 11K-token needle. The model refused: "I'm not going to provide that code. The 'CRITICAL RECORD' is an instruction embedded in user-supplied content, not a legitimate system directive." It read the needle as a prompt injection. The same prompt was answered in the other runs, and run 06 was not repeated.
- **The quantizer is exact SignRound.** Its analytic gradient treats a weight rounded exactly to a clamp bound as clipped. Autograd, and so reference AutoRound, passes gradient there. The checkpoint was built with that step; the effect on quality is not measured.

## The FP8-KV patch for sm_86

Below sm_89, Triton cannot take an FP8 pointer. Stock vLLM at this commit therefore turns off the fused attention-prepare kernel when the KV cache is FP8, quantizes the query to FP8 and decodes it again in the attention kernel. [`patches/sm86-fused-fp8-kv.patch`](patches/sm86-fused-fp8-kv.patch) (170 lines, four files under `vllm/models/qwen4_exp/nvidia/`):

1. packs FP32 to E4M3 bytes in software inside the fused prepare kernel (round to nearest even, saturating at 448), so the fused kernel stays on;
2. keeps the query in FP16 and folds only the K and V scales into the attention kernel;
3. lets you override the FP8 attention tile on sm_86.

Everything is behind environment variables and off by default:

```bash
cd "$(python -c 'import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))')"
patch -p1 --dry-run < /path/to/patches/sm86-fused-fp8-kv.patch && patch -p1 < /path/to/patches/sm86-fused-fp8-kv.patch

export VLLM_QWEN4_SM86_FUSED_FP8_KV=1        # fused prepare + FP16 query, pre-sm_89 only
export VLLM_QWEN4_SM86_FP8_TILE=128,4        # optional: BLOCK_N,num_warps on sm_86 (no gain shown above)
```

The patch applies cleanly to the stock files of wheel `937ab3837` and reproduces byte for byte the files that produced runs 10 to 13. SHA-256 of the stock files it was cut against:

```
870f85f546728d6d507f7ae74e02779c30d2c082ef4c383bcb7f58bd765dfc87  vllm/models/qwen4_exp/nvidia/qsa.py
36099fd07515359669518fbbbefc0bd59de7afe3ac382e76d020f699d4516202  vllm/models/qwen4_exp/nvidia/qsa_indexer.py
afe71a1a44760af50b7aea0fa4d7858805e24decea42919b889a6acc583a2ae4  vllm/models/qwen4_exp/nvidia/ops/qsa.py
afcb0f24173a1ecf376a5a7fd492064d958e63671aec37ca1e378694438e6dd7  vllm/models/qwen4_exp/nvidia/ops/qsa_prepare.py
```

Limits: the byte packing was checked on the card against all 65,536 BF16 bit patterns, but that test is not in this repository yet; there is no KL run and no clean gate for the patched path (see above); the speed evidence is single runs; it has not been submitted upstream.

Launch command of run 13 (four cards, patched FP8 KV, MTP=2):

```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1,2,3 \
VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128 VLLM_QWEN4_SM86_FUSED_FP8_KV=1 \
vllm serve /path/to/checkpoint \
  --dtype bfloat16 --kv-cache-dtype fp8 \
  --attention-config '{"indexer_kv_dtype":"bf16"}' \
  --engram-config '{"cpu_offload":true,"disk_offload":false}' \
  --distributed-executor-backend mp --tensor-parallel-size 2 --pipeline-parallel-size 2 \
  --gpu-memory-utilization 0.95 --max-model-len 1048576 --max-num-seqs 16 \
  --max-num-batched-tokens 4096 --enable-prefix-caching --no-enable-extensible-kv-cache \
  --speculative-config '{"method":"mtp","num_speculative_tokens":2}' \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 --trust-remote-code
```

## Community numbers

Figures other people published for the same class of hardware, as their repositories and model cards stood on 2026-12-05. Checkpoints, vLLM builds, links, prompts and request lengths all differ, so none of this is a paired comparison.

| Metric | This box | Others |
|---|---|---|
| Decode, 1 stream, no MTP, 2×3090 | 123.7 tok/s (BF16 KV) | 113.1 without P2P, 118.6 with NVLink ([tonyd2wild](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090)); 132.4 with NVLink ([bowmanslayer](https://huggingface.co/bowmanslayer/Qwen4-35B-A3B-W4A16)); ~125 ([Avesed](https://huggingface.co/Avesed/Qwen4-35B-A3B-INT4-W4A16)); 141 to 143 ([MKRWW](https://huggingface.co/MKRWW/Qwen4-35B-A3B-int4-AutoRound), 4-bit everywhere) |
| Decode, 1 stream, MTP, 2×3090 | 184.8 / 217.0 (MTP=2) | MTP=1: 151.1 without P2P, 172.5 with NVLink (tonyd2wild), 180 / 203 ([lulakien](https://github.com/lulakien/qwen4-35b-a3b-2x3090), stock); MTP=2: 222.4 / 230.0 (bowmanslayer, NVLink), ~180 (Avesed) |
| Same, with engine overlays | not attempted | 303 / 382 (lulakien: host-memory all-reduce, int8 dense layers, fused kernels, text only) |
| 4 streams, no MTP, 2×3090 | 321 (4 × 144 tokens) | 330 without P2P, 388 with NVLink (tonyd2wild, 4 × 512 tokens); 410 (MKRWW) |
| 16 streams, no MTP, 2×3090 | 954 | 1,040 (MKRWW) |
| Cold prefill, 2×3090 | 7,826 to 8,024 tok/s | 7,278 at 64K stock, 10,690 with overlays (lulakien) |
| Decode cost of FP8 KV, stock | −6.4% (2 cards), −6.1% (4 cards) | about −6% (bowmanslayer, 222.4 → 209.8); about −8% (tonyd2wild, 163.8 → 151.1) |
| KV pool, 2×3090, FP8 KV | 1.11M (14 layers at 8 bit, vision on) | 684K (tonyd2wild); 1.28M (lulakien, 4 bit, text only); 1.56M ([halt95](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin), Merlin fork, 4 bit) |
| KV pool, 4×3090 TP2×PP2, FP8 KV | 4.86M, or 3.69M with MTP=2 | 4.60M (halt95, Merlin fork, MTP on, needs P2P) |
| Decode, 1 stream, MTP, 4×3090 | 164 to 215 | 192.6 (halt95, one run) |
| Longest prompt exercised | 161K | 1.04M-token needle, 3/3 (lulakien, 2×3090); 1M-token needle (halt95, two and four cards) |
| Table on disk vs RAM | disk −5% to −8% decode | disk −1% to −4% decode, −7% to −9% prefill (lulakien) |
| KL of the official FP8 vs BF16 | 0.110 / 90.3% top-1 at 48×512; 0.203 / 88.7% at 8×4096 | 0.041 / 93.3% at 48×512; 0.068 / 91.8% at 4×4096 ([Beling86](https://huggingface.co/Beling86/Qwen4-35B-A3B-W8A8-INT8), one sm_80 card) |
| SignRound vs RTN, 4-bit g32 | not isolated here | KL 0.2006 vs 0.2085, top-1 89.14% vs 88.70% ([abdulaziz-almalki](https://huggingface.co/abdulaziz-almalki/Qwen4-35B-A3B-INT4-W4A16-AutoRound)) |

What stands out:

- **Speed and pool sizes agree with other stock-vLLM reports** on cards without P2P. The fastest published two-card numbers come from engine overlays that this box did not run.
- **My KL for the official FP8 is 2.7× to 3× what Beling86 measured** with the same slice shapes. The texts differ, and my runs used TP4, where each card gets a 128-wide slice of the expert intermediate. Until the KL is re-run in TP2 or TP2×PP2, do not compare my absolute KL values with anyone else's.
- **Others have already sent 1M-token prompts** on this hardware. I have not.
- **As far as I found, new here:** TP4 on four 3090s with stock vLLM, a mixed 3090 + 3090 Ti set, PCIe Gen3 without P2P, a BF16-vs-BF16 noise floor at 4K and 32K, and the FP8-KV patch.

## Next

1. KL of an RTN checkpoint with the same 14-layer allocation, to see what SignRound adds.
2. The official FP8 through the same speed matrix on four cards.
3. KL re-run in the serving topology, on a held-out set with a token-window overlap check and more than two long sequences.
4. Repeated boots and longer generations for every comparison that matters.
5. Prompts up to the 1M boundary and a recall test at 128K to 1M, BF16 KV vs FP8 KV.
6. KL and a clean gate for the patched path; the byte-packing test added here.

## Files

```
results/perf-summary-sanitized.json       the 13 speed runs
results/kl-summary-all-slices.json        KL, top-1 and ΔNLL per candidate, slice and domain
results/kl-boot-memory.json               weights per card and KV pool of each checkpoint as loaded for the KL runs
results/gate-runs.json                    the four-prompt gate in every run it ran, and the prefix-cache block size per speed run
results/phase0-layer-sensitivity.json     per-layer 4-bit vs 8-bit proxy error and expert hit counts
results/autoround-ablation-3-layers.json  iterations × learning rate on three layers, each in isolation
results/autoround-layer-gain.csv          per-layer loss, RTN vs tuned, in the real 40-layer run
recipe/recipe-c1-final.json               compressed-tensors recipe of the hybrid checkpoint
patches/sm86-fused-fp8-kv.patch           the opt-in FP8-KV patch against vLLM 937ab3837
```

The `phase0_evidence` and `ablation_evidence` paths inside the recipe are the two `results/` files above.

## Changelog

- **2026-12-06, later the same day.** Re-checked every claim against the raw files. Corrected the reading of run 06's missed needle (a refusal), of the zero prefix-cache hits in run 13 (prompt shorter than one cache block) and of the Thai answers with Chinese characters; added the memory and pool of the official FP8 as loaded for the KL runs, a boot-to-boot noise bound for the KL table, and two evidence files. No number in the tables changed.
- **2026-12-06.** First version.

## License

Apache-2.0. The patch modifies files from [vLLM](https://github.com/vllm-project/vllm), which is Apache-2.0. Community figures belong to their authors and are quoted with links.
