# Qwen4-35B-A3B on RTX 3090s (sm_86) with vLLM

Measurements of [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on two and four 24 GB Ampere cards, taken between 2026-12-05 and 2026-12-07, starting two days after the model came out:

1. **KV pools and speed:** a first pass of 13 serving configurations (one boot each), then a repeated matrix (three boots per arm) that adds the official FP8 checkpoint, on four cards (TP2×PP2) and two (TP2).
2. **Full-vocabulary KL** (248,320 tokens) against the BF16 model for the official FP8 checkpoint, a hybrid 8-bit/4-bit quant of my own, an RTN quant with the same layer allocation and a uniform 4-bit RTN quant, at 512, 4K and 32K tokens. Re-run on a held-out set with no overlap with the calibration data.
3. **Long context:** prompts up to 1,029,839 tokens and two recall tests from 128K to ~1M tokens.
4. **Flag levers**, a quantized MTP head and host-staged KV (HiSparse).
5. **Two community stacks run on this box:** lulakien's sm_86 overlays and halt95's Merlin, a vLLM fork.
6. **Task batteries:** the hybrid against the official FP8, with identical flags.
7. **An opt-in vLLM patch** that removes the decode penalty of the FP8 KV cache on pre-sm_89 cards.
8. **A third pass (2026-12-07, evening):** a crash at `--gpu-memory-utilization 0.97`, the linear-attention convolution state in FP32, and the official "1207" MTP weights.
9. **A fourth pass (2026-12-08):** flag levers on the deployed profile with a steadier measurement, the control booted three times.

**Status: preliminary in places.** The repeated speed matrix has three boots per arm (two for one arm). The first pass, the flag levers, the gate, the community stacks and the task batteries are one boot per arm (two for a few). Differences under about 5% are not resolved anywhere. The quality numbers have known limits, listed under [What these numbers do not show](#what-these-numbers-do-not-show). The evidence files in [`results/`](results/) are summaries extracted from the raw logs and JSON, so you can check every figure below.

**TL;DR**
- **KV pool, four cards (TP2×PP2, patched FP8 KV, vision on):** hybrid 4,858,402 tokens, official FP8 3,992,812 (+22% for the hybrid); with MTP=2, 3,691,904 against 3,185,336 (+16%). Single-stream and batched speed are the same within noise. On two cards the hybrid holds 1,114,369 tokens; the official FP8, booted at `--gpu-memory-utilization 0.97` with 18.82 GiB of weights per card, holds 279,620 tokens at a 65,536-token context.
- **Four cards without P2P:** TP2×PP2 gave 2.04× the KV pool and 1.9× the prefill speed of TP4, and +10% at 16 streams. TP4 was 8% faster on a single stream (first pass).
- **FP8 KV:** on stock vLLM it costs 4.8% to 6.2% single-stream decode on sm_86 (three boots); the patch removes that. Stock and patched FP8 KV are indistinguishable from BF16 KV in KL at 512, 4K and 32K tokens and in long-context recall, and nearly double the pool (+86% on four cards).
- **Fidelity to BF16:** official FP8 > hybrid (about 1 point of top-1 behind) > RTN with the hybrid's layer allocation > uniform 4-bit RTN, at every length. Both the SignRound tuning and the 8-bit layers contribute to the hybrid's lead over uniform RTN.
- **Tasks:** with identical flags the hybrid and the official FP8 tie on the batteries run here: 60 of 63 reasoning samples each, 10/10 long copies and 10/10 needles each, 3 of 286 retrieval items in favour of the FP8, and 103/103 against 99/103 checks on seven generation tasks (one sample each).
- **1M-token prompts:** a 1,029,839-token prompt prefilled in 117.6 s on four cards, and 959,651-token prompts decode at about 108 tok/s (four cards, no MTP). Salient needles are found up to 900,868 tokens (a third-party test), but look-alike lines in the middle of the context are lost above ~256K: 4 to 6 of 12 at 512K, 1 or 2 of 12 at ~1M, in every arm and on halt95's Merlin fork.
- **MTP:** 2 draft tokens are fastest on one stream (+47% to +75% over no MTP), 1 is best with concurrent requests, 3 is never best with the original MTP weights (with the 1207 weights 3 is fastest for code on one stream). MTP costs 18% to 34% of the pool. Quantizing the MTP head's routed experts to 4 bits gives back 4.2% (four cards) to 11.3% (two cards) of the pool at the same acceptance (one boot).
- **Utilization 0.97 is not safe with the hybrid (correction, 2026-12-07):** with the W4g32 MTP head at 0.97 the engine died with CUDA out-of-memory on a cold ~8.2K-token prompt, three times, also as the first request of a fresh boot. At 0.95 the same request passes (pool 3,846,168, −3.5%). See [Third pass](#third-pass-2026-12-07-evening).
- **The official "1207" MTP weights:** only the 31 `mtp.*` tensors changed. With 2 draft tokens, +3% (prose) and +4% (code) on one stream; with 3 draft tokens code reaches 274 tok/s (+20% over 2 drafts with the old weights), while prose and concurrent throughput stay about 10% below 2 drafts. One boot per arm.
- **Linear-attention state dtype:** the recurrent (SSM) state is already FP32 by default, from the checkpoint's `mamba_ssm_dtype`. Moving the convolution state to FP32 as well gave no measurable change in KL, top-1 or NLL, on one lot of two 32K-token sequences. (Corrected 2026-12-08: an earlier version of this line said the default state was BF16.)
- **Two flags that pay (2026-12-08, one boot per arm against three control boots):** `draft_lm_head_quantization: "nvfp4"` in the speculative config gives +5% (prose) and +7% (code) single-stream decode and +7% to +9% at 4 and 16 streams, for 1.2% of the pool; `--max-num-batched-tokens 2304` gives +2.5% pool at the same speed. `--max-cudagraph-capture-size 16` also gives +2.5% pool but throughput collapses with 8 and 16 concurrent requests (−78%, −69%). Not yet checked: that the first two leave the output tokens unchanged.
- **Community stacks on this box:** lulakien's overlays gave +37% (prose) and +92% (code) single-stream decode over his own stock control; halt95's Merlin on four cards without P2P gave a 4.60M-token pool and was 8% to 16% slower on one stream than this vLLM pin.

## Setup

| | |
|---|---|
| GPUs | 3× RTX 3090 + 1× RTX 3090 Ti, 24 GB each, sm_86, power limits 250 / 230 / 230 / 250 W, [gpu-unlock](https://github.com/Zagitta/gpu-unlock) loaded |
| Links | PCIe Gen3 (x16 / x8 / x16 / x16), no P2P between any pair |
| Host | 188 GiB ECC DDR4; EDAC corrected/uncorrected error counts were 0 before and after every run |
| Engine | vLLM wheel `0.35.0rc1.dev267+g937ab3837` (the merge of PR #71659), torch 2.14.0+cu132, for every run except the two community stacks |
| Two-card runs | GPU 2 (3090) + GPU 3 (3090 Ti) |

Flags common to every serving run unless a table says otherwise: `--dtype bfloat16`, `--attention-config '{"indexer_kv_dtype":"bf16"}'`, `--gpu-memory-utilization 0.95`, `--max-num-seqs 16`, `--max-num-batched-tokens 4096`, `--enable-prefix-caching`, `--no-enable-extensible-kv-cache`, `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=128`, vision tower loaded. The n-gram (PLE) table is the official FP8 one, held in pinned host RAM (`--engram-config '{"cpu_offload":true,"disk_offload":false}'`) unless the row says disk. The runs of 2026-12-06/07 use `--max-model-len 1048576` except where a table gives another context.

### The checkpoints

All 13 first-pass speed runs use one checkpoint, a hybrid quant of the routed experts only:

- 14 layers at **W8A16**, int8 per output channel: layers 0, 12, 13, 14, 17, 18, 20, 21, 22, 23, 24, 26, 36, 39;
- 26 layers at **W4A16**, int4 symmetric, group size 32;
- everything else in BF16: attention and its sparse indexer, the Gated DeltaNet layers, shared experts, routers, hyper-connections, embeddings, `lm_head`, vision tower, MTP head;
- rounding tuned with SignRound (AutoRound-style), 250 iterations, 256 × 4096 calibration tokens.

It is 48.3 GiB on disk and loads at 14.34 GiB per card in TP2, or 7.17 to 7.30 GiB per card in TP2×PP2 (8.52 GiB on the stage that holds the MTP layer when MTP is on). The recipe is in [`recipe/recipe-c1-final.json`](recipe/recipe-c1-final.json). **The weights are not published.**

Two other checkpoints appear below:

- the official `Qwen/Qwen4-35B-A3B-FP8`, now through the serving matrix: 9.24 to 9.71 GiB per card in TP2×PP2 (10.23 GiB on the MTP stage), 18.82 GiB per card in TP2;
- for KL only, an RTN checkpoint with exactly the hybrid's allocation (the same 14 layers at W8, the same 26 at W4 g32) and no SignRound: 14.34 GiB per card in TP2, like the hybrid.

From the first KL pass, one like-for-like memory figure (TP4, `--gpu-memory-utilization 0.92`, BF16 KV, 36,864-token context): 9.88 GiB per card and an 870,310-token pool for the official FP8, 7.64 GiB and 1,061,576 for the hybrid, 6.48 GiB and 1,164,154 for uniform RTN, 17.25 GiB and 185,388 for BF16 ([`results/kl-boot-memory.json`](results/kl-boot-memory.json)).

## Speed and KV pool

### First pass: 13 configurations, one boot each (2026-12-05/06)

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

### Repeated matrix, with the official FP8 (2026-12-06/07)

Three boots per arm; the tables give the means, and min and max per arm are in [`results/serving-matrix-repeated.json`](results/serving-matrix-repeated.json). The probes differ from the first pass, so the two tables do not compare row for row: "Solo" is one request of up to 2,048 tokens per prompt (prose and code with the server's default thinking, a reasoning prompt with `reasoning_effort=low`), decode rate without TTFT; "c=N" is N simultaneous requests of up to 512 tokens, aggregate with TTFT; prefill comes from needle prompts of 49,905 and 202,770 tokens.

Four cards, TP2×PP2, 1,048,576-token context:

| Checkpoint | KV cache | MTP | KV pool (tokens) | Solo prose / code / reasoning (tok/s) | c=4 | c=8 | c=16 | Prefill at 49.9K / 202.8K (tok/s) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| Hybrid | BF16 | 0 | 2,606,950 | 120.4 / 120.7 / 121.0 | 334 | 623 | 972 | 10,765 / 10,688 |
| Hybrid | BF16 | 2 | 1,996,020 | 177.3 / 209.3 / 202.3 | 440 | 710 | 1,054 | 10,735 / 10,713 |
| Hybrid | FP8, patched | 0 | 4,858,402 | 120.1 / 119.0 / 121.0 | 348 | 625 | 970 | 10,806 / 10,872 |
| Hybrid | FP8, patched | 2 | 3,691,904 | 180.5 / 208.2 / 205.3 | 444 | 724 | 1,048 | 11,052 / 10,906 |
| Hybrid | FP8, stock | 0 | 4,854,290 | 112.9 / 113.3 / 113.5 | 343 | 597 | 939 | 10,792 / 10,864 |
| Official FP8 | BF16 | 0 | 2,141,155 | 119.2 / 119.4 / 119.6 | 352 | 602 | 911 | 10,541 / 10,480 |
| Official FP8 | BF16 | 2 | 1,723,496 | 178.3 / 200.4 / 196.9 | 439 | 706 | 1,002 | 10,494 / 10,491 |
| Official FP8 | FP8, patched | 0 | 3,992,812 | 119.3 / 119.4 / 119.7 | 342 | 605 | 930 | 10,562 / 10,663 |
| Official FP8 | FP8, patched | 2 | 3,185,336 | 175.8 / 203.4 / 195.9 | 439 | 707 | 1,026 | 10,818 / 10,702 |

Two cards, TP2:

| Checkpoint | KV cache | MTP | Context | Boots | KV pool (tokens) | Solo prose / code / reasoning | c=4 | c=8 | c=16 | Prefill at 49.9K |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Hybrid | BF16 | 0 | 262,144 | 3 | 574,859 | 123.6 / 123.7 / 123.9 | 370 | 630 | 1,007 | 7,631 |
| Hybrid | BF16 | 2 | 262,144 | 3 | 399,219 | 180.3 / 207.7 / 206.6 | 459 | 721 | 1,076 | 7,306 |
| Hybrid | FP8, patched | 0 | 1,048,576 | 2 | 1,114,369 | 123.7 / 123.8 / 123.9 | 367 | 636 | 1,018 | 7,820 |
| Hybrid | FP8, patched | 2 | 1,048,576 | 0 of 2 | did not boot | | | | | |
| Official FP8, utilization 0.97 | FP8, patched | 0 | 65,536 | 1 | 279,620 | 122.3 / 122.2 / 122.3 | 354 | 610 | 957 | 7,544 |

What I read from it:

- **Hybrid against official FP8, four cards, patched FP8 KV:** +21.7% pool without MTP and +15.9% with MTP=2, at the same speed: solo −0.3% to +1.1% without MTP, +2.4% to +4.8% with MTP=2 (where single streams move by up to 4.2% between boots).
- **Patched FP8 KV against BF16 KV** (hybrid, no MTP): +86.4% pool, solo −0.3% / −1.4% / 0.0%. **Stock against patched:** −6.0% / −4.8% / −6.2% solo, −1.5% to −4.5% batched.
- **MTP=2 against none** (patched FP8 KV): solo +50% / +75% / +70% for the hybrid and +47% / +70% / +64% for the official FP8, +8% and +10% at 16 streams, for −24.0% and −20.2% of the pool. Acceptance was 53.8% to 55.2% in every MTP arm, 2.08 to 2.11 tokens per step.
- **Two cards against four** (hybrid, patched FP8 KV, no MTP): −77.1% pool, +2.4% to +4.0% solo, +1.7% to +5.3% batched. A cold ~1M-token prefill takes 170 s on two cards against 105 s on four (next section).
- **MTP with FP8 KV and a 1M context does not fit on two cards:** vLLM needs 6.46 GiB of KV for one 1,048,576-token request and had 4.72 GiB; it estimated the maximum length at 752,896. A 4-bit MTP head moves that to 839,936 (see [Quantized MTP head](#quantized-mtp-head)); at a 524,288-token context it boots.
- **The official FP8 on two cards** was run only at utilization 0.97 (0.95 was not tried), and its pool (279,620 tokens) is too small for one 1M-token request. The comparison with the hybrid on two cards mixes contexts and utilization, so I do not quote a percentage.
- **The pools of the first pass reproduce exactly** (runs 01, 03, 05, 06, 07, 10, 11, 13).
- **Prefix reuse:** the second turn of a 12,077-token prompt came back in 195 to 268 ms, against 1.2 to 1.6 s for the first, in every arm.
- **Boot-to-boot spread:** single-stream decode moved by at most 1.4% without MTP (one point at 4.6%) and by up to 4.7% with MTP; 8 and 16 streams by up to 6.4%; prefill by up to 1.9%. Four streams moved by up to 13%, so the c=4 column does not resolve anything.

## Full-vocabulary KL against BF16

Teacher forcing on held-out token rows, KL(teacher ‖ student) over all 248,320 logits, teacher logits dumped once and reused, every run with `--enforce-eager`. ΔNLL is the student's negative log-likelihood on the reference token minus the teacher's, in nats per token.

### Second pass: clean held-out set, candidates in TP2 (2026-12-06)

- **Held-out set:** 48 rows of 512 tokens, 8 of 4,096 and 4 of 32,768, from the same four domains as before (code, general multilingual, Brazilian Portuguese, reasoning traces), with **no 48-token window in common with the calibration data** (checked by content hash). The code domain is code only: every agent/tool-call conversation candidate overlapped the calibration set and was dropped.
- **Topology:** candidates in TP2 (two at a time, one per pair of cards); the teacher and its noise floor in TP2×PP2 for 512 and 4K, and in TP4 for 32K, because scoring 32K sequences in TP2×PP2 hit vLLM's and NCCL's watchdog timeouts.
- **Statistics:** 95% percentile bootstrap over sequences; paired differences use the same sequences on both sides.

| Candidate | 512: KL / top-1 | 4K: KL / top-1 | 32K a (pt-BR + code): KL / top-1 | 32K b (general + reasoning): KL / top-1 | ΔNLL at 512 / 4K / 32K a / 32K b |
|---|---:|---:|---:|---:|---:|
| BF16, second run (noise floor) | 0.000 / 100% | 0.043 / 96.5% | 0.170 / 89.3% | 0.075 / 93.2% | 0.000 / −0.001 / −0.002 / −0.007 |
| Official `Qwen4-35B-A3B-FP8` | 0.095 / 91.7% | 0.139 / 91.3% | 0.229 / 87.3% | 0.107 / 91.4% | +0.006 / −0.013 / −0.002 / −0.003 |
| Hybrid 14×W8 + 26×W4, BF16 KV | 0.112 / 90.7% | 0.169 / 90.0% | 0.269 / 86.2% | 0.132 / 90.5% | +0.002 / −0.018 / −0.018 / −0.022 |
| Hybrid, FP8 KV, stock | 0.113 / 90.6% | 0.168 / 90.2% | 0.267 / 86.0% | 0.131 / 90.4% | +0.006 / −0.004 / −0.031 / −0.021 |
| Hybrid, FP8 KV, patched | 0.115 / 90.6% | 0.165 / 90.1% | 0.269 / 86.0% | 0.132 / 90.4% | +0.007 / −0.004 / +0.006 / −0.020 |
| RTN, same 14×W8 + 26×W4 allocation | 0.138 / 89.4% | 0.199 / 89.0% | 0.307 / 85.1% | 0.147 / 89.7% | +0.030 / −0.024 / +0.011 / +0.033 |
| Uniform W4A16 g32, RTN | 0.157 / 88.5% | 0.217 / 88.2% | 0.338 / 84.0% | 0.171 / 88.5% | +0.026 / −0.002 / +0.034 / +0.061 |

The same checkpoints in TP4, 512 slice only: hybrid 0.112 / 90.6%, official FP8 0.094 / 91.8%.

Paired differences (A − B; KL as a difference in mean KL, top-1 in points; 95% interval in brackets):

| Pair (A − B) | KL at 512 | KL at 4K | Top-1 at 512 / 4K | KL at 32K a / 32K b | Sequences where A has the higher KL (512, 4K) |
|---|---:|---:|---:|---:|---:|
| Hybrid − official FP8 | +0.017 [+0.009, +0.025] | +0.031 [+0.015, +0.047] | −1.0 / −1.3 | +0.040 / +0.026 | 40/48, 8/8 |
| Same-allocation RTN − hybrid | +0.026 [+0.015, +0.041] | +0.030 [+0.016, +0.045] | −1.3 / −1.0 | +0.038 / +0.015 | 45/48, 8/8 |
| Uniform RTN − same-allocation RTN | +0.019 [+0.008, +0.030] | +0.018 [+0.011, +0.025] | −0.9 / −0.8 | +0.032 / +0.024 | 41/48, 8/8 |
| FP8 KV stock − BF16 KV (hybrid) | +0.002 [−0.005, +0.008] | −0.001 [−0.009, +0.006] | −0.1 / +0.2 | −0.002 / −0.001 | 28/48, 5/8 |
| FP8 KV patched − BF16 KV (hybrid) | +0.003 [−0.003, +0.010] | −0.004 [−0.010, +0.001] | −0.1 / +0.1 | 0.000 / 0.000 | 29/48, 3/8 |

Data: [`results/kl-heldout-v2.json`](results/kl-heldout-v2.json) (per slice, per domain and per sequence, with intervals, the paired differences and the memory of each boot).

What I read from it:

- **The measurement separates the checkpoints at 512 and 4K.** The floor is exactly zero at 512 and 0.043 at 4K; the paired intervals of the three checkpoint pairs exclude zero, and the order is the same in both slices: official FP8, hybrid, same-allocation RTN, uniform RTN.
- **At 32K the floor is as large as the effects.** Two BF16 runs differ by 0.007 (reasoning) to 0.250 (pt-BR) mean KL per sequence, more than any gap between candidates. The order of the candidates is the same in all four 32K sequences and in each pair both sequences have the same sign, but the size of the gaps is not measured. With two sequences per batch I quote no interval there.
- **What SignRound adds, and what the 8-bit layers add.** Of the hybrid's lead over uniform RTN at 512 (+0.046 KL, 2.2 points of top-1), the same allocation rounded by RTN accounts for +0.019 and 0.9 points; the remaining +0.026 and 1.3 points are the tuning. At 4K the split is +0.018 and +0.030. This answers the first item of the old Next list.
- **FP8 KV, stock or patched, is not distinguishable from BF16 KV** at 512, 4K or 32K: every interval straddles zero, and the 32K differences are at most 0.002.
- **ΔNLL separates few pairs:** the two RTN checkpoints from the hybrid at 512, and uniform RTN from same-allocation RTN at 4K. Hybrid against official FP8 and every KV pair cross zero. At 32K the three hybrid arms span −0.031 to +0.006, which is the noise of that number with two sequences.
- **By domain** (512 + 4K together) the hybrid is behind the official FP8 in all four: pt-BR 0.212 against 0.174, general 0.169 against 0.132, code 0.162 against 0.148, reasoning 0.035 against 0.026.

What changed from the first pass:

- **TP4 does not inflate the KL.** The same checkpoint gives the same KL at 512 in TP4 and TP2 (hybrid 0.1124 and 0.1116, official FP8 0.0941 and 0.0950). The first pass's caveat that its absolute values might come from TP4 does not hold.
- **The hybrid's 32K ΔNLL of +0.103 did not repeat** on the clean set: −0.018 and −0.022 on the two 32K batches. In the first pass it came from one code sequence.
- **The code-domain tie of the first pass** (0.264 against 0.261) does not hold on clean text: the hybrid is behind there too. The first pass's code text overlapped the calibration data.
- The absolute values are lower than in the first pass (official FP8 0.095 against 0.110 at 512), with different text and topology.

### First pass: TP4, held-out set overlapping the calibration data in code (2026-12-05/06)

Slices: 48 rows of 512 tokens, 8 rows of 4,096 and 2 rows of 32,768, from the same four domains. All runs in TP4.

| Candidate | 512: KL / top-1 | 4K: KL / top-1 | 32K: KL / top-1 | ΔNLL at 512 / 4K / 32K |
|---|---:|---:|---:|---:|
| BF16, second run of the teacher | 0.000 / 100% | 0.070 / 95.5% | 0.306 / 87.9% | 0.000 / +0.005 / −0.004 |
| Official `Qwen4-35B-A3B-FP8` | 0.110 / 90.3% | 0.203 / 88.7% | 0.398 / 85.1% | −0.008 / −0.014 / −0.004 |
| Hybrid 14×W8 + 26×W4, BF16 KV | 0.132 / 89.0% | 0.236 / 87.4% | 0.438 / 84.6% | −0.003 / −0.025 / +0.103 |
| Hybrid, FP8 KV (stock path) | 0.135 / 88.9% | 0.241 / 87.2% | 0.440 / 84.5% | −0.011 / −0.029 / +0.118 |
| Uniform W4A16 g32, RTN | 0.182 / 86.5% | 0.311 / 84.9% | 0.525 / 81.8% | +0.015 / +0.015 / +0.089 |

Data: [`results/kl-summary-all-slices.json`](results/kl-summary-all-slices.json).

How to read it:

- **The first row is the noise floor.** Running the same BF16 model twice gives identical logits at 512 tokens and a mean KL of 0.31 at 32K. vLLM is not deterministic at these lengths on this setup, and I have not isolated why.
- **The 32K column is two sequences**, one code and one Portuguese. On the code sequence the hybrid's ΔNLL is +0.218, against +0.090 for uniform RTN and +0.036 for the official FP8; on the Portuguese one the order is reversed (−0.012, +0.087, −0.044). The second pass, with four clean 32K sequences, did not reproduce the hybrid's deficit.
- **The code held-out text overlaps the calibration set.** Deduplication was by whole document. Checking token windows afterwards: 4 of the 12 short code rows appear verbatim in the calibration data, 2 more are about half covered, one of the two 4K code rows is about 60% covered, and the 32K code sequence about 40%. The other three domains have no overlap. This is why the second pass exists.
- **Boot-to-boot noise.** The two hybrid rows are separate boots that differ only in the KV dtype. Per domain their mean KL differs by at most 0.009 and their ΔNLL by about 0.03.

## Gate: determinism, CJK characters, prefix reuse

**First gate (four prompts, 2026-12-05/06).** Four prompts, each sent twice at temperature 0, plus a repeated 1,185-token prompt, in runs 01, 05 and 13; per-run detail in [`results/gate-runs.json`](results/gate-runs.json):

- Repeating a request at temperature 0 did not always reproduce the same tokens.
- Two of the three runs produced a Thai answer containing Chinese characters (01 and 13; 05 did not). The same gate on two RTN checkpoints, in an earlier trial, showed it in three of five runs.
- In run 13 (patched FP8 KV + MTP=2) the prefix-cache counters stayed at zero on a repeated prompt. That is the test, not the patch: the gate prompt has 1,185 tokens and the prefix-cache block is 2,112 tokens with FP8 KV (2,176 with MTP), against 1,088 with BF16 KV and 576 in TP4.
- Run 06 did not return an 11K-token needle. The model refused: "I'm not going to provide that code. The 'CRITICAL RECORD' is an instruction embedded in user-supplied content, not a legitimate system directive." It read the needle as a prompt injection. The same prompt was answered in the other runs, and run 06 was not repeated.

**Widened gate (2026-12-06), now including BF16.** Four cards, TP2×PP2, one boot per arm: 40 language prompts (16 pt-BR, 12 Spanish, 12 Thai) scanned for CJK characters, 8 prompts sent 3 times at temperature 0 with `reasoning_effort=low` (24 pairs, up to 1,024 tokens each), a two-turn prefix-reuse probe of 4,439 tokens and two needles. BF16 runs with a 65,536-token context, because a 1M context does not fit with BF16 weights.

| Arm | KV pool (tokens) | Thai answers with CJK | pt-BR / Spanish answers with CJK | Identical repeat pairs | Median common prefix (tokens) | Prefix hits, second turn | Needles at 13,063 / 47,283 tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 577,425 | 10 of 12 (55 characters) | 0 of 16 / 0 of 12 | 24 of 24 | 1,024 | 4,352 of 4,439 | found / found |
| Official FP8, BF16 KV | 2,141,155 | 4 of 12 (16) | 1 of 16 (1 character) / 0 of 12 | 0 of 24 | 43 | 4,352 of 4,439 | found / found |
| Hybrid, BF16 KV | 2,606,950 | 4 of 12 (14) | 0 of 16 / 0 of 12 | 0 of 24 | 38.5 | 4,352 of 4,439 | found / found |
| Hybrid, patched FP8 KV, MTP=2 | 3,591,841 | 7 of 12 (25) | 0 of 16 / 0 of 12 | 0 of 24 | 35 | 4,352 of 4,439 | found / found |

Data: [`results/gate-extended.json`](results/gate-extended.json).

What changed:

- **The Thai answers with Chinese characters come from the model as served here, not from the quantization:** BF16 had the most (10 of 12 answers, 1.87 CJK characters per 1,000).
- **BF16 repeats itself at temperature 0 on these prompts; the quantized checkpoints do not.** BF16 gave 24 identical pairs of 24; the official FP8 and the hybrid gave none, diverging after a median of 35 to 43 tokens. So the non-repeatable output of the first gate belongs to the quantized serving path on this stack, not only to long contexts. The cause is not isolated. (In the KL harness BF16 itself diverges at 4K and 32K, so there are two effects.)
- **Prefix reuse is now verified with patched FP8 KV and MTP=2:** the second turn hit 4,352 of 4,439 prompt tokens, as with BF16 KV. The probe is longer than one FP8-KV cache block.
- In the MTP arm the server counted 54,002 draft tokens and 30,320 accepted (20,825 of 27,001 at the first position, 9,495 of 27,001 at the second).

## Long context: 1M-token prompts and recall

**A 1M-token prompt works.** At `--gpu-memory-utilization 0.97` (official FP8, four cards, patched FP8 KV, MTP=2, pool 3,327,092), a 535,430-token prompt prefilled in 54.2 s (9,874 tok/s) and a **1,029,839-token prompt in 117.6 s (8,758 tok/s)**; the needle in both came back ([`results/flag-levers.json`](results/flag-levers.json), block `prompt_fill_1m`). In the recall tests below, 959,651- to 959,668-token prompts ran on four cards and on two.

Two recall tests:

- **Ours:** a document of numbered records, one line each, every line with a 5-digit code; 12 questions per size, each asking for the code of one record, at depths from 1% to 99%. The needle is a line like its neighbours. Greedy, answers up to 256 tokens.
- **Third-party:** [tonyd2wild](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090)'s `bench/needle.py`: three salient sentences ("IMPORTANT: VAULT CODE ALPHA is ...") at 10%, 50% and 90% of a haystack of varied inventory records, all three asked at once, greedy, thinking off.

**Stepped test** (one document growing from 128K to ~1M in one session; at each step a 256-token decode request, then the 12 questions; two reps per arm; four cards unless noted):

| Arm | 128K (124,977 tokens) | 256K (250,874) | 512K (502,692) | ~1M (959,651) | Step TTFT (s) | Decode of a 256-token reply (tok/s) |
|---|---:|---:|---:|---:|---:|---:|
| Hybrid, BF16 KV | 12, 12 | 11, 11 | 5, 5 | 2, 2 | 11.5 / 12.6 / 27.2 / 57.3 | 117 / 115 / 112 / 108 |
| Hybrid, patched FP8 KV | 12, 12 | 10, 10 | 5, 5 | 2, 2 | 11.4 / 12.4 / 26.7 / 56.2 | 117 / 115 / 112 / 108 |
| Hybrid, patched FP8 KV, MTP=2 | 11, 11 | 11, 10 | 3, 3 | 2, 2 | 11.4 / 12.3 / 26.5 / 55.9 | 147 / 133 / 135 / 128 |
| Hybrid, patched FP8 KV, two cards | 12, 11 | 10, 10 | 5, 5 | 2, 2 | 16.4 / 18.4 / 42.1 / 93.9 | 120 / 117 / 114 / 109 |
| Merlin 3.0.2.4, halt95's W4A16, MTP=3 (one run) | 12 | 11 | 5 | 2 | 14.1 / 15.2 / 32.8 / 69.1 | 122 / 128 / 132 / 136 |

Each step reuses the prefix of the previous one, so its TTFT covers only the new part of the document.

**Battery test** (a separate document per size, so the first question is a cold prefill; reasoning off and `reasoning_effort=low`, two reps each; correct answers out of 48 per size):

| Arm | 128K | 256K | 512K | ~1M | Cold TTFT at 959,668 tokens (rep 1, reasoning off) |
|---|---:|---:|---:|---:|---:|
| Hybrid, BF16 KV, four cards | 45 | 38 | 18 | 7 | 107.0 s |
| Hybrid, stock FP8 KV, four cards | 45 | 38 | 19 | 7 | 105.2 s |
| Hybrid, patched FP8 KV, four cards | 46 | 42 | 18 | 7 | 105.0 s |
| Official FP8, patched FP8 KV, four cards | 42 | 42 | 17 | 7 | 106.9 s |
| Hybrid, patched FP8 KV, two cards | 45 | 41 | 17 | 7 | 170.4 s |

With `reasoning_effort=low`, some answers at ~1M came back empty (1 to 9 of 24 per arm, plus one at 256K): the reasoning used up the 256-token answer budget. They count as wrong.

Correct answers by needle depth, all 20 battery passes together (no arm differs from the others):

| Depth | 0.010 | 0.099 | 0.188 | 0.277 | 0.366 | 0.455 | 0.545 | 0.634 | 0.723 | 0.812 | 0.901 | 0.990 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 128K | 20 | 20 | 20 | 20 | 20 | 20 | 10 | 16 | 20 | 17 | 20 | 20 |
| 256K | 20 | 20 | 7 | 19 | 20 | 20 | 20 | 0 | 20 | 15 | 20 | 20 |
| 512K | 20 | 7 | 0 | 0 | 0 | 1 | 1 | 0 | 20 | 0 | 20 | 20 |
| ~1M | 20 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 15 |

**Both tests on one boot** (official FP8, four cards, patched FP8 KV, MTP=2, pool 3,185,336):

| Size | Third-party: 3 salient needles | Ours: 12 look-alike lines |
|---|---:|---:|
| ~125K | not run | 12 of 12 |
| ~250K | 3 of 3 (250,279 tokens, 24 s) | 11 of 12 |
| ~420K | 3 of 3 (420,479 tokens, 42 s) | not run |
| ~500K | 3 of 3 (500,576 tokens, 49 s) | 4 of 12 |
| ~900K to ~1M | 3 of 3 (900,868 tokens, 96 s) | 2 of 12 (959,668 tokens) |

Data: [`results/long-context-recall.json`](results/long-context-recall.json) (every question, by depth, with prompt sizes and TTFT).

What I read from it:

- **The ~1M prompt fits and decodes** at about 108 tok/s on four cards without MTP, 128 with MTP=2, and 109 on two cards.
- **Salient information is found at any depth up to ~900K tokens; lines that look like their neighbours are lost in the middle of the context above ~256K.** At 512K the model finds the start and the last third, at ~1M only the first and last needles. Both readings are true at once; which one matters depends on the use.
- **The drop is not the FP8 KV cache, the expert quantization or this vLLM build:** it is the same with BF16 KV, stock and patched FP8 KV, the hybrid and the official FP8, two and four cards, and on Merlin (a vLLM fork with its own kernels) with halt95's checkpoint. BF16 was not measured at these lengths (it does not fit with this context), so this does not separate the model from the sm_86 attention path. A hypothesis, not tested: the sparse attention indexer's budget (`indexer_budget` 2,048 in the config).
- **Up to 256K our test stays at 8 to 12 of 12**, with two weak depths at 256K (0.188 and 0.634) that repeat across arms: a property of the document, not noise.
- **MTP=2 in the stepped test** gave 3 of 12 at 512K in both reps, against 5 without MTP. Draft tokens are verified by the target model, but on a different batch shape; one arm, two reps, not investigated.

## Flag levers

One boot per arm except where noted; the base profile is the official FP8 on four cards, patched FP8 KV, MTP=2, utilization 0.95, 16 sequences, 1M context; the two-card arms use the hybrid. Same probes as the repeated matrix. Data: [`results/flag-levers.json`](results/flag-levers.json).

**Memory headroom:**

| Arm | KV pool (tokens) | Against the base | Solo prose / code / reasoning | c=4 |
|---|---:|---:|---:|---:|
| Base (utilization 0.95, 16 sequences) | 3,185,336 | | 181 / 202 / 206 | 429 |
| `--gpu-memory-utilization 0.97` | 3,327,092 | +4.5% | 178 / 205 / 201 | 421 |
| `--gpu-memory-utilization 0.98` | did not boot | | | |
| `--max-num-seqs 8` | 3,243,706 | +1.8% | 175 / 202 / 200 | 397 |
| `--max-num-seqs 4` | 3,274,975 | +2.8% | 176 / 195 / 194 | 418 |
| `--language-model-only` (no vision tower) | 3,181,166 | −0.1% | 173 / 206 / 195 | 441 |
| `--max-cudagraph-capture-size 16` | 3,283,314 | +3.1% | 180 / 203 / 206 | 397 |

- 0.97 is the highest value that boots: at 0.98 the cards had about 23.05 of 23.56 GiB free at startup, less than the requested share. **Correction (2026-12-07): 0.97 boots but is not safe.** This row is one boot of the official FP8; the hybrid with the W4g32 MTP head at 0.97 died on prefill, see [Third pass](#third-pass-2026-12-07-evening).
- Dropping the vision tower frees 0.43 GiB per card on the first stage (9.28 instead of 9.71 GiB) and the pool does not move: the limit is the second stage, where the MTP layer sits.

**Prefill chunk (`--max-num-batched-tokens`) and card order** (two boots each):

| Arm | Prefill at 49,905 tokens | Prefill at 202,770 tokens | KV pool |
|---|---:|---:|---:|
| 4,096, cards 0,1,2,3 | 10,688 | 10,645 | 3,185,336 |
| 8,192 | 8,885 (boots differ by 42%) | 10,968 (+3.0%) | 2,933,094 (−7.9%) |
| 16,384 | 9,524 | 10,728 (+0.8%) | 2,432,779 (−23.6%) |
| 4,096, cards 0,2,1,3 | 9,651 | 9,647 (−9.4%) | 3,185,336 |
| 4,096, cards 0,3,1,2 | 9,589 | 9,568 (−10.1%) | 3,189,505 |

A bigger chunk gains at most 3% of long prefill and costs 8% to 24% of the pool. The two boots of each arm agree within 0.4% on the 202,770-token prompt, so the −9% to −10% of the other card orders is an effect (GPU 0 is alone on one NUMA node).

**MTP draft tokens:**

Two cards, hybrid, patched FP8 KV, 524,288-token context, two boots each:

| MTP | KV pool | Solo prose / code / reasoning | c=4 / 8 / 16 | Acceptance | Tokens per step |
|---|---:|---:|---:|---:|---:|
| 0 | 1,084,595 | 123.6 / 123.6 / 123.7 | 369 / 635 / 1,011 | | |
| 1 | 798,258 (−26.4%) | 178.3 / 188.2 / 189.2 | 480 / 777 / 1,153 | 75.7% | 1.76 |
| 2 | 744,408 (−31.4%) | 183.4 / 215.2 / 210.1 | 461 / 721 / 1,088 | 54.8% | 2.10 |
| 3 | 721,388 (−33.5%) | 173.1 / 200.0 / 197.4 | 401 / 618 / 951 | 39.4% | 2.18 |

Four cards, official FP8, patched FP8 KV (MTP 0 and 2 from the repeated matrix, three boots; 1 and 3 two boots):

| MTP | KV pool | Solo prose / code / reasoning | c=4 / 8 / 16 | Acceptance |
|---|---:|---:|---:|---:|
| 0 | 3,992,812 | 119.3 / 119.4 / 119.7 | 342 / 605 / 930 | |
| 1 | 3,274,249 (−18.0%) | 167.7 / 181.6 / 180.3 | 449 / 737 / 1,051 | 74.6% |
| 2 | 3,185,336 (−20.2%) | 175.8 / 203.4 / 195.9 | 439 / 707 / 1,026 | 55.2% |
| 3 | 3,141,591 (−21.3%) | 163.3 / 190.1 / 186.5 | 377 / 609 / 886 | 38.9% |

- The pool cost is in having the MTP layer (its KV and weights), not in the number of draft tokens: from 1 to 3 the pool moves by 3 to 7 points.
- MTP=2 beats MTP=1 on one stream (+5% / +12% / +9% on four cards, +3% / +14% / +11% on two) and loses 2% to 7% with concurrent requests. MTP=3 is below MTP=2 everywhere and, at 16 streams, below no MTP.

**Cheaper drafting and layer partition** (one boot each):

| Arm | KV pool | Solo prose / code / reasoning / code edit | c=4 / 8 / 16 | Acceptance |
|---|---:|---:|---:|---:|
| Two cards, MTP=2 | 744,408 | 182 / 210 / 207 / 205 | 449 / 724 / 1,086 | 55.4% |
| Two cards, MTP=2 + `index_share_for_mtp_iteration` | 744,408 | 179 / 215 / 216 / 202 | 474 / 706 / 1,076 | 54.4% |
| Two cards, n-gram (4 tokens, window 2 to 5) | 928,183 | 110 / 131 / 126 / 144 | 261 / 385 / 537 | 2.8% |
| Four cards, n-gram | 3,707,978 | 102 / 124 / 115 / 155 | 241 / 363 / 480 | 2.4% |

- n-gram drafting is slower than no drafting on prose (110 against 124 tok/s on two cards, 102 against 119 on four), halves batched throughput and does not win even on the code-edit prompt. Its settings were not tuned.
- `index_share_for_mtp_iteration` gives the same pool and the same speed within noise.
- Layer partition (`VLLM_PP_LAYER_PARTITION`, MTP=2, four cards): `22,18` gave +4.0% pool and −6.6% prefill (10,016 against 10,719 tok/s at 49,903 tokens); `23,17` gave no pool (−0.9%) and −10% prefill.

**Host-staged KV (HiSparse), two cards** (hybrid, patched FP8 KV, no MTP, `--kv-transfer-config` with `HiSparseConnector` and `host_pool_gib` 64, one boot):

| Arm | KV pool (tokens) | Solo prose / code / reasoning | c=4 | Prefill at 202,771 tokens |
|---|---:|---:|---:|---:|
| Control | 1,114,369 | 123.7 / 123.7 / 123.7 | 368 | 7,347 |
| HiSparse | 6,702,869 (GPU + host) | 103.8 / 110.0 / 115.1 | 357 | 7,304 |

- It boots on sm_86. Measured cost: −16% / −11% / −7% solo decode, −3% at 4 streams, prefill unchanged.
- **What this boot did not exercise:** the hot-buffer hit and miss counters and the host-to-device byte counter stayed at zero, so no request read KV back from host memory. Filling past the GPU pool, recall in that regime and the combination with MTP are untested. HiSparse refuses pipeline parallelism in this vLLM, so it is two cards only.

## Quantized MTP head

The hybrid with the routed experts of its MTP (draft) layer rounded by RTN, W8 per output channel or W4 group-32 symmetric; the rest of the MTP layer stays in BF16. On disk the MTP experts go from 1.500 to 0.752 GiB (W8) or 0.422 GiB (W4g32), with a relative reconstruction error of 0.8% to 1.3% (W8) and about 10% to 11% (W4g32). The `quantization_config` gets a new group for the MTP experts, and the two ignore patterns that covered them are narrowed so that only those modules leave the ignore list. MTP=2, patched FP8 KV, one boot per arm:

| MTP experts | Two cards: KV pool | Weights per card (GiB) | Acceptance | Four cards: KV pool | Weights per card, stage 0 / 1 (GiB) | Acceptance |
|---|---:|---:|---:|---:|---:|---:|
| BF16 (original) | 744,408 | 15.21 | 55.3% | 3,691,904 | 7.30 / 8.52 | 55.7% |
| W8 | 804,441 (+8.1%) | 14.84 | 55.1% | 3,802,390 (+3.0%) | 7.30 / 8.14 | 55.8% |
| W4g32 | 828,455 (+11.3%) | 14.67 | 55.2% | 3,848,253 (+4.2%) | 7.30 / 7.98 | 55.5% |

Data: [`results/mtp-head-quantized.json`](results/mtp-head-quantized.json).

- Both variants load and run on this vLLM pin, with the same acceptance and 2.10 to 2.12 tokens per step. Solo, batched, prefill and prefix reuse stayed within one-boot noise.
- With the W4g32 head the hybrid holds 3,848,253 tokens on four cards, against 3,185,336 for the official FP8 with its BF16 head (+21%); no quantized-head variant of the official FP8 exists, so that figure mixes a checkpoint change with a head change.
- MTP with a 1M context on two cards still does not boot with the W4g32 head: 5.23 GiB of KV available against 6.46 needed; vLLM estimated the maximum length at 839,936 (752,896 with the BF16 head). Utilization 0.97 with this head on four cards was tried later and crashes on prefill, see [Third pass](#third-pass-2026-12-07-evening).
- Not new as an idea: the `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` checkpoint used by [tonyd2wild's recipe](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090) already stores its MTP experts at INT4 g32 in the same tensor layout (I compared names, dtypes and shapes), on another vLLM build; tonyd2wild reports 77% to 89% acceptance at MTP=1. What is measured here is the pool gain on this pin and that acceptance does not move.
- No variant of the official FP8 with a lighter MTP head was built.

## Community stacks run on this box

Neither stack is paired with the rest of this README: different engine builds and checkpoints, and for the first one a different measurement client. Data: [`results/community-stacks-on-this-box.json`](results/community-stacks-on-this-box.json).

**[lulakien/qwen4-35b-a3b-2x3090](https://github.com/lulakien/qwen4-35b-a3b-2x3090)** at commit `40e5cb2`: his container (vLLM build `f247de72`), the W4A16 RTN checkpoint his recipe serves (INT4 g32 routed experts), his bench suite, on GPU 2 + GPU 3, TP2, 262,144-token context, utilization 0.94, one boot per arm. The `agent` profile uses [RadixArk's DFlash2 drafter](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) (k=7).

| Metric | Stock, MTP=1, first / last boot | `general` (MTP=2 + overlays) | `general` without `hostar_ce`, `hostll`, `pov` | `agent` (DFlash2 + overlays) |
|---|---:|---:|---:|---:|
| 1 stream, prose, greedy / sampled (tok/s) | 174.9 / 168.8; 170.2 / 165.1 | 237.0 / 261.0 | 234.8 / 236.2 | 251.2 / 229.4 |
| 1 stream, code, greedy / sampled | 190.1 / 189.1; 191.1 / 187.6 | 366.3 / 342.7 | 305.8 / 303.1 | 498.4 / 486.2 |
| 4 streams, prose / code (total) | 451 / 535; 479 / 507 | 566 / 718 | 540 / 704 | 478 / 851 |
| Cold prefill at 64K (tok/s) | last boot: 5,580 | 7,079 | 7,051 | 7,278 |
| Needles at 16K / 64K / 128K | last boot: 3 / 3 / 3 | 3 / 3 / 3 | 3 / 3 / 3 | 3 / 3 / 3 |
| Mean NLL, 6 texts (885 tokens) | last boot: 0.9846 | 0.9811 | 0.9811 | 0.9779 |
| KV pool (tokens) | 648,247 | 618,339 | 592,325 | 569,550 |

- **The overlays pay off on this box, without P2P:** `general` gave +37% on prose and +92% on code (one stream, greedy) over the mean of the two stock boots, +22% / +38% at 4 streams and +27% cold prefill, for 4.6% less pool. The stock control drifted by up to 6% between the first and the last boot.
- **The host-memory all-reduce helps here:** `general` against the same overlays without `hostar_ce` / `hostll` / `pov` is +20% on single-stream code and +15% to +37% on warm-turn decode, and its greedy reference outputs were identical (8 of 8 prompts), as the author states.
- **DFlash2:** 498 tok/s on code (2.6× the stock control), but −12% on sampled prose and −15% on 4-stream prose against `general`, for 7.9% less pool.
- **Against his published numbers** (his box: two 3090s on PCIe 4.0 x8 / x8, no NVLink, no P2P, 280 W cap; this box: PCIe Gen3, 230 / 250 W limits on these two cards): stock 180 / 203 published against 175 / 190 here; `general` 303 / 382 against 237 / 366; `agent` 256 / 546 against 251 / 498 (prose / code, one stream, greedy). Cold prefill at 64K: 7,278 / 10,690 published (stock / `general`) against 5,580 / 7,079 here.
- **One crash:** in the first stock boot the engine died at the agent-stream step with `Cuda failure 'an illegal memory access was encountered'` on GPU 3, inside the layer MLP; the remaining steps of that boot failed for lack of a server. It did not recur in the four later boots. Cause not investigated.
- For reference only, not a pair (other client, prompts and checkpoint): this vLLM pin with the hybrid on two cards and MTP=2 did 183 / 215 / 210 tok/s solo and 461 at 4 streams in the MTP table above.

**halt95's Merlin**, a vLLM fork with its own kernels and launcher, tag `merlin-v3.0.2.4`, with the [halt95/Qwen4-35B-A3B-W4A16-Merlin](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin) checkpoint (revision `837652da19ca`), on four cards. Merlin's README says its tested Qwen4 rows need P2P; this box ran the untested no-P2P row `fn-qwen4-35b-quad-3090-nop2p`: TP2×PP2 + expert parallel, FP8 (e4m3) KV, MTP K=3, 8 sequences, 1M context. Same runner and probes as the repeated matrix; two boots, plus one with `--kv-ram-cache 48g`.

| | Merlin, halt95's W4A16, MTP=3 (two boots) | This vLLM pin, official FP8, MTP=2 (three boots) | This vLLM pin, hybrid, MTP=2 (three boots) |
|---|---:|---:|---:|
| KV pool (tokens) | 4,602,528 | 3,185,336 | 3,691,904 |
| Weights per card (GiB) | 5.74 / 6.10 | 9.71 / 10.23 | 7.30 / 8.52 |
| Solo prose / code / reasoning (tok/s) | 151.3 / 178.3 / 179.8 | 175.8 / 203.4 / 195.9 | 180.5 / 208.2 / 205.3 |
| c=4 / c=8 | 374 / 505 | 439 / 707 | 444 / 724 |
| Prefill at 202,771 tokens | 8,968 | 10,702 | 10,906 |
| MTP acceptance / tokens per step | 40.1% / 2.20 | 55.2% / 2.11 | 55.1% / 2.10 |

- **Qwen4 runs on Merlin on four cards without P2P**, with a 4,602,528-token pool: 25% to 44% more than this vLLM pin with MTP=2. Its profile also differs in other ways (expert parallel, a 1,056-token batch budget, a fixed KV byte budget).
- **It is slower here:** 8% to 16% on one stream, 15% to 30% with concurrent requests, 16% to 18% on long prefill. Its MTP=3 accepts 40%, like MTP=3 on vLLM (39%), and MTP=3 was the worst setting on vLLM.
- **The KV RAM cache booted** (four pinned arenas, 10.66 GiB on ranks 0-1 and 12.00 GiB on ranks 2-3), but with one boot and no probe that forces eviction its effect is not measured: concurrency moved both ways (c=4 374 → 306, c=8 505 → 615).
- Its recall on our stepped test (12, 11, 5, 2 of 12) is in the long-context section: the same drop as vLLM.

## Task batteries: hybrid against official FP8

Identical flags on both sides: four cards, TP2×PP2, patched FP8 KV, MTP=2, utilization 0.95, 16 sequences, 1M context (pools 3,691,904 and 3,185,336). One server per side; every series ran once per side with the same prompts, salts and seeds; nothing was shortened or repeated.

| Series | Hybrid | Official FP8 |
|---|---:|---:|
| Vision smoke test (describe two shapes and a caption, 3 runs) | 3 of 3 | 3 of 3 |
| Reasoning: 21 verifiable arithmetic and logic tasks in Portuguese × 3 samples | 60 of 63 | 60 of 63 |
| Exact copy of a block of records, 8K to 34K-token prompts | 10 of 10 | 10 of 10 |
| Needle, 30K to 150K-token prompts | 10 of 10 | 10 of 10 |
| Record retrieval, 84K tokens × 12 sessions | 12 of 12 | 12 of 12 |
| Record retrieval, 137K × 10 | 7 of 10 | 8 of 10 |
| Record retrieval, 171K × 12 | 9 of 12 | 10 of 12 |
| Record retrieval, 219K × 12 | 12 of 12 | 12 of 12 |
| 8 documents of 88K tokens × 30 questions, 6 at a time | 236 of 240 | 237 of 240 |
| Seven generation tasks (a Python module, a JS module, SQL, four single-page HTML apps), automatic checks | 103 of 103 | 99 of 103 |

Reasoning: temperature 1.0, top-p 0.95, top-k 20, thinking at the server default. Retrieval: greedy, thinking off. Generation tasks: `reasoning_effort=high`, temperature 1.0, one generation per task, checked by scripts and a headless browser. Data: [`results/task-batteries.json`](results/task-batteries.json).

- **Reasoning:** each side missed 3 samples, on different tasks (the hybrid on three tasks the FP8 got 3 of 3, and the reverse). Median reasoning length was the same (491 and 490 tokens); the FP8's mean was longer (2,147 against 1,296). Two of the hybrid's answers count only under the lenient grader.
- **Retrieval:** 3 of 286 items in favour of the official FP8 (one session at 137K, one at 171K, one question in the 88K series). Where both sides missed the same session they gave the same wrong answer (81572 for 73653, 37589 for 45508, 60020 for 60012), which points to a distractor in the test.
- **Generation:** the official FP8's landing page had a JavaScript error on load, and the three other failed checks follow from it. With one sample at temperature 1.0, one broken page does not measure a difference between checkpoints.
- **Reading:** the ~1 point of top-1 that the KL puts between the two is real as fidelity to BF16, and it does not show as task loss in these batteries. They are small and ran once; they would not catch a small difference.

## Third pass (2026-12-07, evening)

Four things measured after the profile above went into daily use: hybrid checkpoint, W4g32 MTP head, MTP=2, patched FP8 KV, four cards TP2×PP2, 1M context. One boot per arm throughout.

### Utilization 0.97 crashes the hybrid on prefill

Served at `--gpu-memory-utilization 0.97` (pool 3,985,839), the engine died three times with `torch.OutOfMemoryError` on both workers of the second pipeline stage, the one that holds the MTP layer. The trigger was a cold prompt of about 8.2K tokens (two full 4,096-token chunks); it reproduced as the first request of a fresh boot, with and without `temperature 0`.

| | 0.97 | 0.95 |
|---|---|---|
| KV pool (tokens) | 3,985,839 | 3,846,168 (−3.5%) |
| Cold ~8.2K-token prompt | engine dead, 3 of 3 | passes, 3 of 3 |
| Second-stage cards after boot / after three such prefills | 23,616 MiB / crash | 23,136 / 24,042 of 24,564 MiB |

Data: [`results/utilization-097-prefill-oom.json`](results/utilization-097-prefill-oom.json).

- The failing allocation is 62 MiB in `hyperconnection.py:239` (`gate = self.input_mix_weight_up(lowrank)`), with 0 to 60 MiB free at each retry and 269 MiB reserved but unallocated by PyTorch. Prefill takes about 900 MiB above the post-boot footprint on those cards, so at 0.97 a request passes or dies on tens of MiB. Larger prompts (32K, 43.6K) had passed on earlier boots of the same configuration.
- This corrects the flag-lever reading above. "0.97 boots and a 1.03M-token prompt fits" was one boot of the official FP8, which has a different allocation order.
- On sm_86 the hyper-connection mix takes the generic path: the fused kernels in that file are selected only for sm_100 and sm_90. Enabling the Triton kernel on sm_86, `expandable_segments` in the allocator, and 0.96 were not tried.
- After the change to 0.95 the server went through the speed profile below, 8 concurrent generations and the task batteries without a crash.

### The deployed profile, through a proxy

Same checkpoint and flags at utilization 0.95, measured through an OpenAI-compatible proxy in front of vLLM. Thinking off, temperature 0. TTFT is the proxy's time to the first upstream token.

| Prompt (tokens) | Cold prefill (tok/s) | Cold TTFT (s) | Same prefix, new question: TTFT (s) | Decode on top of it (tok/s) |
|---:|---:|---:|---:|---:|
| 8,240 | 8,720 | 0.94 | 0.276 | 163.0 |
| 32,753 | 10,860 | 3.02 | 0.219 | 164.6 |
| 130,764 | 11,138 | 11.74 | 0.214 | 144.7 |
| 261,423 | 10,793 | 24.22 | 0.239 | 147.5 |

Short prompts: 156.7 tok/s on prose (152.0 to 157.8, three runs of 1,500 tokens) and 225.2 on code (221.9 to 227.4). Four concurrent prose generations: 429 tok/s in total; eight: 678.

A second run of the task batteries on this profile, with the same scripts, prompts, salts and seeds as [Task batteries](#task-batteries-hybrid-against-official-fp8):

| Series | First run (hybrid, BF16 MTP head, direct) | This run (W4g32 MTP head, through the proxy) |
|---|---|---|
| Reasoning, 63 samples | 60 | 59 |
| Long copies / needles | 10 / 10 | 10 / 10 |
| `retr` 84K × 12 | 12 | 12 |
| `retr2` 137K × 10 | 7 | 9 |
| `retr4` 171K × 12 | 9 | 9 |
| `retr5` 219K × 12 | 12 | 11 |
| `retrq` 8 documents × 30 questions | 236 of 240 | 235 of 240 |
| Seven generation tasks, 103 checks | 103 | 99 (the 4 lost checks are in one task) |

Data: [`results/deployed-profile-20261207.json`](results/deployed-profile-20261207.json).

- The two runs differ in more than the MTP head: the proxy asks for the highest reasoning effort when a request does not choose one, and the first run went straight to vLLM, which defaults to `high`. Read the table as the spread of one-sample batteries between two runs of the same target model, not as a head comparison.

### Linear-attention state in FP32

**Correction (2026-12-08).** The first version of this section said vLLM keeps the recurrent state in BF16 by default. It does not: the checkpoint's `config.json` carries `mamba_ssm_dtype: float32`, and vLLM applies it when `mamba_ssm_cache_dtype` is `auto`, so **the recurrent (SSM) state is FP32 in every run of this repository**. What `mamba_cache_dtype=float32` changed here is the short-convolution state only. In the table, "default state" means convolution state BF16 and SSM state FP32; "FP32 state" means both in FP32.

Thirty of the forty layers are Gated DeltaNet layers with a per-sequence state. A third-party engine reports worse perplexity with a half-precision state in its own code, so I measured the state dtype with the KL harness: one lot of two 32,768-token held-out sequences, teacher = BF16 with both states in FP32, both hybrid runs in the same window.

| Run | Teacher | Mean KL | Top-1 agreement | NLL |
|---|---|---:|---:|---:|
| BF16 repeated, default state (2026-12-06) | BF16, default state | 0.0749 | 93.23% | 2.21627 |
| BF16 repeated, FP32 state | BF16, FP32 state | 0.0807 | 93.01% | 2.21875 |
| Hybrid, default state | BF16, FP32 state | 0.1322 | 90.38% | 2.21159 |
| Hybrid, FP32 state | BF16, FP32 state | 0.1328 | 90.51% | 2.21231 |

Data: [`results/gdn-state-fp32.json`](results/gdn-state-fp32.json).

- No measurable gain from the FP32 convolution state. On the hybrid the two settings differ by 0.0007 in NLL, a tenth of the spread between two identical runs (0.006 to 0.007 here). The run-to-run divergence of the BF16 model against itself does not shrink either, so it does not come from the precision of the convolution state.
- Limits: one lot of two sequences; the cross run on the unquantized model (default state against the FP32-state teacher) was stopped for slowness, so that comparison spans two days.

### The official "1207" MTP weights

On 2026-12-07 Qwen replaced the MTP weights of the BF16 checkpoint (commit [`e45bb952`](https://huggingface.co/Qwen/Qwen4-35B-A3B/commit/e45bb9529f2e6c3f4c2c91984926a3e1619f296d)). Comparing each tensor of shards 31 to 33 by sha256 against revision `849378c8`: **the 31 `mtp.*` tensors changed and the other 1,207 tensors in those shards are identical**, so the rest of a quant made from the older revision stands. I replaced the 31 tensors in the hybrid and rounded the MTP routed experts to W4g32 again (same 0.4219 GiB, same `quantization_config`).

| | Old, 2 draft tokens | New, 2 | Old, 3 | New, 3 |
|---|---:|---:|---:|---:|
| Solo decode, prose (tok/s; median of 3) | 156.9 | 161.8 | 141.8 | 149.5 |
| Solo decode, code | 226.9 | 236.2 | 223.3 | **273.5** |
| Decode on top of 32.7K tokens (one sample) | 173.0 | 163.6 | 147.2 | 167.7 |
| 4 concurrent prose generations (total) | 440.2 | 440.2 | 373.5 | 393.8 |
| 8 concurrent prose generations (total) | 684.1 | 685.6 | 587.4 | 611.2 |
| Draft tokens accepted | 47.9% | 48.8% | 33.6% | 38.1% |
| KV pool (tokens) | 3,846,168 | 3,848,253 | 3,797,210 | 3,797,210 |

Data: [`results/mtp-1207-ab.json`](results/mtp-1207-ab.json).

- With 2 draft tokens the new weights give +3% on prose and +4% on code, at the edge of what one boot per arm resolves, and nothing with concurrent requests.
- With 3 draft tokens they give +22% on code over the old weights with 3, and +20.5% over the old weights with 2. Prose and concurrent throughput with 3 drafts stay about 10% below 2 drafts, and the pool is 1.3% smaller.
- That matches what other engines reported the same day: a gain on code and math, little on prose.
- Two texts, thinking off, one boot per arm. Agent traffic was not measured. Output on this server is not bit-reproducible even between two runs of the same arm, so equal text between the two heads is not a usable check; vLLM accepts a draft token only when it matches the target model's choice at that step.

## Fourth pass (2026-12-08): flag levers on the deployed profile

The deployed profile is the one of the third pass with the 1207 MTP weights: hybrid checkpoint, W4g32 MTP head, 2 draft tokens, patched FP8 KV, four cards TP2×PP2, utilization 0.95, 1M context. One boot per arm; the control was booted three times (start, middle, end of the window). The measurement changed from the earlier passes: at least 8,000 generated tokens per text, the rate read from the server's token counter in steady state, and the step time and tokens per step taken from the speculative-decoding counters.

| Arm | Prose (tok/s) | Code (tok/s) | 4 streams | 8 streams | 16 streams | Cold prefill, 261K (tok/s) | KV pool |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Control**, median of 3 boots (min–max) | 161.8 (158.1–162.2) | 239.8 (237.8–240.5) | 453.7 (445–459) | 743.6 (702–760) | 1,014 (1,006–1,015) | 10,706 (9,532–10,801) | 3,846,168 |
| `draft_lm_head_quantization: "nvfp4"` | 170.0 (+5.1%) | 256.1 (+6.8%) | 492.5 (+8.6%) | 726.0 (−2.4%) | 1,082 (+6.7%) | 10,680 | 3,800,306 (−1.2%) |
| `--max-num-batched-tokens 2304` | 158.2 (−2.2%) | 240.5 (+0.3%) | 449.6 (−0.9%) | 704.5 (−5.3%) | 1,057 (+4.2%) | 10,721 | 3,942,062 (+2.5%) |
| the same at utilization 0.97 | engine dead on the first cold ~8.2K-token prompt | | | | | | 4,081,733 |
| `--max-cudagraph-capture-size 16` | 159.4 (−1.5%) | 235.0 (−2.0%) | 437.6 (−3.6%) | **166.3 (−78%)** | **312.9 (−69%)** | 10,624 | 3,944,146 (+2.5%) |
| draft tokens by batch size: 3 / 2 / 1 | 154.6 (−4.4%) | **271.5 (+13.2%)** | 427.3 (−5.8%) | 767.6 (+3.2%) | 1,082 (+6.7%) | 10,745 | 3,807,551 (−1.0%) |
| FP8 indexer tile `128,4` (variable of the FP8-KV patch) | 159.5 (−1.4%) | 239.8 (0.0%) | 449.1 (−1.0%) | 769.3 (+3.4%) | 1,004 (−1.0%) | 10,604 (−1.0%) | 3,846,168 |

Data: [`results/flag-levers-20261208.json`](results/flag-levers-20261208.json).

- **The 4-bit draft head is a measured gain.** The draft uses an NVFP4 copy of the vocabulary head (Marlin W4A16 on sm_86; the log shows the copy on both workers of the last stage) and the target keeps verifying with its BF16 head. The step gets 5% to 8% shorter (10.77 / 11.10 ms against 11.6 / 11.9 for prose / code) at the same acceptance (0.585 / 0.271 per draft position on prose, 0.955 / 0.887 on code).
- **A 2,304-token prefill batch gives 2.5% of pool for free in speed.** With the linear-attention state and prefix caching on, the scheduler already cuts intermediate prefill chunks at the 2,176-token cache block; 4,096 only sizes buffers. With 2,304 the cold ~8.2K-token prompt passed 3 of 3 as the first requests of the boot, a 2048×2048 image (4,147 prompt tokens, larger than the batch) was read correctly, and a 1,020,896-token prompt prefilled at 8,965 tok/s.
- **It does not rescue utilization 0.97:** the engine still dies with out-of-memory on the first ~8.2K-token prompt.
- **A capture size of 16 is a trap.** The pool rises 2.5% and one stream looks fine, but with 8 and 16 concurrent requests throughput drops to a fifth. A single-stream check would have approved it.
- **Draft tokens by batch size (3 with one request, 2 with 2 to 4, 1 above) depends on the traffic:** +13% on code and −4% on prose with one request, −6% with 4, +7% with 16, for 1% of the pool. On prose the third draft position is accepted in 14% of the steps; on code, in 82%.
- **The indexer tile does nothing** for prefill here.
- **Noise:** over the three control boots the spread is 2.5% on prose, 1.1% on code, 0.9% at 16 streams, 3% at 4 streams and 8% at 8 streams. The 8-stream column resolves nothing below that.
- **Not checked yet:** that the quantized draft head and the smaller prefill batch leave every output token unchanged. vLLM accepts a draft token only when it matches the target's choice, but this server is not bit-reproducible between runs, so the check needs a deterministic mode. The two flags together were not measured in this window either.
- Card index 2 sits on its 230 W cap during the 261K prefill in every arm (52% to 73% of the samples in the controls, clock down about 4%); the other three stay under their caps.

## What these numbers do not show

- **That the hybrid is as faithful as the official FP8.** It is about one point of top-1 behind at every length, with paired intervals that exclude zero at 512 and 4K. The two tie on the task batteries, but those are small.
- **Task quality in general.** No standard benchmark was run. The batteries here are smoke-sized (63 reasoning samples, 286 retrieval items, seven generation tasks with one sample each), and the quantized servers do not repeat their own output even at temperature 0, so one-item differences mean nothing.
- **Tool calls.** The clean held-out set has no agent or tool-call conversations (all 68 candidates overlapped the calibration data and were dropped), and no gate or battery in this round sent tool calls to these checkpoints. Only lulakien's suite, on his own stack, checked tool-call output.
- **The size of the differences at 32K.** Two BF16 runs already differ by 0.007 to 0.250 mean KL per 32K sequence; the order of the candidates is stable, the gaps are not measured.
- **Why look-alike-line recall drops above ~256K**, or whether BF16 would do better there (it was not measured at those lengths).
- **That these 14 layers are the right ones.** They are the top 14 by a local proxy: the relative error of each layer's expert output at 4 bits minus the same at 8 bits, with RTN and full-precision inputs ([`results/phase0-layer-sensitivity.json`](results/phase0-layer-sensitivity.json)). The same-allocation RTN checkpoint splits the gain between tuning and allocation, but no other allocation was compared end to end. The count of 14 was sized so that two cards pass 1,048,576 KV tokens with FP8 KV.
- **Which layers the tuning helps.** The KL above measures the end-to-end gain over RTN with the same allocation. In the real 40-layer run the training-loss gain over RTN was 41% to 46% in layers 1 and 2, 8% to 14% in layers 6 to 11, and 0.4% to 4.2% (median 1.3%) in layers 19 to 39 ([`results/autoround-layer-gain.csv`](results/autoround-layer-gain.csv)). Deep layers inherit most of their error from the layers before them.
- **The quantizer is exact SignRound.** Its analytic gradient treats a weight rounded exactly to a clamp bound as clipped. Autograd, and so reference AutoRound, passes gradient there. The checkpoint was built with that step; the effect on quality is not measured.
- **The cause of the non-repeatable output.** BF16 repeats on the gate prompts and the quantized checkpoints do not; BF16 itself does not repeat at 4K and 32K in the KL harness. Neither is isolated.
- **HiSparse under load.** The 6.7M-token pool was booted, not filled.
- **Speed differences under about 5%.** The flag levers, the quantized MTP head, HiSparse, the community stacks and the task batteries are one boot per arm; the c=4 column of the repeated matrix moves by up to 13% between boots.
- **What the community overlays would give on this repository's vLLM pin.** They ran on their author's build, with his checkpoint and client.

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

Evidence since the first version: with three boots per arm on four cards, stock FP8 KV is 4.8% to 6.2% slower on one stream than the patched path, and the patched path ties BF16 KV (−1.4% to 0.0%); its KL against BF16 is indistinguishable from BF16 KV and from the stock path at 512, 4K and 32K; recall from 128K to ~1M is the same with BF16 KV, stock and patched FP8 KV; the widened gate ran with the patch and MTP=2. The patched runs' logs carry `Unknown vLLM environment variable detected: VLLM_QWEN4_SM86_FUSED_FP8_KV`, which shows the variable reached the process (not that the path ran); the stock runs' logs do not.

Limits: the byte packing was checked on the card against all 65,536 BF16 bit patterns, but that test is not in this repository yet; it has not been submitted upstream.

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

Figures other people published for the same class of hardware, as their repositories and model cards stood on 2026-12-05. Checkpoints, vLLM builds, links, prompts and request lengths all differ, so none of this is a paired comparison. Where a stack was run on this box, the "This box" column says so.

| Metric | This box | Others |
|---|---|---|
| Decode, 1 stream, no MTP, 2×3090 | 123.7 tok/s (BF16 KV) | 113.1 without P2P, 118.6 with NVLink ([tonyd2wild](https://github.com/tonyd2wild/Qwen4-35B-A3B-RTX3090)); 132.4 with NVLink ([bowmanslayer](https://huggingface.co/bowmanslayer/Qwen4-35B-A3B-W4A16)); ~125 ([Avesed](https://huggingface.co/Avesed/Qwen4-35B-A3B-INT4-W4A16)); 141 to 143 ([MKRWW](https://huggingface.co/MKRWW/Qwen4-35B-A3B-int4-AutoRound), 4-bit everywhere) |
| Decode, 1 stream, MTP, 2×3090 | 184.8 / 217.0 (MTP=2) | MTP=1: 151.1 without P2P, 172.5 with NVLink (tonyd2wild), 180 / 203 ([lulakien](https://github.com/lulakien/qwen4-35b-a3b-2x3090), stock); MTP=2: 222.4 / 230.0 (bowmanslayer, NVLink), ~180 (Avesed) |
| Same, with engine overlays | lulakien's stack run here: 237 / 366 (`general`), 251 / 498 (`agent`) | 303 / 382 and 256 / 546 (lulakien: host-memory all-reduce, int8 dense layers, fused kernels, text only) |
| 4 streams, no MTP, 2×3090 | 321 (4 × 144 tokens) | 330 without P2P, 388 with NVLink (tonyd2wild, 4 × 512 tokens); 410 (MKRWW) |
| 16 streams, no MTP, 2×3090 | 954 | 1,040 (MKRWW) |
| Cold prefill, 2×3090 | 7,826 to 8,024 tok/s | 7,278 at 64K stock, 10,690 with overlays (lulakien) |
| Decode cost of FP8 KV, stock | −6.4% (2 cards), −6.1% (4 cards), one boot; −4.8% to −6.2% (4 cards, three boots) | about −6% (bowmanslayer, 222.4 → 209.8); about −8% (tonyd2wild, 163.8 → 151.1) |
| KV pool, 2×3090, FP8 KV | 1.11M (14 layers at 8 bit, vision on); official FP8 279,620 at a 65,536 context | 684K (tonyd2wild); 1.28M (lulakien, 4 bit, text only); 1.56M ([halt95](https://huggingface.co/halt95/Qwen4-35B-A3B-W4A16-Merlin), Merlin fork, 4 bit) |
| KV pool, 4×3090 TP2×PP2, FP8 KV | hybrid 4.86M, or 3.69M with MTP=2; official FP8 3.99M, or 3.19M with MTP=2; Merlin run here without P2P: 4.60M | 4.60M (halt95, Merlin fork, MTP on; its tested rows need P2P) |
| Decode, 1 stream, MTP, 4×3090 | 176 to 209 (MTP=2, three-boot means); Merlin run here: 151 to 180 (MTP=3) | 192.6 (halt95, one run) |
| Longest prompt exercised | 1,029,839 tokens (four cards); 959,668 (two cards) | 1.04M-token needle, 3/3 (lulakien, 2×3090); 1M-token needle (halt95, two and four cards) |
| Table on disk vs RAM | disk −5% to −8% decode | disk −1% to −4% decode, −7% to −9% prefill (lulakien) |
| KL of the official FP8 vs BF16 | 0.095 / 91.7% top-1 at 48×512, 0.139 / 91.3% at 8×4096 (TP2, clean held-out set); first pass in TP4: 0.110 / 90.3% and 0.203 / 88.7% | 0.041 / 93.3% at 48×512; 0.068 / 91.8% at 4×4096 ([Beling86](https://huggingface.co/Beling86/Qwen4-35B-A3B-W8A8-INT8), one sm_80 card) |
| SignRound vs RTN | same 14×W8 + 26×W4 allocation: KL 0.112 vs 0.138, top-1 90.7% vs 89.4% at 48×512 | uniform 4-bit g32: KL 0.2006 vs 0.2085, top-1 89.14% vs 88.70% ([abdulaziz-almalki](https://huggingface.co/abdulaziz-almalki/Qwen4-35B-A3B-INT4-W4A16-AutoRound)) |

What stands out:

- **Speed and pool sizes agree with other stock-vLLM reports** on cards without P2P. The fastest published two-card numbers come from engine overlays; run on this box, those overlays reached 78% to 98% of their author's single-stream figures, on a slower PCIe generation and lower power limits.
- **My KL for the official FP8 is still 2.3× what Beling86 measured** with the same 512-token slice shape (0.095 against 0.041). TP4 and TP2 give the same KL here, so the topology is not the reason. The texts and harnesses differ; do not compare my absolute KL values with anyone else's.
- **1M-token prompts now run here too.** lulakien's 1M needle, like tonyd2wild's test, plants three labelled codes that stand out from the haystack, and that kind of needle is found here up to 900,868 tokens. A needle that looks like its neighbours is not. I have not checked what halt95's needle looks like.
- **As far as I found, new here:** TP4 on four 3090s with stock vLLM, a mixed 3090 + 3090 Ti set, PCIe Gen3 without P2P, a BF16-vs-BF16 noise floor at 4K and 32K, and the FP8-KV patch.

## Next

Done since the first version: the RTN checkpoint with the same allocation, the official FP8 through the speed matrix, the KL in a serving topology on a clean held-out set, repeated boots for the speed matrix, prompts up to the 1M boundary with recall from 128K to ~1M, and KL and a gate for the patched path.

1. Add the E4M3 byte-packing test to this repository and offer the patch upstream.
2. Port the sm_86 overlays from lulakien's stack to this vLLM pin, one overlay at a time, each with KL and the gate.
3. Vary the sparse indexer budget and run both recall tests, to see whether the loss of look-alike lines above ~256K moves; measure BF16 recall at the longest length that fits.
4. Fill HiSparse past the GPU pool, with recall and with MTP. It refuses pipeline parallelism, so four cards need a change in vLLM.
5. Repeat the quantized MTP head and the 1207 MTP weights with three boots, and build a lighter MTP head for the official FP8. Utilization 0.97 is closed as unsafe for the hybrid; try the Triton hyper-connection kernel on sm_86 and `expandable_segments` before reopening it.
6. Task batteries with several samples per item, and a held-out set that includes tool-call conversations (masking the parts that overlap the calibration data).
7. KL with more than four long sequences.

## Files

```
results/perf-summary-sanitized.json       first pass: the 13 speed runs
results/serving-matrix-repeated.json      repeated matrix: hybrid and official FP8, 4 and 2 cards, per-arm mean/min/max over boots
results/kl-summary-all-slices.json        first-pass KL, top-1 and ΔNLL per candidate, slice and domain
results/kl-heldout-v2.json                second-pass KL on the clean held-out set: per slice, domain and sequence, intervals, paired differences
results/kl-boot-memory.json               weights per card and KV pool of each checkpoint as loaded for the first-pass KL runs
results/gate-runs.json                    the four-prompt gate in every run it ran, and the prefix-cache block size per speed run
results/gate-extended.json                the widened gate: BF16, official FP8, hybrid, hybrid + patched FP8 KV + MTP=2
results/long-context-recall.json          recall from 128K to ~1M: every question by depth, both tests, and the Merlin run
results/flag-levers.json                  utilization, sequences, vision, CUDA graphs, 1M fill, prefill chunk, card order, MTP count, drafting, partition, HiSparse
results/mtp-head-quantized.json           the hybrid with W8 and W4g32 MTP experts: disk sizes, reconstruction error, serving
results/community-stacks-on-this-box.json lulakien's stack and Merlin as run on this box, with the authors' published figures
results/task-batteries.json               hybrid vs official FP8: reasoning, long copies and needles, retrieval, generation tasks
results/utilization-097-prefill-oom.json  third pass: the out-of-memory crash at utilization 0.97 and the same request at 0.95
results/deployed-profile-20261207.json    third pass: speed profile of the deployed configuration and a second run of the batteries
results/gdn-state-fp32.json               third pass: KL, top-1 and NLL with the convolution state in FP32 against BF16 (SSM state FP32 in both)
results/mtp-1207-ab.json                  third pass: the official 1207 MTP weights against the previous ones, 2 and 3 draft tokens
results/flag-levers-20261208.json         fourth pass: flag levers on the deployed profile, three control boots
results/phase0-layer-sensitivity.json     per-layer 4-bit vs 8-bit proxy error and expert hit counts
results/autoround-ablation-3-layers.json  iterations × learning rate on three layers, each in isolation
results/autoround-layer-gain.csv          per-layer loss, RTN vs tuned, in the real 40-layer run
recipe/recipe-c1-final.json               compressed-tensors recipe of the hybrid checkpoint
patches/sm86-fused-fp8-kv.patch           the opt-in FP8-KV patch against vLLM 937ab3837
```

The `phase0_evidence` and `ablation_evidence` paths inside the recipe are the two `results/` files above.

## Changelog

- **2026-12-08, later.** Fourth pass: flag levers on the deployed profile (4-bit draft head, 2,304-token prefill batch, capture size, draft tokens by batch size, indexer tile) against three control boots.
- **2026-12-08.** Correction to the third pass: the recurrent (SSM) state of the linear-attention layers is FP32 by default (`mamba_ssm_dtype` in the checkpoint's config), so the state comparison only varied the convolution state. Text, TL;DR and `results/gdn-state-fp32.json` fixed; the numbers are unchanged.
- **2026-12-07, evening.** Third pass: corrected the reading of `--gpu-memory-utilization 0.97` (it boots, but the hybrid with the W4g32 MTP head dies on prefill; 0.95 is what runs), added the speed profile and a second run of the batteries on the deployed configuration, the recurrent state in FP32 (no measurable change) and the official 1207 MTP weights with 2 and 3 draft tokens.
- **2026-12-07.** Added the measurements of 2026-12-06/07: the repeated serving matrix with the official FP8, KL on a clean held-out set in TP2 with an RTN checkpoint of the same allocation, the widened gate with BF16, prompts up to 1.03M tokens with two recall tests, flag levers, a quantized MTP head, HiSparse, two community stacks run on this box, and task batteries. Corrected in the text: the TP4 caveat on KL (TP2 gives the same values), the hybrid's 32K NLL deficit (did not repeat on clean text), the code-domain tie (does not hold on clean text), the non-repeatable output (BF16 repeats, the quantized checkpoints do not), the Thai answers with Chinese characters (BF16 has more of them), "no 1M-token prompt sent", "no task or recall test", "prefix reuse verified only with BF16 KV", "no KL for the patched path", and the Next list. Eight new evidence files. The first-pass tables are unchanged.
- **2026-12-06, later the same day.** Re-checked every claim against the raw files. Corrected the reading of run 06's missed needle (a refusal), of the zero prefix-cache hits in run 13 (prompt shorter than one cache block) and of the Thai answers with Chinese characters; added the memory and pool of the official FP8 as loaded for the KL runs, a boot-to-boot noise bound for the KL table, and two evidence files. No number in the tables changed.
- **2026-12-06.** First version.

## License

Apache-2.0. The patch modifies files from [vLLM](https://github.com/vllm-project/vllm), which is Apache-2.0. Community figures belong to their authors and are quoted with links.
