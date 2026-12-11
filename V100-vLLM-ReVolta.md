# Serving Qwen3.8-Flash-Next on Tesla V100 (SM70) with vLLM / ReVolta

## How to read this

This document describes how we serve Qwen3.8-Flash-Next, a hybrid MoE model, on four Tesla V100-SXM2-32GB GPUs (SM70, no BF16 or FP8 tensor cores) with the ReVolta vLLM fork. It covers the configuration we run, what we measured, and what we rejected. It is written for people who want to run the same model on V100 hardware and for our team. Unless a line says otherwise, throughput figures are medians of 3 runs, in output tokens per second. The c1, c8 and c16 labels are the concurrency levels of the benchmark runs. Each claim carries one of four tags:

- [measured]: taken from our own logs.
- [hypothesis, unverified]: a plausible mechanism that we have not profiled.
- [published]: cited from a model card or vLLM issue, not reproduced here.
- [unverified]: no log kept, not re-measured.

## TL;DR

- **What we run:** ReVolta 0.2.1 (vLLM fork, SM70), NVFP4 target weights, MTP draft `mtp-fp8`, 5 speculative tokens, TP4 + DCP2 on one node.
- **Engine:** ReVolta 0.2.1 is the engine we use. 1Cat-vLLM 1.6.0 was slower and hit a cuBLAS crash. llama.cpp was rejected.
- **Weights:** NVFP4 target (routed experts NVFP4 W4A4, the rest BF16). The SM70 MoE path runs W4A16 dequant (TurboMind). AWQ g32 collapses at c16.
- **Speculative decoding:** MTP draft, `num_speculative_tokens` 5, per-batch `[[1,3,5],[4,8,3],[9,16,3]]`, async scheduling ON.
- **DFlash2 verdict (applies to this setup):** MTP5 wins over DFlash2. [measured, n=3] k=2/4/7 are all slower than MTP5 at every point tested (synthetic c1: best DFlash k=7 103 vs MTP5 139 tok/s). Stay on MTP5. k=3 is n=1; reps 2–3 not run; more reps cannot change the verdict (3.3).
- **Limits:** `max-num-seqs` 16 (keep it; 32 collapses at c32), `max-model-len` 98304, KV `auto` (resolves to int8, not fp8). Startup ~560 s (compile mode 3, FULL_AND_PIECEWISE).
- **Headline results:** medians of 3 runs, base config. Synth 1024/512 c1/c8/c16 = 139/422/526 tok/s. Translation c1/c8/c16 = 117/297/396 tok/s (thinking OFF, temp 0.6). Translation invalid scenes 22/162 (14%). No tested variant beats base beyond noise (section 7).
- **Copy:** the master serve command below, the MTP5 choice, and the `max-num-seqs` 16 limit. **Do not copy blindly:** the AWQ g32 target, `max-num-seqs` 32, and DFlash2 for this setup.
- **Main caveat:** every number applies only to this exact hardware, engine, model and workload. Re-measure before reusing any conclusion (see Scope and transferability).
- **Methodology v2 (sections 7 and 8.0):** translation speedup vs no-spec at c1: MTP5 2.30x, DFlash k=7 1.27x (c8: 1.77x / 1.10x). One bench run per config. Lossless at temp 0 not proven: exact-match MTP5 14/40 and 24/80, batch-size control (no-spec c1 vs c8) 19/40 and 29/80, no logprobs kept.
- **Workload scope:** synthetic and translation rows are different prompts. All translation numbers use thinking OFF, temp 0.6. Thinking ON needs `max-model-len` > prompt + `max_tokens` (4.2).

## Master serve command

The command below is the base configuration. The flags that matter most:

- `--dtype half`: V100 has no BF16 support, so activations run in FP16.
- `--tensor-parallel-size 4 --decode-context-parallel-size 2`: TP4 with DCP2 across the four V100s on one node.
- `--max-num-seqs 16`: kept at 16. The source comment says 32 is identical at c<=16 but collapses at c32.
- `--kv-cache-dtype auto`: resolves to int8 on this stack, not fp8.
- `--speculative-config`: MTP draft with 5 speculative tokens. `num_speculative_tokens_per_batch_size` overrides the count per batch size, as listed in the config.

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTORCH_ALLOC_CONF=expandable_segments:True
export NCCL_GRAPH_REGISTER=0 VLLM_SM70_AWQ_MOE_INT4_ZERO=1 VLLM_PLE_OFFLOAD_READY_TIMEOUT=1200
export LD_LIBRARY_PATH="$VENV/lib/python3.X/site-packages/nvidia/cublas/lib"   # X = venv minor, see 6.1
export TILELANG_CACHE_DIR="$QW/cache/tilelang" VLLM_CACHE_ROOT="$QW/cache/vllm"

# $TARGET = NVFP4 target view (512K YaRN view, see 2.3)
# $DRAFT  = MTP draft view with model.safetensors + model-kvscales-mtp.safetensors (see 2.4)
SPEC='{"method": "mtp", "model": "'"$DRAFT"'", "quantization": "modelopt_mixed", "num_speculative_tokens": 5, "num_speculative_tokens_per_batch_size": [[1,3,5],[4,8,3],[9,16,3]], "draft_sample_method": "greedy", "attention_backend": "FLASH_ATTN_V100"}'
OFFLOAD='{"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": {"spec_name": "TieringOffloadingSpec", "cpu_bytes_to_use": 51539607552, "eviction_policy": "lru", "secondary_tiers": [], "demote_superseded_states": true, "mamba_state_slots_reference_tokens": 65536}}'

# max-num-seqs: keep 16 (section 7). 32 = identical at c<=16, collapses at c32.
vllm serve "$TARGET" \
  --served-model-name Qwen3.8-Flash-Next-NVFP4 --host 127.0.0.1 --port 8097 \
  --dtype half --tensor-parallel-size 4 --decode-context-parallel-size 2 \
  --gpu-memory-utilization 0.956 --max-model-len 98304 --max-num-seqs 16 \
  --max-num-batched-tokens 8192 --enable-chunked-prefill --enable-prefix-caching \
  --prefix-cache-retention-interval 0 --mamba-cache-mode align \
  --kv-cache-dtype auto --no-language-model-only \
  --limit-mm-per-prompt '{"image": 16, "video": 1}' \
  --media-io-kwargs '{"video": {"num_frames": 16}}' \
  --compilation-config '{"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE"}' \
  --structured-outputs-config '{"backend": "xgrammar"}' --seed 0 \
  --speculative-config "$SPEC" \
  --attention-backend FLASH_ATTN_V100 --prefill-pressure-token-budget 1024 \
  --prefill-pressure-threshold 1 --long-prefill-token-threshold 4896 \
  --mixed-prefill-step-latency-ms 0 --kernel-config '{"ple_disk_cascade": false}' \
  --kv-transfer-config "$OFFLOAD" \
  --shutdown-timeout 30 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --reasoning-parser qwen3 --enable-prompt-tokens-details --sse-keep-alive-interval 15
```

- Ready probe: `curl -sf http://127.0.0.1:8097/v1/models`. Poll up to 5400 s.
- Stop: SIGTERM to process group, wait 20 s, SIGKILL. Release GPU lock.

## Scope and transferability

**General case:**

- **What transfers:** the method (identical workloads, medians of n=3, base config compared against each variant, and a concurrency sweep that looks for collapse points). Also the warning that a speculative-decoding ranking can change with the stack: DFlash vs MTP may flip (see 3.3 published results).
- **What does not transfer:** every number in this document. The choice of MTP5 over DFlash2, and the `max-num-seqs` 16 limit. The `--dtype half` setting follows from SM70 lacking BF16 tensor cores; other GPUs with BF16 or FP8 tensor cores may need a different dtype. Other GPUs, engines, drafters, batch sizes or text types may rank the methods differently.
- **What to re-measure:** throughput at c1, c8, c16 and higher on the target GPU; each speculative-decoding method and k value against the base; the `max-num-seqs` collapse point; translation quality (invalid scene rate) on the target text type.

**Our case:**

- **Hardware:** 4× V100-SXM2-32GB, NVLink NV2 all pairs, SM70, FP16 only (no BF16 / FP8 tensor cores).
- **Engine and layout:** ReVolta 0.2.1, TP4 + DCP2, single node, `max-num-seqs` 16, `max-model-len` 98304.
- **Model and drafters:** Qwen3.8-Flash-Next (hybrid GDN). Targets: NVFP4 and AWQ g32. Drafts: MTP `mtp-fp8`, AWQ-g32 MTP draft, DFlash2 official drafter.
- **Workloads:** JP/EN→PL translation (think OFF, temp 0.6) and random synthetic 1024/512.
- **What transfers within this setup:** the base config and the numbers above, for these hardware, engine, model and workload conditions only.
- **What to re-measure before reuse:** anything changed from the list above, including a different GPU, engine, drafter, batch size or text type.

## 1. Platform and engine

### 1.1 Engine: ReVolta 0.2.1 over 1Cat-vLLM and llama.cpp
- **What:** Serve on V100 with the ReVolta 0.2.1 vLLM fork, not 1Cat-vLLM or llama.cpp.
- **How:** Serve via `vllm serve` from the ReVolta venv. Use a dedicated venv; do not mix with other vLLM installs.
- **Why:** ReVolta is the SM70 vLLM fork with the kernels used here (FLASH_ATTN_V100, SM70 NVFP4 MoE, MTP on V100).
- **Purpose:** Translation c1 117 tok/s (ReVolta, n=3 median) vs 86–93 tok/s (1Cat-vLLM 1.6.0, NVFP4). 1Cat also crashes on cuBLAS.
- **Expect:** The table below ranks the engines by translation c1 speed; ReVolta is the winner.
- **Our result:** Measured on our cluster. llama.cpp rejected: reason from project notes, not measured here: not server-grade, not for server use [unverified].

| Engine | Model / quant | Transl c1 tok/s | Note |
|---|---|---|---|
| ReVolta 0.2.1 | NVFP4 + MTP5 per-batch | **117** | Winner |
| 1Cat-vLLM 1.6.0 | NVFP4 | 86–93 | Slower, cuBLAS crash |
| llama.cpp | GGUF | n/a | Rejected |

- **General case:** Specific to SM70 (V100). The ranking was measured only on this hardware and model; on other GPUs or engines, re-measure.

### 1.2 CUDA ≤12.9 image, not 13
- **What:** Build or run on a CUDA 12.9 image, not CUDA 13.
- **How:** Use a CUDA 12.9 devel image. Exact tag: `nvidia/cuda:12.9.1-devel-ubuntu24.04`. `nvidia-smi` "CUDA UMD Version" is the driver ceiling, not `nvcc`. Verify with a torch CUDA init before serve.
- **Why:** CUDA 13 drops sm_70.
- **Purpose:** Keeps sm_70 kernels usable.
- **Expect:** A too-old driver fails only at the first `torch.cuda.*` call.
- **General case:** Applies to any sm_70 (V100) host. On other GPUs, pick the CUDA version by that GPU's SM support [reasoning, not measured].

### 1.3 FP16 only (`--dtype half`)
- **What:** Run activations in FP16, not BF16 or FP8.
- **How:** `--dtype half` for activations. NVFP4 weights are W4A16-dequantized in the SM70 MoE path. Do not set `--kv-cache-dtype fp8` without calibrated scales (4.1).
- **Why:** No BF16 or FP8 tensor cores on V100.
- **Purpose:** Only 16-bit path with tensor cores on SM70.
- **Expect:** FP8 KV cache without calibrated scales is wrong here; see 4.1.
- **General case:** V100-specific. GPUs with BF16 or FP8 tensor cores would not need this restriction [reasoning, not measured].

### 1.4 Single node, TP4 + DCP2
- **What:** Keep the whole model on one node, TP4 with DCP2.
- **How:** `--tensor-parallel-size 4 --decode-context-parallel-size 2`. One model per node. Second model → second node, or time-slice via GPU lock (6.5).
- **Why:** NVLink is intra-node only (no NVSwitch). Cross-node bandwidth unknown → keep model on one node.
- **Purpose:** Best measured layout (DCP1 rejected, section 7).
- **Expect:** [hypothesis, unverified] Without DCP each TP rank holds/reads replicated KV (few KV heads vs TP4); DCP2 shards it → fewer bytes/GPU, more capacity. Not profiled.
- **Our result:** DCP1 numbers: single run (section 7).
- **General case:** Depends on the interconnect. Nodes with NVSwitch or fast cross-node links may favour a different layout; re-measure [reasoning, not measured].

---

## 2. Weights and checkpoint views

### 2.1 NVFP4 target: routed experts only
- **What:** NVFP4 quantizes only the routed experts; everything else stays BF16.
- **How:** ModelOpt 0.46.0. `quant_algo: NVFP4`. Ignore list: self_attn, linear_attn, mlp.gate, shared_expert, hyper_connection, ple, lm_head, mtp. Serve a view of the base checkpoint (2.3). The model card targets SGLang on Blackwell (B300/GB300) only; its serve command is not used here.
- **Why:** Only routed experts (294,912 tensors) are NVFP4 W4A4 (E2M1, group 16, FP8 E4M3 block scales, FP32 global). Attention, QSA, GDN, mHC, shared experts, router, embeddings, LM head, vision, and all 31 MTP tensors stay BF16. PLE n-gram tables are FP8 E4M3, dequantized at load.
- **Purpose:** Checkpoint 135 GB vs 360 GB BF16 (~2.7×).
- **Expect:** Fits 4× 32 GB with KV and draft.
- **General case:** The ignore list and quant recipe belong to this checkpoint and ModelOpt 0.46.0. Other models need their own ignore list [reasoning, not measured].

### 2.2 NVFP4 vs AWQ g32 target
- **What:** NVFP4 routed-expert target vs AWQ g32 target, same master command.
- **How:** Same master command, swap `$TARGET` to the AWQ g32 checkpoint. Do not pick AWQ for c≥8.
- **Why:** [measured] AWQ g32 collapses at c16: translation 259 vs 396 tok/s (NVFP4). AWQ faster only at c1 translation (123 vs 117) [measured]. Mechanism: [hypothesis, unverified] AWQ SM70 dense prefill kernel path, unwarmed shapes. Not profiled.
- **Purpose:** NVFP4 is +53% at c16 translation (396 vs 259) and +59% at c16 synth (526 vs 330). NVFP4 values: n=3 medians. AWQ values: earlier single run, not re-measured.
- **Expect:** AWQ wins only at c1 translation; NVFP4 is ahead at c8 and c16.

| Target (MTP5) | Transl c1 / c8 / c16 tok/s | Synth c16 tok/s |
|---|---|---|
| NVFP4 + MTP5 per-batch (n=3) | 117 / 297 / 396 | 526 |
| AWQ g32 + MTP5 | 123 / 289 / 259 | 330 |

- **Our result:** Confound [measured]: AWQ and NVFP4 runs used DIFFERENT MTP drafts (AWQ: own AWQ-g32 MTP fp8 draft; NVFP4: Uncensored AWQ-g32 MTP draft). Target-only effect not isolated.
- **General case:** Measured on V100 (SM70) with these drafts only. Because of the draft confound, the target-only effect is unknown; re-measure with one draft for both targets on other hardware.

### 2.3 Target view and 512K YaRN views
- **What:** Build YaRN-extended rope views of target and draft, giving 512K context on the same weights.
- **How:** Materialize target overlay from base dir (symlinks, base dir must stay). Build target and draft YaRN views. Pre-flight: `$TARGET/model.safetensors.index.json` exists.
- **Why:** Native context 262144. 512K needs YaRN-extended rope views for target and draft (ReVolta README pattern).
- **Purpose:** Enables 512K context on the same weights.
- **Expect:** Master runs 98304 max-model-len.
- **General case:** The YaRN view pattern comes from the ReVolta README. Other models need their own rope views [reasoning, not measured].

### 2.4 MTP draft `mtp-fp8` with draft KV scales
- **What:** MTP draft converted to FP8 E4M3, with draft KV scales calibrated separately.
- **How:** Keep both `model.safetensors` and `model-kvscales-mtp.safetensors` in the draft view. Uncalibrated E4M3 draft KV is rejected at startup. Pre-flight:
  ```bash
  for f in "$DRAFT/model.safetensors" "$DRAFT/model-kvscales-mtp.safetensors"; do [ -e "$f" ] || { echo "ERR missing $f"; exit 1; }; done
  ```
- **Why:** MTP layer converted to FP8 E4M3 128×128 block, routed experts only. Draft KV scales are calibrated separately (2 scales).
- **Purpose:** Draft fits beside target. FP8 routed experts. Relative weight RMSE 0.0264 vs source.
- **Expect:** Startup fails if the draft KV scales are uncalibrated.
- **Our result:** Measured here: real translation AL 3.46–3.60 at c1 (two runs), pos1 77%. Reference point (not our workload): ReVolta test with the same NVFP4 target measured 62.5% MTP acceptance. Their test, different workload.
- **General case:** Specific to this target and the routed-expert FP8 conversion. A different target or draft needs its own conversion and calibration [reasoning, not measured].

---

## 3. Speculative decoding

Speculative decoding uses a small drafter model to propose k tokens ahead. The target model checks all k in one forward pass and keeps the prefix it agrees with. Acceptance length (AL) is the average number of tokens accepted per step. Throughput gain depends on AL against the cost of running the drafter and of verifying k tokens, so a larger k only helps if the extra tokens are actually accepted.

### 3.1 MTP5 with per-batch k schedule

- **What:** MTP5 speculative decoding where the number of drafted tokens k depends on batch size. Maximum k is 5.
- **How:** Schedule `[[1,3,5],[4,8,3],[9,16,3]]`: batch 1–3 → k=5; batch 4–8 → k=3; batch 9–16 → k=3. Keep `num_speculative_tokens` at 5 as the maximum.
- **Why:** Hypothesis, unverified: k is capped at 3 for batch ≥4, so positions 4–5 are expected to have near-zero acceptance there. Not profiled.
- **Purpose:** Use k=5 only at batch 1–3, and k=3 above that.
- **Expect:** Not recorded before measuring. The Why hypothesis is the closest prediction in the source.
- **Our result:** +16% c1 claimed [unverified]. Baseline = MTP without the per-batch schedule.
- **General case:** Schedule values are specific to this model, batch mix and setup. The principle (cap k where deep-position acceptance drops) may carry over; the numbers do not.

### 3.2 Tune on real text, not random tokens

- **What:** Tune speculative settings on real text, not on random token streams.
- **How:** Tune on `eval_translate.py`. Use the random-token benchmark only for raw throughput. Report AL and tok/s from the same run. The bench sends no temperature, so the generation_config default (temp 1.0) applies.
- **Why:** `--dataset-name random` yields consecutive vocabulary IDs (gibberish), which gives different acceptance than real text.
- **Purpose:** Avoid tuning k on fake acceptance numbers.
- **Expect:** Not recorded before measuring.
- **Our result:** Random tokens: AL 2.33–2.75. Real translation at c1: AL 3.46–3.60 (two runs).
- **General case:** Acceptance on random tokens does not predict acceptance on real text. Applies to any engine, model or GPU; the exact AL values do not transfer.

### 3.3 DFlash-2 block-diffusion drafter: rejected for this setup only

- **What:** DFlash-2 block-diffusion drafter, official `incoai/Qwen3.8-Flash-Next-DFlash2` (rev a22a1744; 0.6B, 5 layers, block_size 8). k is set per config (run header K=2/3/4/7).
- **How:** All kept runs use the NVFP4 target view `revolta_views_nvfp4/target-512k`, verified in serve startup logs [measured]. The view is patched with `dflash_config.target_feature_reduction=hc_mean`; view load OK in logs [measured].
- **Why:** [hypothesis, unverified] Candidate causes: verify cost of 8 tokens per step with low deep-position acceptance; the target; the V100 kernel path; the hc_mean patch. Not profiled.
- **Purpose:** Check whether DFlash-2 beats MTP5 on V100 with the NVFP4 target.
- **Expect:** Not recorded before the first measurement. Published results on other hardware (below) show DFlash-2 ahead of MTP, but that is not a prediction for this setup.
  - k=3 is n=1; reps 2–3 not run — bracketing k=2/4/7 at n=3 are all well below MTP5, so more reps cannot change the verdict.
- **Our result:** [measured, n=3 medians] DFlash slower than MTP5 at every point.
- **v2 check [measured, n=1 per config]:** DFlash k=7 is weak on Polish translation. Translation c1 out tok/s 84.93 vs MTP5 154.68 (no-spec 67.13); AL 2.10 vs 3.08. Table and speedups in section 7.

| Config | Synth c1 / c8 / c16 tok/s | Transl c1 / c8 / c16 tok/s | Invalid scenes |
|---|---|---|---|
| MTP5 per-batch (ref, NVFP4) | 139 / 422 / 526 | 117 / 297 / 396 | 22/162 (14%) |
| DFlash k=2 | 83 / 332 / 457 | 53 / 202 / 279 | 19/162 (12%) |
| DFlash k=4 | 94 / 332 / 344 | 54 / 200 / 219 | 20/162 (12%) |
| DFlash k=7 | 103 / 341 / 359 | 66 / 204 / 222 | 23/162 (14%) |
| DFlash k=3 (n=1, NVFP4; not n=3 yet) | 87 / 323 / 448 | 50 / 204 / 268 | 7 invalid lines in log |

- **Validity [measured]:** invalid 12–14% in every n=3 config, MTP5 included, similar across k. Counted from `valid=False` lines: 80 of 84 invalid scenes are s3, 4 are s2. Cause not investigated.
- **Translation tok/s [measured]:** `agg_tok_s` counts invalid scenes too (eval_translate.py:603). Translation numbers include invalid output.
- **Conclusion [measured]:** MTP5 best at every point. Among DFlash, k=7 is best at c1 and at synthetic c8 (translation c8 is tied with k=3 at 204). k=2 is best at c16 (synth 457, transl 279). Larger k gives higher c1 throughput (k=2 < k=4 < k=7). Validity does not separate the configs.
- **Acceptance [unverified: AWQ g32 DFlash run, no log kept, not in the table]:** window 1 AL 2.63, per-position 66.5 / 48.1 / 28.7 / 20.0%. Window 2 AL 2.09, pos1 53%. Do not compare with the NVFP4 runs above.
- **General case:**
  - Rejection scope: the verdict rests on k=2/4/7 at n=3 and k=3 at n=1, all with the NVFP4 target on V100 kernels. It applies to that setup only.
  - Published [published]: model card huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2 (Oct 2026). Setup: SGLang, GB300, TP1, 3 draft tokens (block 4, "limited by the current QSA implementation"), official FP8 target. DFlash-2 beats MTP: GSM8K AL 3.26 vs 3.08; c1 368 vs 326 tok/s (AR 205). Flash-Next needs a target-feature capture patch (validated at TP1).
  - Published vLLM issue [published]: vllm-project/vllm#55357: QSA ring assert made num_speculative_tokens 5..8 unreachable. Fix PR #54912, status unknown.
  - The published DFlash-2 results (SGLang, GB300, FP8 target) and the V100 NVFP4 results are different setups. The published result does not overturn the V100 result, and the V100 result does not disprove the published one.
  - Status: rejected for this setup (V100, NVFP4 target, V100 kernels). Not in master. Stay on MTP5 on this setup.

### 3.4 N-gram lookup: ≈0 gain

- **What:** N-gram lookup as the speculative drafter.
- **How:** Not recorded in source.
- **Why:** Not analyzed further.
- **Purpose:** Test whether n-gram lookup adds throughput.
- **Expect:** Not recorded before measuring.
- **Our result:** ≈0 gain measured.
- **General case:** Off on this setup. The cause is not analyzed, so the result does not say whether it would transfer to other text types.

### 3.5 Async scheduling ON

- **What:** Async scheduling, enabled.
- **How:** Do not pass `--no-async-scheduling` with full NVLink.
- **Why:** Not analyzed further; effect measured.
- **Purpose:** Not recorded; kept for the throughput effect below.
- **Expect:** Not recorded before measuring.
- **Our result:** +31% c1 vs OFF (OFF = −24%).
- **General case:** Keep ON. Tested only with full NVLink; other interconnects are not recorded.

## 4. KV cache and context

### 4.1 KV `auto` now; E4M3 with calibrated QSA scales rejected
**What:** Keep KV cache dtype `auto`. The tested alternative, FP8 E4M3 with calibrated QSA K/V scales, was rejected.
**How:** `--kv-cache-dtype fp8_e4m3` + `VLLM_QWEN4EXP_QSA_E4M3_STRICT_SCALES=1`. The strict flag rejects startup on missing scales (no silent unit-scale fallback).
**Why:** E4M3 halves KV bytes vs FP16. It needs 24 calibrated FP32 QSA K/V scales; without them, unit scales can saturate E4M3.
**Expect:** Earlier estimate of 931,100 vs 507,093 KV tokens (1.836×). This was not reproduced (see Our result).
**Our result:** None measured. QSA E4M3 pack: KV tokens +3%, synth −3..−15%, translation −3..−19% (single run, section 7). Status: rejected (section 7). KV dtype [measured]: base `--kv-cache-dtype auto` resolves to `int8` in the engine log, NOT fp8. The RadixArk NVFP4 checkpoint config declares no KV quant. float16 vs base: Available KV memory 6.22 vs 6.12 GiB; KV tokens 632,981 vs 917,194 (ratio 1.45, not 2). Model [measured]: hybrid, 48 layers = 12 full_attention + 36 linear_attention (GDN, Mamba-style state; prefix caching in Mamba `align` mode).
**General case:** Scale packs are bound to the exact base revision; the materializer checks the base index SHA-256. On hybrid models, [hypothesis, unverified] capacity drops only 31% because the per-page/state memory of the 36 GDN layers does not shrink with KV dtype (not profiled). On GPUs without FP8 hardware (SM70 has none), [hypothesis, unverified] E4M3 conversion runs in software and is slower (not profiled).

### 4.2 max-model-len > prompt + max_tokens when thinking ON
**What:** With thinking ON, set max-model-len above prompt + max_tokens.
**How:** `--max-model-len 98304`.
**Why:** Thinking tokens count against context (max_tokens 65536 needs max-model-len >65536).
**Expect:** Avoids truncation.
**Our result:** No measurement in source notes.
**General case:** Rule: `max-model-len ≥ prompt + max_tokens + thinking margin`.

### 4.3 CPU KV offload, 48 GiB
**What:** CPU KV offload to host RAM, 48 GiB beyond HBM.
**How:** `cpu_bytes_to_use` = 51539607552 B (= 48 GiB, verified by arithmetic). Mamba state slots reference 65536 tokens.
**Purpose:** Tiered offload with LRU, per job config.
**Expect:** Extra cache beyond HBM.
**Our result:** Measured effect: not in source notes.
**General case:** Host RAM must cover 48 GiB per node. Check free RAM before serve.

---

## 5. Batching, scheduling, memory

### 5.1 max-num-seqs 16
**What:** `max-num-seqs 16`. Keep 16.
**Why:** Matches c16 bench point.
**Our result:** max-num-seqs 32 ties to c16 and collapses at c32 (section 7).
**General case:** [hypothesis, unverified] The c32 collapse comes from a batch beyond the per-batch-k table [9,16,3] / captured CUDA-graph sizes. Not profiled.

### 5.2 Chunked prefill, 8192 batched tokens
**What:** Chunked prefill with 8192 batched tokens. Default kept.
**How:** `--enable-chunked-prefill --max-num-batched-tokens 8192` with prefill pressure knobs as in master.
**Our result:** Gain not isolated in source notes. 16384 rejected (section 7) [measured, single run]: c16 translation −16%, KV −28%. Default 8192 kept.
**General case:** [hypothesis, unverified] A larger prefill workspace takes memory from the KV pool. Not profiled.

### 5.3 GPU memory utilization on shared nodes
**What:** Set GPU memory utilization from free VRAM on shared nodes.
**How:** `util = (min free GB − VRAM_MARGIN_GB) / total GB`, floor 0.01, abort if < 0.15. Shared-node default margin 10 GB (project config used 15). Dedicated node: 0.956.
**Purpose:** Avoids OOM against foreign jobs.
**Our result:** No measurement in source notes.
**General case:** Never kill foreign processes.

### 5.4 Compile mode 3, FULL_AND_PIECEWISE
**What:** Compile mode 3 with FULL_AND_PIECEWISE CUDA graphs.
**How:** `--compilation-config '{"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE"}'`.
**Our result:** Startup ~560 s with this config.
**General case:** Probe timeout ≥5400 s.

---

## 6. Pitfalls and decision matrix

### 6.1 LD_LIBRARY_PATH from CUDA devel image breaks cuBLAS
- **Symptom:** `CUBLAS_STATUS_INVALID_VALUE` on every fp16 GEMM.
- **Cause:** The image sets `LD_LIBRARY_PATH=/usr/local/cuda/lib64`. Venv torch then loads the system `libcublasLt` 12.9.
- **Fix:** `LD_LIBRARY_PATH=<venv>/lib/python3.X/site-packages/nvidia/cublas/lib` (X = venv minor).
- **Check:** `ldd <venv>/lib/python3.X/site-packages/torch/lib/libtorch_cuda.so | grep cublasLt` → must resolve into the venv.

### 6.2 Structured output whitespace loop
- **Symptom:** `response_format` json_schema requests run to `max_tokens` on whitespace. ~1.5% of requests.
- **Cause:** Grammar allows unbounded whitespace. Raising `max_tokens` does not help.
- **Fix:** `--structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'`. The backend must be explicit, else arg parse fails: "disable_any_whitespace is only supported for xgrammar and guidance backends".
- **Caveat:** Measured on vLLM 0.32.0rc1. Master omits the flag. Re-test on ReVolta before relying on the fix.
- **Dead field:** Per-request `disable_any_whitespace` / `whitespace_pattern` are accepted but ignored on 0.32.

### 6.3 Acceptance looks wrong on random bench
- **Symptom:** AL 2.3–2.8 on random bench vs 3.46 on real translation.
- **Cause:** Random vocab IDs + temp 1.0 default. See 3.2.
- **Fix:** Tune on real eval. Set temperature explicitly.

### 6.4 Lowering temperature for speed
- **Symptom:** [measured, single run] temp 0 gives +13% c1 / +23% c16 tok/s vs temp 0.6.
- **Cause:** [hypothesis, unverified] Greedy skips sampling / rejection-sampling cost; temp 0 outputs are more degenerate. Not profiled.
- **Fix:** Keep temp 0.6.
- **Acceptance [measured]:** Same AL at temp 0 and 0.6 (3.61 vs 3.60), so the speedup is not from acceptance.
- **Tradeoff [measured]:** Validation 12/18 at temp 0 vs 16/18 at temp 0.6.

Sweep [measured, NVFP4, translation, single run]:

| Temp | c1 tok/s | c16 tok/s | AL c1 | Validation |
|---|---|---|---|---|
| 0 | 132 | 476 | 3.61 | 12/18 |
| 0.6 | 117 | 386 | 3.60 | 16/18 |
| 1.0 | 112 | 403 | 3.33 | not recorded |

### 6.5 Shared GPUs and locking
- **Symptom:** Serve dies mid-bench, or OOM, when another job shares the GPUs.
- **Cause:** Foreign jobs at 100% util. Image workload measured 0.10 vs 0.82 img/s on shared vs dedicated GPUs (8×). The GPU lock is per node, not shared across nodes.
- **Fix:** `flock` on `$QW/gpu.lock` around serve + bench + eval. Before serve, the job waits until max `memory.used` < 500 MiB (warns after 600 s).

### 6.6 Container exec broken → NFS queue runner
- **Symptom:** The cluster workload CLI's `workspace exec|logs` fails with "token is malformed … [claims].aud" (cli 2.26.51).
- **Cause:** Exec API auth error in the CLI (observed 2026-12-07).
- **Fix:** The pod runs `bash <NFS>/runner.sh`, which polls a `queue/` dir on the shared FS. The host sees neither pod processes nor pod GPUs; read logs from NFS files.
- **Pod notes:** `--run-as-uid` without a passwd entry → `export USER LOGNAME HOME` (else getpwuid KeyError). A `cuda:*-devel` image lacks python/git/curl → micromamba on NFS.

### 6.7 Expert parallel + custom all-reduce crash
- **Symptom:** Crash on startup.
- **Cause:** Not stated in source notes.
- **Fix:** `--disable-custom-all-reduce`.
- **Scope:** Only if `--enable-expert-parallel` is used. Master does not.

### 6.8 Decision matrix

| Symptom | Root cause | Remediation (priority order) |
|---|---|---|
| `CUBLAS_STATUS_INVALID_VALUE` on fp16 GEMM | Image LD_LIBRARY_PATH loads system cublasLt | 1. Fix LD_LIBRARY_PATH (6.1). 2. Verify with ldd. |
| AWQ g32 at c16: 259 tok/s vs 396 NVFP4 | AWQ path collapse on SM70 | 1. Switch to NVFP4 (2.2). |
| Acceptance far below expected | Random bench data or temp default | 1. Tune on eval (3.2). 2. Set temp explicitly. |
| Requests run to max_tokens on whitespace | Grammar whitespace loop | 1. `disable_any_whitespace` (6.2). 2. Re-test on ReVolta. |
| Startup rejects draft KV | Missing `model-kvscales-mtp.safetensors` | 1. Re-materialize draft view (2.4). 2. Run pre-flight. |
| Serve dies mid-bench / OOM | Foreign job on same GPUs | 1. `gpu.lock`. 2. Lower util via margin formula (5.3). |
| Thinking output truncated | max-model-len ≤ prompt + max_tokens | 1. Raise max-model-len (4.2). |
| DFlash-2 slower than MTP5 (this setup) | verify cost at k=2/4/7, V100 path [hypothesis, unverified] | 1. Keep MTP5 here (3.3). 2. k=3 n=1 only; more reps cannot change verdict (3.3). |
| Startup exceeds probe timeout | Compile + cudagraph capture (~560 s) | 1. Probe timeout 5400 s. 2. Keep compile mode 3. |

---

## 7. Results: medians of 3-4 runs

Each row is the median of repeated benchmark runs (n=3 unless the row says otherwise). Synthetic runs use random tokens, so they measure raw decode speed but are not representative for speculative-decoding acceptance. Translation runs use real Polish/Japanese scene text: 18 scenes, temperature 0.6, thinking off. Translation tok/s includes invalid scenes.

Run counts: base 3, KV float16 4, max-num-seqs 32 4, KV float16 + max-num-seqs 24 3. Benchmark noise on V100 is ±10-20%, so differences inside the spread are not real. Base spread over 3 runs, min–max [measured]: synthetic c1 139–149, c8 412–443, c16 501–545; translation c1 107–117, c8 293–311, c16 366–425 tok/s. Deltas vs base are in brackets; deltas pending recompute vs n=3 base (methodology v2).

| Variant (runs) | Synth c1 / c8 / c16 tok/s | Transl c1 / c8 / c16 tok/s | KV tokens | Mean AL |
|---|---|---|---|---|
| **Base** (3) | **139 / 422 / 526** | **117 / 297 / 396** | **917k** (old run) | **3.33** (old run) |
| KV float16 (4) | 127 / 399 / 485 (−8 / −9 / −10%) | 116 / 351 / 423 (+5 / −6 / +2%) | 633k (−31%) | 3.32 |
| max-num-seqs 32 (4) | 138 / 445 / 554 (0 / +2 / +3%); c24 415, c32 272 | 110 / 352 / 403 (−1 / −5 / −3%); c24 318, c32 332 | 925k (+1%) | 3.31 |
| KV float16 + max-num-seqs 24 (3) | 127 / 401 / 473 (−8 / −8 / −12%); c24 381 | 113 / 354 / 404 (+2 / −5 / −3%); c24 336 | 628k (−32%) | 3.59 |

Base is the master config. KV tokens and mean AL for base are old values, not re-extracted from the n=3 logs.

**Verdict:**
- No variant beats base beyond noise. Keep base.
- Base config: NVFP4 target + MTP5 per-batch `[[1,3,5],[4,8,3],[9,16,3]]`, async scheduling ON, TP4 DCP2, `max-num-seqs` 16, KV dtype `auto` (int8).
- max-num-seqs 32 ties base up to c16 but collapses at c32 (synthetic 272, translation 332). Not adopted.
- **Recommendation: keep `max-num-seqs` 16.** 32 is only a cap: identical to 16 at c<=16, collapses at c32.
- KV float16: synthetic −8..−10%, KV capacity −31%, no gain. Rejected.
- KV float16 + max-num-seqs 24: synthetic −8..−12%, KV −32%. Rejected.

**Mechanism per variant (each line tagged):**
- Base: reference, no change.
- KV float16: [hypothesis, unverified] decode attention is memory-bandwidth bound; fp16 reads 2× the bytes of int8. Capacity drops 31% because the GDN state does not shrink with KV dtype (4.1).
- max-num-seqs 32: [hypothesis, unverified] the c32 collapse comes from a batch larger than the per-batch-k table [9,16,3] / captured CUDA-graph sizes.
- KV float16 + max-num-seqs 24: [hypothesis, unverified] KV mechanism as in the float16 row; the c24 cap effect is not analyzed.
- k-tune (MTP, not DFlash; flat `num_speculative_tokens` 6 instead of per-batch `[[1,3,5],[4,8,3],[9,16,3]]`): [unverified] no mechanism proposed; single run, needs a 3-run median.
- QSA E4M3 pack: [hypothesis, unverified] SM70 has no FP8 hardware, so E4M3 conversion runs in software and is slower.
- max-num-batched-tokens 16384: [hypothesis, unverified] a larger prefill workspace takes memory from the KV pool (−28% KV).
- DCP1: [hypothesis, unverified] KV is replicated per TP rank, so more bytes are read per GPU; DCP2 shards the KV (1.4).

**Caveats:**
- Translation blocks logged rc=1 in the bench wrapper, while the aggregate reports ok for all requests. Cause not found.
- Translation c8 deltas (−5..−6%) sit inside the base translation c8 spread (±76 tok/s, about ±20%).
- Mean AL is measured on a 6-sample window, so it is weak evidence. KV float16 + seqs 24 AL 3.59 vs base 3.33 is not treated as a gain.
- Identical config measured 386 vs 423 tok/s at c16 (noise).
- Translation repeat counts are recorded as 6 / 12 samples; this is not disambiguated in the source data.

**Methodology v2 results [measured]:** one bench run per config (one result JSON per run dir), so no n=3 medians. TPOT and TTFT in ms from bench JSON. CI95 = bootstrap of mean per-request decode rate (1000 resamples, seed 0). Tokenizer unavailable locally. Eval row = `eval_translate.py` c8, 18 samples per config. Method: section 8.0.

| Config | Data, temp | c | out tok/s | TPOT p50 / p90 (ms) | TTFT p50 (ms) | AL | per-request rate mean (CI95) |
|---|---|---|---|---|---|---|---|
| nospec | SB, t0 | 1 | 67.67 | 13.58 / 13.75 | 281.48 | – | 61.08 (56.98–64.78) |
| nospec | SB, t0 | 8 | 264.13 | 27.89 / 31.10 | 291.07 | – | 32.06 (31.16–32.99) |
| nospec | SB, t0.6 | 1 | 63.98 | 14.47 / 14.63 | 277.32 | – | 57.54 (53.79–60.97) |
| nospec | SB, t0.6 | 8 | 258.99 | 28.37 / 31.75 | 293.12 | – | 31.34 (30.42–32.26) |
| nospec | MT, t0 | 1 | 69.91 | 13.53 / 13.58 | 279.11 | – | 66.16 (63.72–68.11) |
| nospec | MT, t0 | 8 | 293.06 | 25.23 / 27.33 | 290.71 | – | 36.95 (35.76–37.98) |
| nospec | TR, t0.6 | 1 | 67.13 | 14.70 / 14.72 | 331.72 | – | 67.06 (66.70–67.35) |
| nospec | TR, t0.6 | 8 | 301.68 | 22.69 / 23.01 | 391.22 | – | 43.38 (43.10–43.68) |
| MTP5 | SB, t0 | 1 | 161.61 | 5.05 / 6.44 | 301.50 | 3.66 | 143.69 (128.08–158.36) |
| MTP5 | SB, t0 | 8 | 398.04 | 17.42 / 23.18 | 384.44 | 3.01 | 47.15 (45.00–49.26) |
| MTP5 | SB, t0.6 | 1 | 150.22 | 5.80 / 6.79 | 300.55 | 3.48 | 133.74 (118.75–147.53) |
| MTP5 | SB, t0.6 | 8 | 383.15 | 18.30 / 24.59 | 379.05 | 2.91 | 46.21 (43.94–48.51) |
| MTP5 | MT, t0 | 1 | 167.99 | 4.89 / 7.46 | 297.94 | 3.51 | 163.43 (152.10–174.56) |
| MTP5 | MT, t0 | 8 | 495.04 | 14.09 / 19.00 | 393.12 | 2.93 | 62.65 (58.44–66.52) |
| MTP5 | TR, t0.6 | 1 | 154.68 | 6.17 / 6.44 | 490.20 | 3.08 | 153.89 (151.43–156.44) |
| MTP5 | TR, t0.6 | 8 | 534.99 | 12.55 / 13.65 | 1195.73 | 2.73 | 77.20 (70.96–83.61) |
| DFlash k=7 | SB, t0 | 1 | 134.23 | 6.56 / 8.59 | 154.55 | 3.96 | 123.62 (112.54–134.52) |
| DFlash k=7 | SB, t0 | 8 | 375.45 | 18.63 / 27.60 | 343.80 | 3.33 | 46.47 (44.35–48.52) |
| DFlash k=7 | SB, t0.6 | 1 | 138.71 | 6.34 / 8.66 | 153.34 | 3.84 | 128.16 (114.88–140.55) |
| DFlash k=7 | SB, t0.6 | 8 | 371.99 | 19.05 / 27.97 | 339.81 | 3.25 | 46.02 (43.92–48.07) |
| DFlash k=7 | MT, t0 | 1 | 134.62 | 6.12 / 10.27 | 148.97 | 3.74 | 138.24 (128.57–148.84) |
| DFlash k=7 | MT, t0 | 8 | 463.33 | 15.47 / 21.27 | 330.20 | 3.22 | 60.09 (56.07–63.93) |
| DFlash k=7 | TR, t0.6 | 1 | 84.93 | 11.83 / 12.26 | 352.02 | 2.10 | 84.74 (81.83–88.92) |
| DFlash k=7 | TR, t0.6 | 8 | 333.27 | 20.88 / 21.72 | 665.91 | 2.02 | 47.96 (46.46–49.78) |

SB = Spec-Bench, MT = MT-Bench, TR = translation.

- **Speedup vs nospec, out tok/s ratio [measured]:** translation MTP5 2.30x at c1 (154.68 / 67.13), 1.77x at c8 (534.99 / 301.68). DFlash k=7 1.27x at c1 (84.93 / 67.13), 1.10x at c8 (333.27 / 301.68). MTP5 translation c8 TTFT p50 1196 ms vs 391 ms no-spec.
- **Validity, eval_translate c8 [measured]:** invalid_rate nospec 0.333, MTP5 0.167, DFlash k=7 0.333. Agg tok/s valid-only 75.35 / 243.40 / 106.61; all scenes 134.25 / 304.38 / 208.18 (same order).
- **Lossless at temp 0, c1 [measured, exact-match of generated text, no logprobs]:**
  - MTP5 vs nospec: 14/40 (SB), 24/80 (MT). DFlash k=7: 13/40 (SB), 20/80 (MT).
  - Batch-size control, nospec c1 vs nospec c8 (zip over first n texts; prompt order equality not checked): 19/40 (SB), 29/80 (MT).
  - First diff at median 18.1–24.2% of nospec words (MTP5 SB 18.1, MTP5 MT 18.3, DFlash SB 21.9, DFlash MT 24.2). Loops (8-gram ≥4x): 0 in every run. Spec/base word-length ratio 0.999–1.047.
  - [hypothesis, unverified] fp16 batch-shape numerics as the divergence cause. Not profiled.
  - Lossless not proven: spec match rates are close to the batch-size control, and no logprobs were kept.

**Single-run rejects (not re-run as medians):** rows show % change vs the single-run baseline of that time; deltas pending recompute vs n=3 base (methodology v2). Column format: synthetic c1/c8/c16 | translation c1/c8/c16 | KV capacity. One run each; differences under ~15% may be noise [measured, single run].

| Variant | Synth c1 / c8 / c16 | Transl c1 / c8 / c16 | KV tokens |
|---|---|---|---|
| k-tune (MTP, flat `num_speculative_tokens` 6) | −10 / −4 / −29% | −7 / +12 / −26% | −5% |
| QSA KV-scales pack (fp8_e4m3 KV) | −15 / −11 / −3% | −8 / −3 / −19% | +3% |
| max-num-batched-tokens 16384 | c16 +4% | c16 −16% | −28% |
| DCP1 | −21 / −26 / −18% | −9 / −30 / −35% | −27% |

- Rejected: DCP1, k-tune (MTP, flat 6), QSA pack, max-num-batched-tokens 16384.
- 16k-prompt run (max-num-batched-tokens 16384): c1 92, c4 129 tok/s.

---

## 8. Bench and eval templates

### 8.0 Methodology v2 (executed; results in section 7)

Executed: one bench run per config, so no n=3 medians. Method:

- **Scoring:** tok/s over valid scenes only, plus invalid rate reported separately.
- **Acceptance length:** from `/metrics` counters `vllm:spec_decode_num_drafts` and `vllm:spec_decode_num_accepted_tokens`. Take the delta before and after each run. AL = 1 + accepted / drafts.
- **Datasets:** Spec-Bench (`--dataset-name spec_bench`, 13 categories) and MT-Bench (`philschmid/mt-bench`). Run sizes (`generated_texts` lengths): Spec-Bench 40 prompts at c1, 160 at c8; MT-Bench 80 at c1 and c8. Translation prompts also via `--dataset-name custom`.
- **Load:** num-prompts ≥10× max-concurrency, plus a warmup pass before timed runs.
- **Temperature:** explicit `--temperature 0` and `--temperature 0.6` on every run. `vllm bench serve` has no request seed; the eval harness has `--seed`.
- **Percentiles:** `--percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,90,99 --save-result`.
- **Lossless check:** temp 0, spec vs no-spec, exact-match of generated text. Result: not proven (section 7); no logprobs kept.
- **Uncertainty:** bootstrap 95% CI (1000 resamples, seed 0) of the mean per-request decode rate (`analyze_v2.py`). Not a CI on aggregate out tok/s.
- **s3 invalid scenes:** root cause not yet known (open item 5).

### 8.1 Throughput (synthetic)

Measures output token throughput and latency at fixed concurrency (1, 8, 16) on random prompts of 1024 input and 512 output tokens. It gives the raw decode-speed baseline for each config, independent of the text content.

```bash
for pair in 1:4 8:16 16:32; do
  c=${pair%%:*}; np=${pair##*:}
  vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --host localhost --port 8097 --model Qwen3.8-Flash-Next-NVFP4 --tokenizer "$TARGET" \
    --dataset-name random --random-input-len 1024 --random-output-len 512 \
    --max-concurrency "$c" --num-prompts "$np" --ignore-eos > "bench_c$c.log" 2>&1
done
```

Grep the output for: `Output token throughput`, `Mean TPOT`, `Mean TTFT`, `Failed requests`.

### 8.2 Translation (real text)

Runs the real translation workload (18 scenes) at c1, c8 and c16. This is the workload that matters for the audiobook pipeline. Its speed and acceptance on real text differ from the synthetic numbers, so both are needed.

```bash
for c in 1 8 16; do
  python eval_translate.py --endpoint http://localhost:8097/v1 --model Qwen3.8-Flash-Next-NVFP4 \
    --scenes "$SCENES" --out "out/c${c}" --concurrency "$c" --repeat 6 \
    --max-tokens 16384 --temperature 0.6 \
    --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' > "out/c${c}.run.log" 2>&1
done
```

- Measured numbers use thinking OFF. Thinking ON needs a max-model-len margin (4.2).
- Grep `^AGG` and `ok=` for the aggregates.
- Start only after `/v1/models` responds.
- `--repeat 6`: v2 `eval_c8` output holds 18 files per config named `s{1,2,3}_r{1..6}.md` (plus `.anchored.md`). How these map to the 18 scenes and to the n=3 medians is not confirmed (section 7 caveat: 6 / 12 samples).

### 8.3 Acceptance check

Reads the speculative-decoding acceptance lines from the server log. It matters because mean acceptance length (AL) drives the MTP speedup, and a single average hides where acceptance drops off.

```bash
grep -Ei 'acceptance|SpecDecoding' serve.log | tail -n 6 | cut -c1-300
```

- Report AL per position (pos1 … pos5), not one number.

## Open items / to verify

Each item gives what is open, why it matters, and what would settle it.

1. **rc=1 in v1 translation logs while the aggregate is ok** (section 7 caveats). What: v1 blocks logged rc=1 in the bench wrapper. The wrapper fix is reported done for v2; `grep` finds no `rc=` string in any v2 log. Why: v1 translation numbers counted failed blocks as ok. Settled by: finding the cause of the v1 rc=1 blocks in the v1 wrapper logs.
2. **QSA ring assert (vllm#55357) and relevance to ReVolta k limits; status of fix PR #54912.** Why: may cap usable speculative k. Settled by: checking whether the assert triggers at our k values and whether PR #54912 is in the vLLM version in use.
3. **3-run medians for single-run items:** DCP1; QSA pack fp8_e4m3; max-num-batched-tokens 16384; k-tune (MTP, flat `num_speculative_tokens` 6); temp sweep (6.4). Why: single runs sit inside the ~15% noise, so these rejects are provisional. Settled by: 3-run medians.
4. **AWQ vs NVFP4 with the same MTP draft** (confound, 2.2). Why: the current comparison mixes quantization with the draft model. Settled by: AWQ run with the same MTP draft as NVFP4, or the reverse.
5. **Cause of the invalid scene s3 not investigated.** Why: invalid scenes are included in translation tok/s, so they skew the numbers. Settled by: inspecting the s3 outputs and logs to find why the scene was invalid.
6. **Base-config KV and AL figures in section 7 not recomputed at n=3.** What: KV tokens (917k) and mean AL (3.33) come from an old run. Why: they do not match the n=3 base runs. Settled by: re-extracting KV tokens and mean AL from the n=3 base logs.

