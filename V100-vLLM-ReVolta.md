# Serving modern MoE LLMs on Tesla V100 (SM70) with vLLM / ReVolta

> **Hardware:** 4× V100-SXM2-32GB, NVLink NV2 all pairs (intra-node only). No BF16 / FP8 tensor cores → FP16 activations. CUDA 13 drops sm_70 → CUDA ≤12.9.
> **Model class:** hybrid MoE, 48 layers, 512 routed experts top-10, GDN + QSA sparse attention, PLE n-gram embeddings, 1 MTP layer, 262K native context. Numbers below = Qwen3.8-Flash-Next on this setup.
> **Workload:** synthetic random 1024/512 (throughput), real JP/EN→PL translation (think OFF), structured output.

---

## TL;DR

- **Engine:** ReVolta 0.2.1 (vLLM fork, SM70). 1Cat-vLLM 1.6.0 slower + cuBLAS crash. llama.cpp rejected.
- **Weights:** NVFP4 target (routed experts NVFP4 W4A4, rest BF16). SM70 MoE path, W4A16 dequant (TurboMind). AWQ g32 collapses at c16.
- **Spec decode:** MTP draft `mtp-fp8` (FP8 routed experts), `num_speculative_tokens` 5, per-batch `[[1,3,5],[4,8,3],[9,16,3]]`, async scheduling ON.
- **Parallel:** TP4 + DCP2, single node. `max-num-seqs` 16, `max-model-len` 98304, KV `auto`.
- **Startup:** ~560 s (compile mode 3, FULL_AND_PIECEWISE).
- **Results:** medians of 3 runs, base config. Synth 1024/512 c1/c8/c16 = 138/437/540 tok/s. Translation c1/c8/c16 = 111/372/416 tok/s (thinking OFF, temp 0.6). No tested variant beats base beyond noise (section 7).

### Master serve command

```bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PYTORCH_ALLOC_CONF=expandable_segments:True
export NCCL_GRAPH_REGISTER=0 VLLM_SM70_AWQ_MOE_INT4_ZERO=1 VLLM_PLE_OFFLOAD_READY_TIMEOUT=1200
export LD_LIBRARY_PATH="$VENV/lib/python3.X/site-packages/nvidia/cublas/lib"   # X = venv minor, see 6.1
export TILELANG_CACHE_DIR="$QW/cache/tilelang" VLLM_CACHE_ROOT="$QW/cache/vllm"

# $TARGET = NVFP4 target view (512K YaRN view, see 2.3)
# $DRAFT  = MTP draft view with model.safetensors + model-kvscales-mtp.safetensors (see 2.4)
SPEC='{"method": "mtp", "model": "'"$DRAFT"'", "quantization": "modelopt_mixed", "num_speculative_tokens": 5, "num_speculative_tokens_per_batch_size": [[1,3,5],[4,8,3],[9,16,3]], "draft_sample_method": "greedy", "attention_backend": "FLASH_ATTN_V100"}'
OFFLOAD='{"kv_connector": "OffloadingConnector", "kv_role": "kv_both", "kv_connector_extra_config": {"spec_name": "TieringOffloadingSpec", "cpu_bytes_to_use": 51539607552, "eviction_policy": "lru", "secondary_tiers": [], "demote_superseded_states": true, "mamba_state_slots_reference_tokens": 65536}}'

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

---

## 1. Platform and engine

### 1.1 Engine: ReVolta 0.2.1 over 1Cat-vLLM and llama.cpp
- **Gain:** translation c1 111 tok/s (ReVolta) vs 86–93 tok/s (1Cat-vLLM 1.6.0, NVFP4). 1Cat also crashes on cuBLAS.
- **Why:** ReVolta is the SM70 vLLM fork with the kernels used here (FLASH_ATTN_V100, SM70 NVFP4 MoE, MTP on V100).
- **How:** Serve via `vllm serve` from the ReVolta venv.
- **Apply:** Dedicated venv. Do not mix with other vLLM installs.
- **llama.cpp:** rejected (brief: not server-grade; project note: not for server use).

| Engine | Model / quant | Transl c1 tok/s | Note |
|---|---|---|---|
| ReVolta 0.2.1 | NVFP4 + MTP5 per-batch | **111** | Winner |
| 1Cat-vLLM 1.6.0 | NVFP4 | 86–93 | Slower, cuBLAS crash |
| llama.cpp | GGUF | n/a | Rejected |

### 1.2 CUDA ≤12.9 image, not 13
- **Gain:** Keeps sm_70 kernels usable.
- **Why:** CUDA 13 drops sm_70.
- **How:** Use a CUDA 12.9 devel image. Exact tag: TBD (not recorded in source notes).
- **Apply:** `nvidia-smi` "CUDA UMD Version" = driver ceiling, not `nvcc`. A too-old driver fails only at first `torch.cuda.*` call. Verify with a torch CUDA init before serve.

### 1.3 FP16 only (`--dtype half`)
- **Gain:** Only 16-bit path with tensor cores on SM70.
- **Why:** No BF16 or FP8 tensor cores on V100.
- **How:** `--dtype half` for activations. NVFP4 weights are W4A16-dequantized in the SM70 MoE path.
- **Apply:** Do not set `--kv-cache-dtype fp8` without calibrated scales (4.1).

### 1.4 Single node, TP4 + DCP2
- **Gain:** Best measured layout (DCP1 rejected, section 7).
- **Why:** NVLink is intra-node only (no NVSwitch). Cross-node bandwidth unknown → keep model on one node.
- **How:** `--tensor-parallel-size 4 --decode-context-parallel-size 2`.
- **Apply:** One model per node. Second model → second node, or time-slice via GPU lock (6.5).

---

## 2. Weights and checkpoint views

### 2.1 NVFP4 target: routed experts only
- **Gain:** Checkpoint 135 GB vs 360 GB BF16 (~2.7×). Fits 4× 32 GB with KV and draft.
- **Why:** Only routed experts (294,912 tensors) are NVFP4 W4A4 (E2M1, group 16, FP8 E4M3 block scales, FP32 global). Attention, QSA, GDN, mHC, shared experts, router, embeddings, LM head, vision, and all 31 MTP tensors stay BF16. PLE n-gram tables are FP8 E4M3, dequantized at load.
- **How:** ModelOpt 0.46.0. `quant_algo: NVFP4`. Ignore list: self_attn, linear_attn, mlp.gate, shared_expert, hyper_connection, ple, lm_head, mtp.
- **Apply:** Serve a view of the base checkpoint (2.3). The model card targets SGLang on Blackwell (B300/GB300) only; its serve command is not used here.

### 2.2 NVFP4 vs AWQ g32 target
- **Gain:** NVFP4 is +61% at c16 translation (416 vs 259) and +64% at c16 synth (540 vs 330).
- **Why:** AWQ g32 path collapses at c16 on SM70 (brief). AWQ is faster only at c1 translation (123 vs 111).
- **How:** Same master command, swap `$TARGET` to the AWQ g32 checkpoint.
- **Apply:** Do not pick AWQ for c≥8.

| Target (MTP5) | Transl c1 / c8 / c16 tok/s | Synth c16 tok/s |
|---|---|---|
| NVFP4 + MTP5 per-batch | 111 / 372 / 416 | 540 |
| AWQ g32 + MTP5 | 123 / 289 / 259 | 330 |

### 2.3 Target view and 512K YaRN views
- **Gain:** Enables 512K context on the same weights. Master runs 98304 max-model-len.
- **Why:** Native context 262144. 512K needs YaRN-extended rope views for target and draft (ReVolta README pattern).
- **How:** Materialize target overlay from base dir (symlinks, base dir must stay). Build target and draft YaRN views.
- **Apply:** Pre-flight: `$TARGET/model.safetensors.index.json` exists.

### 2.4 MTP draft `mtp-fp8` with draft KV scales
- **Gain:** Draft fits beside target. FP8 routed experts. Relative weight RMSE 0.0264 vs source.
- **Why:** MTP layer converted to FP8 E4M3 128×128 block, routed experts only. Draft KV scales are calibrated separately (2 scales).
- **How:** Keep both `model.safetensors` and `model-kvscales-mtp.safetensors` in the draft view. Uncalibrated E4M3 draft KV is rejected at startup.
- **Apply:** Pre-flight:
  ```bash
  for f in "$DRAFT/model.safetensors" "$DRAFT/model-kvscales-mtp.safetensors"; do [ -e "$f" ] || { echo "ERR missing $f"; exit 1; }; done
  ```
- **Measured here:** real translation AL 3.46–3.60 at c1 (two runs), pos1 77%.
- **Reference point (not our workload):** ReVolta test with the same NVFP4 target measured 62.5% MTP acceptance. Their test, different workload.

---

## 3. Speculative decoding

### 3.1 MTP5 with per-batch k schedule
- **Gain:** +16% c1 (per brief; baseline = MTP without per-batch schedule).
- **Why:** Per brief: k capped at 3 for batch ≥4, so pos 4–5 near-zero acceptance expected there.
- **How:** `[[1,3,5],[4,8,3],[9,16,3]]`: batch 1–3 → k=5; batch 4–8 → k=3; batch 9–16 → k=3.
- **Apply:** Keep `num_speculative_tokens` 5 as the max.

### 3.2 Tune on real text, not random tokens
- **Gain:** Avoids tuning k on fake acceptance.
- **Why:** `--dataset-name random` yields consecutive vocab IDs (gibberish). Acceptance on random: AL 2.33–2.75. Real translation: AL 3.46–3.60 at c1 (two runs). Bench also sends no temperature → generation_config default temp 1.0.
- **How:** Tune on `eval_translate.py`. Use random bench only for raw throughput.
- **Apply:** Report AL and tok/s from the same run.

### 3.3 DFlash-2 block-diffusion drafter: rejected
- **Gain:** None. −33% tok/s c1 translation vs MTP5 (74.7 vs 111 tok/s, same setup).
- **Why:** pos1 53%, AL 2.63, step 35 ms vs MTP 30 ms. Verify cost of rejected drafts dominates (brief).
- **How:** k=7 from block_size.
- **Apply:** Not in master. Stay on MTP.

### 3.4 N-gram lookup: ≈0 gain
- **Gain:** ≈0 measured.
- **Why:** Not analyzed further.
- **Apply:** Off.

### 3.5 Async scheduling ON
- **Gain:** +31% c1 vs OFF (OFF = −24%).
- **Why:** Not analyzed further; effect measured.
- **How:** Do not pass `--no-async-scheduling` with full NVLink.
- **Apply:** Keep ON.

---

## 4. KV cache and context

### 4.1 KV `auto` now; E4M3 with calibrated QSA scales rejected
- **Gain:** None measured. QSA E4M3 pack: KV tokens +3%, synth −3..−15%, translation −3..−19% (single run, section 7). Earlier estimate 931,100 vs 507,093 KV tokens (1.836×) not reproduced.
- **Why:** E4M3 halves KV bytes vs FP16. Needs 24 calibrated FP32 QSA K/V scales. Without scales, unit scales can saturate E4M3.
- **How:** `--kv-cache-dtype fp8_e4m3` + `VLLM_QWEN4EXP_QSA_E4M3_STRICT_SCALES=1`. Strict flag rejects startup on missing scales (no silent unit-scale fallback).
- **Apply:** Scale pack is bound to the exact base revision. Materializer checks base index SHA-256. Status: rejected (section 7).

### 4.2 max-model-len > prompt + max_tokens when thinking ON
- **Gain:** Avoids truncation.
- **Why:** Thinking tokens count against context (max_tokens 65536 needs max-model-len >65536).
- **How:** `--max-model-len 98304`.
- **Apply:** Rule: `max-model-len ≥ prompt + max_tokens + thinking margin`.

### 4.3 CPU KV offload, 48 GiB
- **Gain:** Extra cache beyond HBM. Measured effect: not in source notes.
- **Why:** Purpose per job config: tiered offload with LRU.
- **How:** `cpu_bytes_to_use` = 51539607552 B (= 48 GiB, verified by arithmetic). Mamba state slots reference 65536 tokens.
- **Apply:** Host RAM must cover 48 GiB per node. Check free RAM before serve.

---

## 5. Batching, scheduling, memory

### 5.1 max-num-seqs 16
- **Gain:** Matches c16 bench point. max-num-seqs 32 ties to c16, collapses at c32 (section 7).
- **Apply:** Keep 16.

### 5.2 Chunked prefill, 8192 batched tokens
- **Gain:** Not isolated in source notes.
- **How:** `--enable-chunked-prefill --max-num-batched-tokens 8192` with prefill pressure knobs as in master.
- **Apply:** 16384 rejected (section 7): c16 translation −16%, KV −28%. Default 8192 kept.

### 5.3 GPU memory utilization on shared nodes
- **Gain:** Avoids OOM against foreign jobs.
- **How:** `util = (min free GB − VRAM_MARGIN_GB) / total GB`, floor 0.01, abort if < 0.15. Shared-node default margin 10 GB (project config used 15). Dedicated node: 0.956.
- **Apply:** Never kill foreign processes.

### 5.4 Compile mode 3, FULL_AND_PIECEWISE
- **Gain:** Startup ~560 s with this config.
- **How:** `--compilation-config '{"mode": 3, "cudagraph_mode": "FULL_AND_PIECEWISE"}'`.
- **Apply:** Probe timeout ≥5400 s.

---

## 6. Pitfalls and decision matrix

### 6.1 LD_LIBRARY_PATH from CUDA devel image breaks cuBLAS
- **Symptom:** `CUBLAS_STATUS_INVALID_VALUE` on every fp16 GEMM.
- **Root cause:** Image sets `LD_LIBRARY_PATH=/usr/local/cuda/lib64`. Venv torch then loads system `libcublasLt` 12.9.
- **Fix:** `LD_LIBRARY_PATH=<venv>/lib/python3.X/site-packages/nvidia/cublas/lib` (X = venv minor).
- **Check:** `ldd <venv>/lib/python3.X/site-packages/torch/lib/libtorch_cuda.so | grep cublasLt` → must resolve into venv.

### 6.2 Structured output whitespace loop
- **Symptom:** `response_format` json_schema requests run to `max_tokens` on whitespace. ~1.5% of requests.
- **Root cause:** Grammar allows unbounded whitespace. Raising `max_tokens` does not help.
- **Fix:** `--structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'`. Backend must be explicit, else arg parse fails: "disable_any_whitespace is only supported for xgrammar and guidance backends".
- **Caveat:** Measured on vLLM 0.32.0rc1. Master omits the flag. Re-test on ReVolta before relying on the fix.
- **Dead field:** Per-request `disable_any_whitespace` / `whitespace_pattern` accepted but ignored on 0.32.

### 6.3 Acceptance looks wrong on random bench
- **Symptom:** AL 2.3–2.8 on random bench vs 3.46 real translation.
- **Root cause:** Random vocab IDs + temp 1.0 default. See 3.2.
- **Fix:** Tune on real eval. Set temperature explicitly.

### 6.4 Lowering temperature for speed
- **Symptom:** temp 0 gives +13% c1 / +23% c16 tok/s.
- **Root cause:** Quality drop: validation 12/18 vs 16/18 at temp 0.6.
- **Fix:** Keep temp 0.6.

### 6.5 Shared GPUs and locking
- **Symptom:** Serve dies mid-bench or OOM when another job shares GPUs.
- **Root cause:** Foreign jobs at 100% util. Image workload measured 0.10 vs 0.82 img/s on shared vs dedicated GPUs (8×). GPU lock is per node, not shared across nodes.
- **Fix:** `flock` on `$QW/gpu.lock` around serve + bench + eval. Before serve, the job waits until max `memory.used` < 500 MiB (warns after 600 s).

### 6.6 Container exec broken → NFS queue runner
- **Symptom:** `runai workspace exec|logs` → "token is malformed … RunAiClaims.aud" (cli 2.26.51).
- **Root cause:** Exec API auth error in CLI (observed 2026-12-07).
- **Fix:** Pod runs `bash <NFS>/runner.sh` polling a `queue/` dir on shared FS. Host sees neither pod processes nor pod GPUs; read logs from NFS files.
- **Pod notes:** `--run-as-uid` without passwd entry → `export USER LOGNAME HOME` (else getpwuid KeyError). `cuda:*-devel` image lacks python/git/curl → micromamba on NFS.

### 6.7 Expert parallel + custom all-reduce crash
- **Symptom:** Crash on startup.
- **Fix:** `--disable-custom-all-reduce`.
- **Scope:** Only if `--enable-expert-parallel` is used. Master does not.

### 6.8 Decision matrix

| Symptom | Root cause | Remediation (priority order) |
|---|---|---|
| `CUBLAS_STATUS_INVALID_VALUE` on fp16 GEMM | Image LD_LIBRARY_PATH loads system cublasLt | 1. Fix LD_LIBRARY_PATH (6.1). 2. Verify with ldd. |
| AWQ g32 at c16: 259 tok/s vs 416 NVFP4 | AWQ path collapse on SM70 | 1. Switch to NVFP4 (2.2). |
| Acceptance far below expected | Random bench data or temp default | 1. Tune on eval (3.2). 2. Set temp explicitly. |
| Requests run to max_tokens on whitespace | Grammar whitespace loop | 1. `disable_any_whitespace` (6.2). 2. Re-test on ReVolta. |
| Startup rejects draft KV | Missing `model-kvscales-mtp.safetensors` | 1. Re-materialize draft view (2.4). 2. Run pre-flight. |
| Serve dies mid-bench / OOM | Foreign job on same GPUs | 1. `gpu.lock`. 2. Lower util via margin formula (5.3). |
| Thinking output truncated | max-model-len ≤ prompt + max_tokens | 1. Raise max-model-len (4.2). |
| DFlash-2 slower than none | Verify cost of rejected drafts | 1. Remove DFlash-2 (3.3). 2. Stay on MTP5. |
| Startup exceeds probe timeout | Compile + cudagraph capture (~560 s) | 1. Probe timeout 5400 s. 2. Keep compile mode 3. |

---

## 7. Results: medians of 3-4 runs

Medians per variant. Run counts: base 3, KV float16 4, max-num-seqs 32 4, KV float16 + max-num-seqs 24 3. Benchmark noise on V100 ±10-20%: differences inside spread are not real. Base spread: synth c8 ±22, c16 ±22 tok/s; translation c8 ±76 tok/s. Deltas vs base in brackets.

| Variant (runs) | Synth c1 / c8 / c16 tok/s | Transl c1 / c8 / c16 tok/s | KV tokens | Mean AL |
|---|---|---|---|---|
| **Base** (3) | **138 / 437 / 540** | **111 / 372 / 416** | **917k** | **3.33** |
| KV float16 (4) | 127 / 399 / 485 (−8 / −9 / −10%) | 116 / 351 / 423 (+5 / −6 / +2%) | 633k (−31%) | 3.32 |
| max-num-seqs 32 (4) | 138 / 445 / 554 (0 / +2 / +3%); c24 415, c32 272 | 110 / 352 / 403 (−1 / −5 / −3%); c24 318, c32 332 | 925k (+1%) | 3.31 |
| KV float16 + max-num-seqs 24 (3) | 127 / 401 / 473 (−8 / −8 / −12%); c24 381 | 113 / 354 / 404 (+2 / −5 / −3%); c24 336 | 628k (−32%) | 3.59 |

Base = master config (section 9 master row uses the same medians).

**Verdict:**
- No variant beats base beyond noise. Keep base.
- Base config: NVFP4 target + MTP5 per-batch `[[1,3,5],[4,8,3],[9,16,3]]`, async scheduling ON, TP4 DCP2, `max-num-seqs` 16, KV dtype `auto`.
- max-num-seqs 32: ties base up to c16, collapses at c32 (synth 272, translation 332). Not adopted.
- KV float16: synth −8..−10%, KV capacity −31%, no gain. Rejected.
- KV float16 + max-num-seqs 24: synth −8..−12%, KV −32%. Rejected.

**Caveats:**
- Translation blocks logged rc=1 in bench wrapper while aggregate reported ok for all requests. Cause not found.
- Translation c8 deltas (−5..−6%) sit inside base translation c8 spread (±76 tok/s, about ±20%).
- Mean AL on 6-sample window: weak evidence. KV float16 + seqs24 AL 3.59 vs base 3.33 not treated as gain.
- Identical config measured 386 vs 423 tok/s c16 (noise).
- Translation repeat counts recorded as 6 / 12 samples; not disambiguated in source data.

**Single-run rejects (not re-run as medians):**

| Variant | Synth c1 / c8 / c16 | Transl c1 / c8 / c16 | KV tokens |
|---|---|---|---|
| k-tune `[[1,3,6],[4,8,4],[9,16,4]]` | −10 / −4 / −29% | −7 / +12 / −26% | −5% |
| QSA KV-scales pack (fp8_e4m3 KV) | −15 / −11 / −3% | −8 / −3 / −19% | +3% |
| max-num-batched-tokens 16384 | c16 +4% | c16 −16% | −28% |
| DCP1 | −21 / −26 / −18% | −9 / −30 / −35% | −27% |

- Rejected: DCP1, k-tune, QSA pack, max-num-batched-tokens 16384.
- 16k-prompt c1 92, c4 129 tok/s (max-num-batched-tokens 16384 run).

---

## 8. Bench and eval templates

### 8.1 Throughput (synthetic)

```bash
for pair in 1:4 8:16 16:32; do
  c=${pair%%:*}; np=${pair##*:}
  vllm bench serve --backend openai-chat --endpoint /v1/chat/completions \
    --host 127.0.0.1 --port 8097 --model Qwen3.8-Flash-Next-NVFP4 --tokenizer "$TARGET" \
    --dataset-name random --random-input-len 1024 --random-output-len 512 \
    --max-concurrency "$c" --num-prompts "$np" --ignore-eos > "bench_c$c.log" 2>&1
done
```

Grep: `Output token throughput`, `Mean TPOT`, `Mean TTFT`, `Failed requests`.

### 8.2 Translation (real text)

```bash
for c in 1 8 16; do
  python eval_translate.py --endpoint http://127.0.0.1:8097/v1 --model Qwen3.8-Flash-Next-NVFP4 \
    --scenes "$SCENES" --out "out/c${c}" --concurrency "$c" --repeat 6 \
    --max-tokens 16384 --temperature 0.6 \
    --extra-body '{"chat_template_kwargs":{"enable_thinking":false}}' > "out/c${c}.run.log" 2>&1
done
```

- Measured numbers use think OFF. Thinking ON needs max-model-len margin (4.2).
- Grep `^AGG` and `ok=` for aggregates.
- Start only after `/v1/models` responds.

### 8.3 Acceptance check

```bash
grep -Ei 'acceptance|SpecDecoding' serve.log | tail -n 6 | cut -c1-300
```

- Report AL per position (pos1 … pos5), not one number.

---

## 9. Results summary

| Config | Synth c1 / c8 / c16 tok/s | Transl c1 / c8 / c16 tok/s |
|---|---|---|
| ReVolta NVFP4 + MTP5 per-batch (master) | 138 / 437 / 540 | 111 / 372 / 416 |
| ReVolta AWQ g32 + MTP5 | n/a / n/a / 330 | 123 / 289 / 259 |
| 1Cat-vLLM NVFP4 | n/a | 86–93 (c1) |

- Per-batch MTP: +16% c1 (per brief).
- Async ON: +31% c1 vs OFF.
- Synth vs translation: different prompts; translation = think OFF.
- All translation numbers above: thinking OFF, temp 0.6. Thinking ON requires max-model-len > max_tokens (4.2).
