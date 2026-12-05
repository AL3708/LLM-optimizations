# ⚡ LLM & MoE INFERENCE OPTIMIZATION PLAYBOOK (AI AGENT CONTEXT)
> **Scope:** Low-VRAM GPU (e.g., 8GB RTX 4060, PCIe 4.0 x8) + System RAM Offload | Fine-Grained Hybrid MoE (Qwen3.6 / Qwen4 35B-A3B: Gated DeltaNet + Sparse Attention + 256 experts + PLE/Engram) | High-Throughput Structured Extraction (JSON).
> **Ordering:** Sorted from **Tier 1 (Most Universal / Zero-Code)** $\rightarrow$ **Tier 6 (Deep Kernel / Weight Surgery)**.

---

## 🟢 TIER 1: OS, DRIVER & HARDWARE bus TUNING (Universal, All Engines/Models)

### 1.1 Disable CUDA System Memory Fallback
* **Gain:** Prevents catastrophic speed drop (`55 tok/s` $\rightarrow$ `4 tok/s` cliff).
* **Why:** Consumer GPUs (e.g., RTX 4060) often have narrow PCIe 4.0 x8 lanes. OS/driver implicit VRAM paging thrashes PCIe bus on VRAM spikes.
* **Mechanism:** Forces hard OOM or explicit engine-managed host-mapped memory instead of transparent driver paging.
* **Apply:**
  * `NVIDIA Control Panel` $\rightarrow$ `Manage 3D Settings` $\rightarrow$ `CUDA - Sysmem Fallback Policy` = `Prefer No System Fallback`.
  * `RustingStrata`: `--vram-margin 1024` (leaves safety headroom for OS/Display).

### 1.2 Pinned Host Memory for Direct Async DMA (Zero-Copy Staging)
* **Gain:** `+25–45%` RAM-to-VRAM transfer speed (~14.5 GB/s full PCIe x8 saturation); unblocks CPU threads.
* **Why:** Default `mmap` prevents GPU DMA controller (`cudaMemcpyAsync`) from reading RAM directly; forces CPU staging buffer copies.
* **Mechanism:** Locks expert pages in physical RAM (`mlock` / `HostAlloc`), enabling GPU Copy Engine to fetch missed experts asynchronously while Tensor Cores compute current layer.
* **Apply:**
  * `llama.cpp`: `-lm mlock` or `-lm none` (`--no-mmap`). *(Warning: on Qwen4 with 14GB PLE shard, keep `mmap` if RAM < 48GB so PLE streams lazily from NVMe).*
  * `Strata / PolyStrata`: `STRATA_PIN_BY_NEED=1` (bypasses Windows 50% RAM pinning limit by pinning only hot/requested experts) or `STRATA_PRELOAD=1`.
  * `RustingStrata`: `export STRATA_PRELOAD=1` (populates OS page cache at startup).

### 1.3 Backend Selection: NVRTC CUDA vs Vulkan vs cuBLAS
* **Gain:** Vulkan saves `400–800 MB VRAM` overhead; NVRTC CUDA gives `100%` peak decode/sync speed.
* **Why:** `cuBLAS` runtime context eats up to 1.2 GB VRAM before loading tensors. `Vulkan` allocates strict `DEVICE_LOCAL` buffers.
* **Mechanism:** Vulkan uses `VK_NV_cooperative_matrix2` for Tensor Cores with minimal driver footprint (~100 MB), freeing VRAM for extra MoE expert slots. CUDA NVRTC uses zero-sync host-mapped flags for lowest CPU$\leftrightarrow$GPU latency.
* **Apply:**
  * `RustingStrata`: `--backend cuda` (max speed) vs `--backend vulkan --vram-margin 512` (max free VRAM).
  * `llama.cpp`: Use `vulkan` build + increase `--moe-cache-mib` by `+500 MiB` (`3800` $\rightarrow$ `4300`). Avoid `WebGPU/DirectML` (-40% speed, no warp primitives).

---

## 🔵 TIER 2: PROMPT, PAYLOAD & DECODING ARCHITECTURE (Model/Engine Agnostic)

### 2.1 Positional Output Grammar (Pipe-Separated GBNF) instead of Raw JSON
* **Gain:** `3.0x–3.5x` faster extraction per item; less MoE expert switching.
* **Why:** Generating JSON keys (`"tire_tread_mm":`) wastes 70% of decode steps on static syntax. Each token requires 40 MoE layers.
* **Mechanism:** Forces model via GBNF grammar to output only raw values separated by `|` (`Michelin|205/55R16|2022|7.5|false` = 9 tokens vs 35 JSON tokens). Host script maps `.split("|")` to JSON in `0.01 ms`. Alternatively, use `llguidance` Jump-Forward to prefill static JSON keys in one step.
* **Apply:**
  * `llama.cpp / RustingStrata`: Pass custom GBNF grammar `root ::= val "|" val "|" val...` or enable `llguidance` constrained decoding.

### 2.2 Semantic Queue Sorting / Prompt Clustering ("Sort Your Prompts")
* **Gain:** `-12% to -18%` unique experts loaded from RAM; `+15–25%` VRAM LRU Hit Rate at zero engine cost.
* **Why:** Middle/deep MoE layers specialize lexically. Random task order (e.g., tractor tires $\rightarrow$ alloy rims $\rightarrow$ winter tires) flushes VRAM cache every request.
* **Mechanism:** Pre-sorts batch of $N$ incoming items by title/category/TF-IDF/light CPU embeddings before inference so consecutive requests reuse resident VRAM experts.
* **Apply:**
  * `Client/Pipeline`: Sort queue of 100–500 payloads by lexical/TF-IDF similarity prior to dispatching API requests.

### 2.3 Multi-Item Prompt Fusion (Array Batching in Single Context)
* **Gain:** `3x–4x` total throughput; `150–250+ tok/s` on items #2..#N when paired with N-gram speculation.
* **Why:** Single-item requests read RAM experts per item. Packing 5 items into 1 prompt amortizes PCIe transfers across all 5 items during prefill (`-ub 2048`).
* **Mechanism:** Item #1 warms up JSON syntax experts in VRAM and populates context window; items #2–#5 hit 100% warm VRAM experts and trigger in-context N-gram copy.
* **Apply:**
  * `Prompt`: Pack 5–10 short inputs $\rightarrow$ request `[{"id":1,...}, {"id":2,...}]`.
  * `Server Parallelism` (alternative): `rustingstrata serve --parallel 4` or `llama-server -np 4 -cb` (reads each missed expert from RAM once per step for all 4 concurrent streams; `+80–100%` throughput).

### 2.4 "Router Anchor" Suffix & Thinking Isolation for Hybrid DeltaNet
* **Gain:** Stabilizes initial decode expert selection; prevents GBNF + `<think>` syntax crashes.
* **Why:** In recurrent Gated DeltaNet layers (30/40 layers in Qwen3.6/4), final prompt tokens dictate the hidden state entering decode. Variable input endings randomize router logits. Also, `<think>` tags break strict `{` JSON grammars.
* **Mechanism:** Wraps variable input in tags, followed by a fixed 25-token instruction suffix (*Router Anchor*) to unify hidden state before `{`. Separates or disables `<think>` block.
* **Apply:**
  * `Prompt`: `[DATA]{variable_text}[/DATA]Fixed 25-token extraction instruction ending with JSON start:`
  * `llama.cpp`: `--reasoning-format deepseek` (activates JSON grammar only after `</think>`) or `--reasoning-format none` + `"enable_thinking": false` (fastest for simple extraction).
  * `Plain-Text Rule`: Never double-escape input as JSON string (`\"`), which collapses N-gram lookup hit rate from `79%` to `11%`.

---

## 🟣 TIER 3: ENGINE SELECTION & TIERED MOE MEMORY MANAGEMENT

### 3.1 Engine Choice for Constrained JSON + MoE Offload
* **Gain:** `100%` JSON schema compliance + `1.5x–2.0x` speedup over static layer split (`-ngl`).
* **Why:**
  * `PolyStrata / original Strata` crashes on JSON (HTTP 502 `structured_output_failed`) because it lacks logit-masking grammar (uses prompt injection + post-hoc server validation).
  * Legacy `llama.cpp` `-ngl` splits whole layers, leaving GPU idle during CPU layers.
* **Mechanism:** Keep all dense layers (DeltaNet, QSA, Shared Experts `ffn_shexp`) permanently in VRAM (`-ngl 99`), offload routed experts (`ffn_.*_exps`) to RAM, and allocate remaining VRAM as a dynamic **Hot Expert Cache (ClassLRU)** with concurrent CPU execution for cache misses.
* **Apply:**
  * `RustingStrata (v1.4.6+)`: Native GBNF logit masking + NVRTC tiered MoE cache. Auto-disables MTP/thinking during strict `json_schema`.
    `rustingstrata calibrate --model model.gguf && rustingstrata serve --gpu --model model.gguf --kv turbo4 --vram-margin 1024`
  * `llama.cpp (b12191+)`: Native GBNF/`llguidance` + GPU MoE Cache + CPU Share.
    `python3 scripts/moe-cache-tune.py --max-mib 4000 -- ./llama-server -m model.gguf -ngl 99 -cmoe`
    `./llama-server -m model.gguf -ngl 99 -cmoe --moe-cache-mib 3800 --moe-cache-cpu-share 0.35 -fa on -ub 2048 -b 2048`
  * `ik_llama.cpp`: Static CPU offload with repacked tensors (`iq4_ks_r4`) + fused MoE (`-fmoe`).

### 3.2 High CPU-Share Eviction Shield (Protecting Warm VRAM Experts)
* **Gain:** Prevents rare/slang words from evicting core JSON syntax experts from VRAM.
* **Why:** Standard LRU cache evicts a hot expert whenever a rare token triggers a cache miss.
* **Mechanism:** Setting high `cpu-share` (`0.50`) forces sporadic missed experts to be computed on-the-fly by the CPU in RAM without copying them over PCIe and without evicting resident VRAM experts. In `llama.cpp`, MoE cache also auto-bypasses batches $>32$ tokens so prompt prefill never pollutes decode VRAM cache.
* **Apply:**
  * `llama.cpp`: `--moe-cache-cpu-share 0.50` (tune between `0.25` and `0.65`).
  * `Strata / PolyStrata`: Save warm expert set via `"expert_profile_save": "profile.bin"` $\rightarrow$ preload at boot with `--expert-profile profile.bin`.

### 3.3 Recurrent DeltaNet Slot Freezing & Next-Layer Prefill Prefetch
* **Gain:** `0 ms` system prompt evaluation; `+35%` prefill speed on variable descriptions.
* **Why:** Recomputing 1000-token system prompt + schema wastes DeltaNet recurrent state computation.
* **Mechanism:** Freezes recurrent DeltaNet state + KV cache in a persistent slot after system prompt; prefetches layer $L+1$ cold experts asynchronously during layer $L$ prefill.
* **Apply:**
  * `llama.cpp`: `--cache-reuse 64 --slot-save-path ./slots` + pass `"id_slot": 0, "cache_prompt": true` in API payload. (Avoid `-pw 1` on sparse MoE).
  * `RustingStrata`: `--chunk 512` (enables Next-Layer Expert Prefetch during chunked prefill).

---

## 🟠 TIER 4: SPECULATIVE DECODING & EXPERT LOOKAHEAD (Hiding RAM Latency)

### 4.1 Speculative Cascade: DFlash 2 + N-Gram Mod + Dynamic Lookup Cache
* **Gain:** `85–120+ tok/s` (`+53–80%` over standalone DFlash 2); `0 MB VRAM` cost for N-gram layer.
* **Why:** Single-token decode is memory-bound by RAM expert fetches. Speculating $K$ tokens allows the router to compute the **Union of Experts** across all $K$ tokens and fetch missed weights in **one merged DMA transfer**.
* **Mechanism:**
  1. `ngram-mod` & `ngram-map-k4v` (16 MB RAM hash table shared across requests) + `--lookup-cache-dynamic` instantly draft 10–30 recurring JSON template tokens in `0.001 ms` on CPU.
  2. On novel values, fallback triggers **DFlash 2** (`Pairwise Selector Head` block-diffusion drafter, 570 MB in VRAM), drafting 4–6 coherent tokens in `~1 ms`.
  3. Target 35B model verifies the whole block in a single forward pass.
* **Apply (`llama.cpp b12191+` with `Qwen3.6-35B-A3B`):**
  * `-- md Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf -ngld 99`
  * `--spec-type draft-dflash,ngram-mod,ngram-map-k4v`
  * `-- lookup-cache-dynamic patterns.bin`
  * *(Note: For `Qwen4-35B-A3B`, DFlash 2 checkpoint is not yet released; stack native MTP instead: `--spec-type mtp,ngram-mod,ngram-map-k4v`).*

### 4.2 Draft Block-Size Clamping for 8GB VRAM (`N = 4..5`)
* **Gain:** `+30–50%` higher real `tok/s` on 8GB VRAM compared to full 16-token DFlash blocks.
* **Why:** Verifying 16 tokens simultaneously activates the union of experts across 16 positions (up to $5\times$ more unique RAM experts per layer), saturating PCIe 4.0 x8.
* **Mechanism:** Clamping draft verification to `4–5 tokens` keeps expert overlap inside the block at `~85%` while deducting 600 MB from `--moe-cache-mib` to fit the DFlash 2 drafter in VRAM.
* **Apply:**
  * `llama.cpp`: `--spec-draft-n-max 5 --spec-draft-n-min 2 --moe-cache-mib 3200` *(replaces deprecated `--draft-max`)*.
  * `RustingStrata (v1.4.6+)`: `--draft-model Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf --mtp 4` *(single-stream only, do not combine with `--parallel`)*.

### 4.3 Unquantized `F16` KV-Cache for High Speculative Acceptance
* **Gain:** `+10 percentage points` higher DFlash 2 Acceptance Rate (`79%` $\rightarrow$ `89%`); `+15%` faster verification.
* **Why:** Quantizing KV-cache to `q8_0` or `q4_0` introduces logit drift between target model and DFlash 2 verifier, causing premature block rejections.
* **Mechanism:** In Qwen3.6 / Qwen4 (3x DeltaNet : 1x QSA), only 10 out of 40 layers use KV-cache. Running `F16` KV-cache at 8k–16k context costs negligible VRAM while maximizing draft acceptance.
* **Apply:**
  * `llama.cpp`: `-ctk f16 -ctv f16 -c 8192` (when using DFlash 2).

---

## 🔴 TIER 5: ROUTER INTERVENTION & EXPERT TAIL SUPPRESSION (MoE-Specific)

### 5.1 Runtime Top-K Router Truncation (`expert_used_count`)
* **Gain:** VRAM Cache Hit Rate jumps from `~50%` to `80–85%`; `+25–40%` tok/s; `-37%` matrix multiplications.
* **Why:** **Routing Tail Thrashing:** In top-8 routing, experts #1–#4 hold `75–85%` softmax weight (task/JSON structure, constant across ads). Experts #5–#8 hold `1–3%` noise weight (triggered by typos/slang), causing constant VRAM cache misses and evictions.
* **Mechanism:** Overrides GGUF metadata at boot to force top-5 (or top-4/6) routing. Because Qwen MoE uses `norm_topk_prob=true`, remaining expert weights automatically renormalize to `1.0` without accuracy loss on extraction tasks.
* **Apply:**
  * `llama.cpp`:
    * Qwen3.6: `--override-kv qwen35moe.expert_used_count=int:5`
    * Qwen3.8: `--override-kv qwen4exp.expert_used_count=int:5`
    * Qwen4: `--override-kv qwen4moe.expert_used_count=int:5`

### 5.2 Conditional Route Tail Skip / Smart Expert Reduction (`SER`)
* **Gain:** Cuts `25–30%` of PCIe/RAM reads while retaining `95–98%` token identity.
* **Why:** Hard truncation drops tail experts even when they happen to be in VRAM. Conditional skipping drops them *only* on a VRAM miss.
* **Mechanism:** If tail expert (#6–#8) or low-weight expert ($<5\%$ of max router weight) is resident in VRAM, execute it; if in RAM, skip it and renormalize.
* **Apply:**
  * `Strata / PolyStrata`: `--tail-skip 6` or `STRATA_ROUTE_TAIL_SKIP=6`.
  * `ik_llama.cpp`: `-ser 5,1` (hard top-5) or `-ser 4,0.05` (drop tail experts with weight $<0.05 \times w_{\max}$).

---

## ⚫ TIER 6: WEIGHT SURGERY, CO-ACTIVATION LAYOUT & KERNEL PATCHES

### 6.1 Asymmetric Expert Quantization + Domain `imatrix` (`DynaExq` / `GEMQ`)
* **Gain:** `2x more experts` fit in 8GB VRAM (`+40%` Hit Rate); `50%` smaller PCIe transfers on misses.
* **Why:** Intelligence lives in dense attention/DeltaNet, router (`ffn_gate_inp`), and shared experts (`ffn_shexp` — active 100% of tokens). Routed experts (`ffn_.*_exps`) are active only 3% of the time.
* **Mechanism:** Calibrate `--imatrix` on 200 domain samples (e.g., OLX ads). Keep dense/shared layers at `Q6_K`/`Q8_0` (in VRAM) and compress routed experts to `IQ3_XXS`, `Q2_K`, or `Q2_0`.
* **Apply:**
  * `llama-imatrix -m model.gguf -f domain_samples.txt -o domain.imatrix`
  * `llama-quantize --imatrix domain.imatrix --tensor-type "ffn_.*_exps=iq3_xxs" --tensor-type "ffn_shexp=q6_k" model.gguf model-asym.gguf Q4_K_M`

### 6.2 Offline Expert Pruning (`REAP` / `MAPLE`)
* **Gain:** Shrinks GGUF by `35–45%`; VRAM Hit Rate exceeds `90%+` on 8GB GPU.
* **Why:** In 256-expert models, ~100 experts encode irrelevant domains (poetry, chemistry) and never contribute to JSON extraction.
* **Mechanism:** Training-free pruning (`Cerebras REAP`) removes 25–40% lowest-activation experts per layer based on domain calibration, forcing the router to choose from a compact 160-expert pool.
* **Apply:**
  * Use pre-pruned `REAP` GGUFs on HuggingFace or prune via `cerebras/reap` (`llm-compressor`) $\rightarrow$ `convert_hf_to_gguf.py`.

### 6.3 Profile-Guided GGUF Expert Reordering & Graph Prefetch (`mbolt` / `LES`)
* **Gain:** `+31% to +52%` decode tok/s; reduces disk/RAM I/O ops from `28,600` to `8,500` per token.
* **Why:** Co-activated experts for a specific task are scattered randomly across the GGUF file, fragmenting DMA/RAM reads.
* **Mechanism:**
  * `mbolt` profiles 100 domain prompts, computes expert co-activation matrix, physically reorders expert tensors inside the GGUF file into contiguous blocks, and hooks `ffn_moe_topk-<layer>` for merged multi-threaded prefetch.
  * `LES` (`llama.cpp-omni`) uses Cross-Layer Lookahead (multiplying layer $L$ hidden state by layer $L+1$ router matrix) to prefetch layer $L+1$ experts with `78–88%` accuracy.
* **Apply:**
  * `mbolt`: Reorder GGUF via `doramirdor/mbolt` + run with `MBOLT_PREFETCH=1`.

### 6.4 Cache-Aware Routing Logit Bias & GPU-Graph LRU
* **Gain:** `+25–35%` VRAM Hit Rate; eliminates `40` CPU$\leftrightarrow$GPU sync roundtrips per token.
* **Why:** Router often picks a non-resident RAM expert over a resident VRAM expert by a negligible margin (e.g., logit `2.41` vs `2.39`), and waits on CPU to manage LRU tables every layer.
* **Mechanism:**
  * **Logit Bias:** Add constant bonus $\lambda \in [0.15, 0.25]$ to router logits of currently VRAM-resident experts: $z_i' = z_i + \lambda \cdot \mathbb{I}(i \in \text{VRAM})$.
  * **GPU-Graph LRU:** Keep LRU table in VRAM (`LRU_DECIDE` + `LRU_FILL` CUDA nodes, `llama.cpp` PR #29949 / `RustingStrata` NVRTC) for zero-CPU-roundtrip cache management.

---

## 🏆 QUICK-REFERENCE MASTER TEMPLATES (COPY-PASTE)

### Template A: Maximum Single-Stream Speed (`llama.cpp b12191+` + `Qwen3.6` + `DFlash 2` + `N-Gram Stack`)
```bash
./llama-server \
  -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  -md Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf \
  -ngl 99 -ngld 99 -cmoe -lm mlock \
  --moe-cache-mib 3200 --moe-cache-cpu-share 0.50 \
  --override-kv qwen35moe.expert_used_count=int:5 \
  --spec-type draft-dflash,ngram-mod,ngram-map-k4v \
  --spec-draft-n-max 5 --spec-draft-n-min 2 \
  --lookup-cache-dynamic domain_patterns.bin \
  --slot-save-path ./slots --cache-reuse 64 \
  -fa on -ctk f16 -ctv f16 -c 8192 -ub 2048 -b 2048 \
  --reasoning-format none --temp 0.0 -t 8
