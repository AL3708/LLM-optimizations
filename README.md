# ⚡ LLM & HYBRID-MoE INFERENCE OPTIMIZATION PLAYBOOK (AI AGENT CONTEXT)
> **Target Hardware:** Low-VRAM GPU (8GB RTX 4060, Narrow PCIe 4.0 x8 Bus) + System RAM Offload + NVMe SSD.
> **Target Models:** Fine-Grained Hybrid MoE (`Qwen3.6-35B-A3B` / `Qwen3.8` / `Qwen4-35B-A3B`: 3x Gated DeltaNet : 1x Sparse Attention [QSA], 256 experts/layer, top-8 active, Shared Expert `ffn_shexp`, +20.5B PLE/Engram lookup shard).
> **Target Workload:** High-Throughput Repetitive Structured Extraction (JSON / Schema-Constrained Output).
> **Hierarchy:** Sorted from **Tier 1 (Universal Hardware/OS/Bus)** -> **Tier 7 (Weight Surgery, Kernel Patches & Agent Decision Tree)**.

---

## 🟢 TIER 1: HARDWARE BUS, OS, CPU & DRIVER TUNING (Universal, All Engines)

### 1.1 Disable CUDA System Memory Fallback (PCIe Thrashing Prevention)
- **Gain:** Prevents `90%` speed cliff (`55 tok/s` -> `4 tok/s` stall).
- **Why:** Narrow PCIe 4.0 x8 bus (~14.5 GB/s real bandwidth). OS/driver transparent VRAM paging thrashes PCIe bus on minor VRAM spikes.
- **How:** Forces hard VRAM boundary so the inference engine manages host/device memory explicitly without OS driver swap.
- **Apply:**
  - `NVIDIA Control Panel`: `Manage 3D Settings` -> `CUDA - Sysmem Fallback Policy` = `Prefer No System Fallback`.
  - `RustingStrata`: `--vram-margin 1024` (Windows) or `512` (Linux/Vulkan).

### 1.2 Pinned Host Memory for Direct Async DMA + PLE Shard Isolation
- **Gain:** `+25–45%` RAM->VRAM transfer speed; unblocks CPU threads during GPU DMA reads.
- **Why:** Default `mmap` prevents GPU DMA (`cudaMemcpyAsync`) from reading RAM directly, forcing CPU staging buffer copies.
- **How:** Locks routed expert pages in physical RAM (`mlock` / `HostAlloc`), allowing GPU Copy Engine to pull missed experts asynchronously in background while Tensor Cores compute current layer.
- **Apply:**
  - `llama.cpp`: `-lm mlock` or `-lm none` (`--no-mmap`). *(Critical Qwen4 Rule: Qwen4 has a 14–20GB 2nd shard `00002-of-00002.gguf` for PLE/Engram token lookups. If RAM < 48GB, do NOT `--no-mmap` the PLE shard; let PLE stream lazily via `mmap` from NVMe while pinning only MoE experts).*
  - `Strata / PolyStrata`: `STRATA_PIN_BY_NEED=1` (pins only hot/requested experts, bypassing Windows 50% RAM lock cap).
  - `RustingStrata`: `export STRATA_PRELOAD=1` (pre-faults GGUF pages into RAM cache at boot; pins MoE buffers while keeping PLE mapped).

### 1.3 Physical CPU Cores Only (No SMT/HT) + 2MB HugePages + PCIe ASPM Off
- **Gain:** `+15–25%` CPU MoE compute speed; `-90%` RAM TLB (Translation Lookaside Buffer) misses; zero PCIe wake-up lag.
- **Why:**
  1. CPU MoE (`cpu-share`) is memory-bandwidth bound, not compute-bound. HyperThreading/SMT threads thrash L3 cache and saturate the DDR4/DDR5 memory controller.
  2. Scanning 20GB of scattered experts in 4KB RAM pages causes constant CPU TLB misses.
  3. PCIe Active State Power Management (ASPM) puts PCIe lanes into micro-sleep between bursts, adding `50–200 µs` wake latency.
- **How:** Bind worker threads strictly to physical P-cores, allocate RAM in `2MB HugePages`, enable `Resizable BAR`, and disable PCIe power saving.
- **Apply:**
  - `CLI`: `-t <physical_P_cores_only>` (e.g., `-t 6` or `-t 8`, never logical thread count).
  - `Linux`: `sysctl -w vm.nr_hugepages=12288` | `Windows`: Enable *Lock pages in memory* (`secpol.msc`) + Power Plan -> `PCI Express -> Link State Power Management = Off`.

### 1.4 Backend Selection: NVRTC CUDA vs Vulkan vs cuBLAS
- **Gain:** `Vulkan` saves `+400–800 MB VRAM` context overhead; `NVRTC CUDA` delivers `100%` peak decode/sync speed.
- **Why:** `cuBLAS` runtime eats `0.6–1.2 GB VRAM` before loading tensors; `Vulkan` allocates only strict `DEVICE_LOCAL` buffers (~100 MB overhead).
- **How:** Vulkan uses `VK_NV_cooperative_matrix2` for Tensor Cores (`85–95%` raw CUDA speed, but fits ~600 MB more hot experts in 8GB VRAM). RustingStrata NVRTC compiles lightweight JIT `.cu` kernels (`sm_89`) with zero-sync host-mapped flags.
- **Apply:**
  - `RustingStrata`: `--backend cuda` (lowest CPU<->GPU latency) vs `--backend vulkan --vram-margin 512` (max free VRAM).
  - `llama.cpp`: Use `vulkan` build + increase `--moe-cache-mib` by `+500 MiB` (`3800` -> `4300`). Avoid `WebGPU/DirectML` (`-40%` speed).

---

## 🔵 TIER 2: PROMPT, PAYLOAD & CONSTRAINED DECODING ARCHITECTURE (Model/Engine Agnostic)

### 2.1 Positional Output Grammar (Pipe-Separated GBNF) & Lazy Grammar Masking
- **Gain:** `3.0x–3.5x` faster extraction per item; saves `~1 ms/token` CPU grammar overhead; stops syntax-expert switching.
- **Why:**
  1. In a 6-field JSON object, static keys/punctuation (`"tire_tread_mm":`) consume ~70% of generated tokens (35 tokens = 35 full 40-layer MoE passes). Raw values take only ~9 tokens.
  2. Standard GBNF masks all 152,000 Qwen vocabulary logits on CPU before every token.
- **How:**
  1. *Pipe-Separated GBNF:* Force model to output only raw positional values separated by `|` (`Michelin|205/55R16|2022|7.5|false`), then map `.split("|")` to JSON in host script (`0.01 ms`).
  2. *Jump-Forward (`llguidance`):* Auto-injects deterministic JSON key strings as a single prefill chunk instead of decoding token-by-token.
  3. *Lazy Grammar Masking (`RustingStrata PR #162`):* Samples greedy token on GPU first; evaluates full GBNF bitmask *only if* the greedy token violates grammar state.
- **Apply:**
  - `llama.cpp / RustingStrata`: Use GBNF `root ::= val "|" val "|" val` or `llguidance` + pre-fill assistant start with `{"`.

### 2.2 Semantic Queue Sorting / Prompt Clustering ("Sort Your Prompts")
- **Gain:** `-12% to -18%` unique RAM experts fetched; `+15–25%` VRAM LRU Hit Rate at zero engine cost.
- **Why:** Middle/deep MoE layers specialize lexically. Random input order (tractor tires -> alloy rims -> winter tires) flushes VRAM expert cache every request.
- **How:** Pre-sorts queued payloads by title/category/TF-IDF/light CPU embeddings (`0.05s` per 200 items) so consecutive requests reuse identical domain experts already resident in VRAM.
- **Apply:**
  - `Client Pipeline`: Cluster/sort batch of 100–500 inputs lexically or via TF-IDF before dispatching API requests.

### 2.3 Multi-Item Prompt Fusion & Parallel Continuous Batching
- **Gain:** `2.0x–4.0x` total throughput (`88–100+ tok/s` parallel; `150–250+ tok/s` in-context array with N-gram).
- **Why:** Single-item inference fetches RAM experts for 1 item at a time. Grouping $N$ items amortizes each RAM->VRAM expert read across all $N$ items in one step.
- **How:**
  1. *Prompt Fusion:* Pack 5 short inputs into 1 prompt requesting `[{"id":1,...}, ..., {"id":5,...}]`. Item #1 warms VRAM experts and populates context; items #2–#5 hit warm experts + trigger N-gram copy.
  2. *Server Parallelism:* Concurrent slots evaluate identical JSON schema steps together, reading each missed RAM expert once per step.
- **Apply:**
  - `RustingStrata (v1.4+)`: `rustingstrata serve --parallel 4` (or `16`).
  - `llama.cpp`: `-np 4 -cb -b 2048 -ub 512`.

### 2.4 "Router Anchor" Suffix, Thinking Isolation & Plain-Text Rule
- **Gain:** Stabilizes initial decode expert routing; prevents `<think>` + GBNF crashes; preserves `79%` N-gram hit rate.
- **Why:**
  1. In recurrent Gated DeltaNet (30/40 layers in Qwen3.6/4), final prompt tokens dictate the hidden state entering decode. Variable input endings randomize router selection.
  2. Unclosed `<think>` collides with strict `{` GBNF grammar.
  3. Double-escaped JSON string inputs (`\"`, `\n`) cause *JSON Escaping Collapse* (N-gram hit rate drops `79%` -> `11%`).
- **How:** Wrap raw unescaped input in tags followed by a fixed 25-token instruction suffix (*Router Anchor*) to unify hidden state right before `{`. Disable `<think>` for extraction.
- **Apply:**
  - `Prompt Layout`: `[INPUT]\n{raw_unescaped_text}\n[/INPUT]\nExtract parameters strictly matching schema. Output valid JSON starting with {:`
  - `llama.cpp`: `--reasoning-format none` + `"enable_thinking": false` (or `--reasoning-format deepseek` if thinking is required before JSON).

---

## 🟣 TIER 3: ENGINE SELECTION & TIERED MOE MEMORY MANAGEMENT

### 3.1 Engine Selection for Constrained JSON + Tiered MoE Cache
- **Gain:** `100%` valid JSON (eliminates HTTP 502 crashes) + `1.5x–2.0x` speedup over static `-ngl`.
- **Why:** `PolyStrata / original Strata` lacks logit-masking grammar (uses prompt injection + post-validation, failing on Q3/Q4 MoE + MTP). Legacy `llama.cpp -ngl` statically splits layers, leaving GPU idle during CPU layers.
- **How:** Pin all dense layers (DeltaNet, QSA, Shared Experts `ffn_shexp`) in VRAM (`-ngl 99`), place routed experts (`ffn_.*_exps`) in RAM (`-cmoe`), and use remaining VRAM (`3.2–4.3 GB`) as a dynamic **Hot Expert Cache (`ClassLRU`)** while CPU concurrently computes cache misses.
- **Apply:**
  - `RustingStrata (v1.4.6+)`: `rustingstrata update && rustingstrata calibrate --model m.gguf && rustingstrata serve --gpu --model m.gguf --kv turbo4`
  - `llama.cpp (b12191+)`: Auto-tune MoE cache & CPU share via script:
    `python3 scripts/moe-cache-tune.py --max-mib 4000 -- ./llama-server -m m.gguf -ngl 99 -cmoe`

### 3.2 High CPU-Share Eviction Shield & Asymmetric Micro-Batch (`-b 2048 -ub 512`)
- **Gain:** Prevents outlier/slang words from evicting core JSON experts; saves `~300 MB VRAM` compute buffer for extra experts.
- **Why:**
  1. Standard LRU evicts a warm resident expert whenever a rare word triggers a one-off cache miss.
  2. Setting `-ub 2048` allocates a huge VRAM compute scratchpad, stealing VRAM from the MoE cache.
- **How:**
  1. High `cpu-share` (`0.50`) computes sporadic missed experts on-the-fly on CPU in RAM *without* copying them over PCIe and *without* evicting resident VRAM experts. Also, `llama.cpp` MoE cache auto-bypasses batches `>32` tokens so prefill never pollutes decode VRAM cache.
  2. Setting logical batch `-b 2048` and physical micro-batch `-ub 512` shrinks the VRAM compute buffer while keeping fast chunked prefill.
- **Apply:**
  - `llama.cpp`: `--moe-cache-mib 3800 --moe-cache-cpu-share 0.50 -b 2048 -ub 512`.
  - `Strata / PolyStrata`: `"expert_profile_save": "olx.bin"` -> preload at boot via `--expert-profile olx.bin`.

### 3.3 Recurrent DeltaNet Slot Freezing (`--slot-save-path`)
- **Gain:** `0 ms` system prompt evaluation across all requests.
- **Why:** Re-evaluating a 1000-token system prompt + schema wastes recurrent DeltaNet state computation.
- **How:** Freezes recurrent DeltaNet state + KV cache in a persistent slot right after the system prompt; each new request evaluates only the 150-token item description.
- **Apply:**
  - `llama.cpp`: `--cache-reuse 64 --slot-save-path ./slots` + API `"id_slot": 0, "cache_prompt": true`.

---

## 🟠 TIER 4: SPECULATIVE DECODING CASCADES (Token-Level Lookahead)

### 4.1 Speculative Cascade: DFlash 2 + N-Gram Mod + Dynamic Lookup Cache
- **Gain:** `85–120+ tok/s` (`+53–80%` over standalone DFlash 2); `0 MB VRAM` cost for N-gram stack; `85–92%` expert lookahead accuracy.
- **Why:** Single-token decode is memory-bound by RAM expert fetches. Speculating $K$ future tokens lets the router compute the **Union of Experts** across all $K$ tokens and fetch missed weights in **one merged DMA transfer**.
- **How:** Stacks zero-weight RAM N-gram drafters on top of block-diffusion **DFlash 2** (`Pairwise Selector Head`, 570 MB in VRAM):
  1. `ngram-mod` (16MB shared RAM hash table) + `--lookup-cache-dynamic` draft 10–30 recurring JSON template/key tokens in `0.001 ms` on CPU.
  2. When N-gram confidence drops (novel values), **DFlash 2** drafts a coherent token block in `~1 ms` on GPU without touching RAM.
  3. Target 35B MoE model verifies the entire block in one pass, deduplicating shared expert transfers.
- **Apply (`llama.cpp b12191+`):**
  - *Qwen3.6 + DFlash 2 (No MTP):* `-md Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf -ngld 99 --spec-type draft-dflash,ngram-mod,ngram-map-k4v --lookup-cache-dynamic patterns.bin` (GGUF repos: `ethanwtodd` / `aminya`).
  - *Qwen4 (Built-in MTP + N-gram):* `--spec-type mtp,ngram-mod,ngram-map-k4v --lookup-cache-dynamic patterns.bin`.

### 4.2 Draft Block-Size Clamping for 8GB VRAM (`N = 4..5`)
- **Gain:** `+30–50%` higher real `tok/s` on 8GB VRAM vs unrestrained 8/16-token blocks.
- **Why:** Verifying 16 tokens at once activates the union of experts across 16 positions (up to `5x` more unique RAM experts per layer), choking PCIe 4.0 x8.
- **How:** Clamps verification block to `4–5 tokens` (`~85%` internal expert overlap) and reduces `--moe-cache-mib` by `600 MiB` (`3800` -> `3200`) to fit DFlash 2 in VRAM.
- **Apply:**
  - `llama.cpp`: `--spec-draft-n-max 5 --spec-draft-n-min 2 --moe-cache-mib 3200` *(replaces removed `--draft-max`)*.
  - `RustingStrata (v1.4.6+)`: `--draft-model Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf --mtp 4` *(single-stream only)*.

### 4.3 Unquantized `F16` KV-Cache for DFlash 2 Verification Accuracy
- **Gain:** `+10 percentage points` higher DFlash 2 Acceptance Rate (`79%` -> `89%`); `+15%` faster verification.
- **Why:** Quantizing KV-cache (`q8_0`/`q4_0`) causes logit drift between target model and DFlash 2 drafter, rejecting valid blocks early.
- **How:** Because Qwen3.6/Qwen4 use classic KV-cache in only 10 of 40 layers (1 in 4), running `F16` KV-cache at 8k–16k context uses minimal VRAM while maximizing draft acceptance.
- **Apply:**
  - `llama.cpp`: `-ctk f16 -ctv f16 -c 8192`.

---

## ⚡ TIER 5: CROSS-LAYER & INTRA-LAYER EXPERT PREFETCHING (Loading Layer L+1 During Layer L Compute)

### 5.1 Cross-Layer Hidden-State Lookahead (`Pre-Gated MoE` / `LES` / `FATE`)
- **Gain:** Hides `70–85%` of PCIe 4.0 x8 transfer latency; `+30–55%` single-stream decode tok/s.
- **Why:** Normally, layer $L+1$ router waits for layer $L$ FFN + layer $L+1$ Attention/DeltaNet to finish before fetching RAM experts. Due to residual connections ($h_{L+1} = h_L + \text{FFN}(h_L)$), consecutive hidden states have `>0.85` cosine similarity (naive previous-token guessing gets only `20.7%` hit rate, whereas cross-layer hidden-state projection gets `78–88%`).
- **How:**
  1. Right after layer $L$ Attention/DeltaNet finishes (before layer $L$ MoE FFN starts), multiply intermediate hidden state $h_L$ by layer $L+1$'s router matrix: $\hat{z}_{L+1} = h_L \cdot W_{\text{gate}}^{L+1}$ (`<0.01 ms`).
  2. Dispatch `cudaMemcpyAsync` on a dedicated **DMA Copy Stream** to load predicted missing layer $L+1$ experts from Pinned RAM into VRAM *while* the **Compute Stream** executes layer $L$ MoE FFN + layer $L+1$ DeltaNet/QSA.
- **Apply:**
  - `tc-mb/llama.cpp-omni`: Built-in **LES (Lookahead Expert Scheduling)** with `-lm mlock`.
  - `RustingStrata (v1.3.5+)`: Next-Layer Expert Prefetch active in prefill via `--chunk 512`.

### 5.2 Intra-Layer Split Execution: "Resident-First, DMA-In-Flight" (`Split-MoE Overlap`)
- **Gain:** Zero speculative misprediction waste (`100%` exact router knowledge); hides `1–2` expert transfers per layer for free.
- **Why:** Inside the *same* layer $L$, the router already knows the exact top-$k$ experts before any expert matrix multiplication begins.
- **How:** Splits layer $L$ MoE execution across parallel streams/devices:
  1. Router computes exact top-$k$ IDs for layer $L$ and checks the GPU-resident table (`0.005 ms`).
  2. **Stream A (GPU Compute):** Immediately launches CUDA kernels for the **Shared Expert (`ffn_shexp`)** + all **VRAM-Resident (Hit) Experts** (e.g., 4 of 5 experts).
  3. **Stream B (DMA Copy / CPU Hybrid):** Simultaneously fetches the **1–2 Missed Experts** from Pinned RAM via DMA (or computes them on CPU via `cpu-share`) *during* Stream A's execution, summing outputs at the layer barrier.
- **Apply:**
  - `RustingStrata`: Default in `--gpu` mode (concurrent GPU hot-expert compute + parallel CPU cold-expert compute).
  - `llama.cpp (b12191+)`: Active when combining `-cmoe --moe-cache-mib <N> --moe-cache-cpu-share 0.35 -lm mlock`.
  - `mbolt (`doramirdor/mbolt`)`: `MBOLT_PREFETCH=1` hooks `ffn_moe_topk-<layer>` node to trigger background reads at the exact microsecond router finishes.

### 5.3 Markov Co-Activation Transition Matrix (`MEP` / Cross-Layer Affinity Prefetch)
- **Gain:** Predicts layer $L+1$ and $L+2$ experts in `0.0001 ms` (table lookup, zero matrix math) with `~75–82%` accuracy on repetitive schemas.
- **Why:** In structured JSON extraction, expert activation follows fixed cross-layer pathways: activating Expert #42 in Layer $L$ almost always triggers Expert #19 in Layer $L+1$.
- **How:** Profiles a $40 \times 256 \times 256$ transition matrix $P(E_{L+1} = j \mid E_L = i)$ on domain prompts; as soon as Layer $L$ router selects top-$k$, prefetches correlated Layer $L+1$ experts via `cudaMemcpyAsync`.
- **Apply:**
  - `Strata`: Tracked under **MEP (Multi-Expert Prediction, Issue #5711)** + `--expert-profile`.

### 5.4 Double-Buffered "Ping-Pong" VRAM Staging Arena (Blueprint for AI Coding Agents)
- **Gain:** Prevents VRAM cache race conditions while prefetching Layer $L+1$ weights during Layer $L$ compute.
- **Why:** Overwriting a VRAM slot with Layer $L+1$'s expert while Layer $L$'s kernel is reading it corrupts outputs.
- **How (Kernel Pattern):** Allocate a `64 MiB` Ping-Pong scratchpad (`Buffer_Even` for layers $0,2,4...$, `Buffer_Odd` for layers $1,3,5...$). While `stream_compute` runs Layer $L$ on `Buffer_Even`, `stream_dma` copies Layer $L+1$ misses into `Buffer_Odd`, synced via `cudaEventRecord` + `cudaStreamWaitEvent`.

---

## 🔴 TIER 6: ROUTER INTERVENTION & EXPERT TAIL SUPPRESSION (MoE-Specific)

### 6.1 Runtime Top-K Router Truncation (`expert_used_count`)
- **Gain:** VRAM Cache Hit Rate jumps `~50%` -> `80–85%`; `+25–40%` tok/s; `-37%` matrix multiplications & PCIe reads.
- **Why:** **Routing Tail Thrashing:** In top-8 routing, experts #1–#4 carry `75–85%` softmax weight (core JSON syntax/logic, constant across items). Tail experts #5–#8 carry `1–3%` noise weight (triggered by typos/slang), causing constant VRAM cache misses and evictions.
- **How:** Overrides GGUF `expert_used_count` metadata at boot from `8` to `5` (or `4`). Qwen's `norm_topk_prob=true` automatically renormalizes remaining weights to `1.0` with zero extraction quality loss.
- **Apply (`llama.cpp`):**
  - Qwen3.6: `--override-kv qwen35moe.expert_used_count=int:5`
  - Qwen3.8: `--override-kv qwen4exp.expert_used_count=int:5`
  - Qwen4: `--override-kv qwen4moe.expert_used_count=int:5`

### 6.2 Conditional Route Tail Skip / Smart Expert Reduction (`SER`)
- **Gain:** Cuts `25–30%` of RAM/PCIe reads while keeping `95–98%` token identity.
- **Why:** Drops low-rank tail experts *only* when they miss VRAM, executing them for free when already resident in VRAM.
- **How:** If expert rank `#6..#8` (or weight $<0.05 \times w_{\max}$) is in VRAM, execute it; if in RAM, skip transfer and renormalize.
- **Apply:**
  - `Strata / PolyStrata`: `--tail-skip 6` or `STRATA_ROUTE_TAIL_SKIP=6`.
  - `ik_llama.cpp`: `-ser 5,1` (hard top-5) or `-ser 4,0.05` (dynamic threshold skip).

---

## ⚫ TIER 7: WEIGHT SURGERY, CO-ACTIVATION LAYOUT & KERNEL PATCHES

### 7.1 Asymmetric Expert Quantization + Domain `imatrix` (`DynaExq` / `GEMQ`)
- **Gain:** `2x more experts` fit in 8GB VRAM (`+40%` Hit Rate); `50%` smaller PCIe transfers on misses.
- **Why:** Reasoning/syntax lives in dense layers (DeltaNet/QSA), router (`ffn_gate_inp`), and shared experts (`ffn_shexp`, active 100% of tokens). Routed experts (`ffn_.*_exps`) activate on ~3% of tokens.
- **How:** Generate `--imatrix` on 200 domain texts; keep dense/shared tensors at `Q6_K`/`Q8_0` in VRAM, and quantize routed experts to `IQ3_XXS`, `Q2_K`, or `Q2_0`.
- **Apply (`llama.cpp`):**
  - `llama-imatrix -m model.gguf -f domain_ads.txt -o domain.imatrix`
  - `llama-quantize --imatrix domain.imatrix --tensor-type "ffn_.*_exps=iq3_xxs" --tensor-type "ffn_shexp=q6_k" model.gguf model-asym.gguf Q4_K_M`

### 7.2 Offline Training-Free Expert Pruning (`REAP` / `MAPLE`)
- **Gain:** Shrinks GGUF by `35–45%` (`21GB` -> `12GB`); VRAM Hit Rate exceeds `90%+` on 8GB GPU.
- **Why:** Out of 256 experts/layer, ~100 encode unrelated domains (poetry, chemistry) and never contribute to target JSON extraction.
- **How:** Permanently prunes 25–40% lowest-weighted experts per layer based on domain calibration (`Cerebras REAP`), restricting router to a compact 160-expert pool that mostly fits in 8GB VRAM.
- **Apply:**
  - Download `-REAP` GGUF variants or prune via `cerebras/reap` (`llm-compressor`) -> `convert_hf_to_gguf.py`.

### 7.3 Profile-Guided GGUF Co-Activation Tensor Reordering (`mbolt`)
- **Gain:** `+31% to +52%` decode tok/s; cuts I/O ops from `28,600` to `8,500` per token.
- **Why:** Co-activated domain experts are scattered randomly across the GGUF file, fragmenting RAM/DMA reads.
- **How:** Profiles 100 domain prompts, builds an expert co-activation matrix, and physically reorders expert tensors inside the GGUF file so co-activated experts sit in contiguous memory blocks for single-burst `pread`/DMA.
- **Apply:**
  - Reorder GGUF via `doramirdor/mbolt` (`llama.cpp #25779`) + run with `MBOLT_PREFETCH=1`.

### 7.4 Cache-Aware Routing Logit Bias & GPU-Graph LRU (`PR #29949`)
- **Gain:** `+25–35%` VRAM Hit Rate; eliminates `40` CPU<->GPU sync roundtrips per token.
- **Why:** Router often picks a cold RAM expert over a warm VRAM expert by a trivial margin (logit `2.41` vs `2.39`), and stalls waiting for CPU LRU table updates every layer.
- **How:**
  - *Logit Bias:* Patch router kernel to add constant bonus $\lambda \in [0.15, 0.25]$ to logits of VRAM-resident experts: $z_i^{\text{new}} = z_i + \lambda \cdot \mathbb{I}(i \in \text{VRAM})$.
  - *GPU-Graph LRU:* Move LRU state table into VRAM (`LRU_DECIDE` + `LRU_FILL` CUDA graph nodes) for zero-CPU-roundtrip cache management.
- **Apply:**
  - `llama.cpp` PR `#29949` (GPU-Graph LRU) / 10-line CUDA router bias patch in `ggml-cuda` or `RustingStrata`.

---

## 🖥️ OTHER HARDWARE

- [Tesla V100 (SM70) — vLLM/ReVolta MoE serving](V100-vLLM-ReVolta.md)

---

## 🧭 AI AGENT DIAGNOSTIC TELEMETRY & DECISION MATRIX

> **Telemetry Activation:** Run `GGML_MOE_POOL_STATS=1 ./llama-server ...` or `rustingstrata bench` to inspect runtime metrics.

| Observed Symptom / Metric | Root Cause Bottleneck | Immediate Agent Remediation (Priority Order) |
|---|---|---|
| **Speed drops from `50+ tok/s` to `<6 tok/s` mid-generation** | OS/Driver CUDA Sysmem Fallback triggered (VRAM overflow over PCIe x8). | **1.** Disable `CUDA Sysmem Fallback` in NVIDIA Driver (1.1).<br>**2.** Lower `--moe-cache-mib` by `300 MiB` or shrink `-ub 512` (3.2).<br>**3.** Switch to `--backend vulkan` to free `+600 MB VRAM` (1.4). |
| **HTTP 502 / Broken JSON / Truncated objects** | Post-hoc schema validation failure or `<think>` colliding with `{` grammar. | **1.** Switch from `PolyStrata` to `RustingStrata v1.4.6+` or `llama.cpp b12191+` (3.1).<br>**2.** Set `--reasoning-format none` (or `deepseek`) (2.4). |
| **`GGML_MOE_POOL_STATS` Hit Rate `< 65%` on similar tasks** | Routing Tail Thrashing (#5–#8 noise experts evicting core experts). | **1.** Add `--override-kv ...expert_used_count=int:5` (6.1).<br>**2.** Raise `--moe-cache-cpu-share 0.50` (3.2).<br>**3.** Add fixed 25-token *Router Anchor* suffix + sort queue (2.2, 2.4). |
| **DFlash 2 active, but speedup is `<1.2x` or slower than base** | Verification batch too wide (activating 5x RAM experts) or `q8_0` KV drift. | **1.** Clamp `--spec-draft-n-max 4` (or `5`) (4.2).<br>**2.** Change KV-cache from `q8_0` to `-ctk f16 -ctv f16` (4.3).<br>**3.** Stack `ngram-mod` on top of DFlash 2 (4.1). |
| **`ngram-mod` / Lookup Cache hit rate `< 15%` on JSON** | *JSON Escaping Collapse* from double-escaped input payloads (`\"`). | **1.** Pass raw unescaped plain-text inside `[INPUT]...[/INPUT]` tags (2.4).<br>**2.** Pack 5 items per prompt to trigger in-context N-gram copy (2.3). |
| **High CPU usage (`100%`), slow RAM expert evaluation** | SMT/HyperThreading cache thrashing + 4KB page TLB misses + `mmap` staging. | **1.** Set `-t` strictly to physical core count (1.3).<br>**2.** Add `-lm mlock` + enable OS `2MB HugePages` (1.2, 1.3). |

---

## 🏆 MASTER EXECUTION TEMPLATES (8GB VRAM + RAM OFFLOAD)

### Template 1: Ultimate Single-Stream Extraction (`llama.cpp b12191+` | `Qwen3.6` + `DFlash 2` + `N-Gram Stack` + `Top-5 MoE`)
```bash
GGML_MOE_POOL_STATS=1 ./llama-server \
  -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf \
  -md Qwen3.6-35B-A3B-DFlash2-Q8_0.gguf \
  -ngl 99 -ngld 99 -cmoe -lm mlock \
  --moe-cache-mib 3200 --moe-cache-cpu-share 0.50 \
  --override-kv qwen35moe.expert_used_count=int:5 \
  --spec-type draft-dflash,ngram-mod,ngram-map-k4v \
  --spec-draft-n-max 5 --spec-draft-n-min 2 \
  --lookup-cache-dynamic domain_patterns.bin \
  --slot-save-path ./slots --cache-reuse 64 \
  -fa on -ctk f16 -ctv f16 -c 8192 -b 2048 -ub 512 \
  --reasoning-format none --temp 0.0 -t 8
```

### Template 2: Ultimate Qwen4 Extraction (llama.cpp b12191+ | Qwen4-35B-A3B + MTP + N-Gram Stack + Top-5 MoE)
```bash
GGML_MOE_POOL_STATS=1 ./llama-server \
  -m Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  -ngl 99 -cmoe \
  --moe-cache-mib 3800 --moe-cache-cpu-share 0.50 \
  --override-kv qwen4moe.expert_used_count=int:5 \
  --spec-type mtp,ngram-mod,ngram-map-k4v \
  --spec-draft-n-max 3 --spec-draft-n-min 1 \
  --lookup-cache-dynamic domain_patterns.bin \
  --slot-save-path ./slots --cache-reuse 64 \
  -fa on -ctk f16 -ctv f16 -c 8192 -b 2048 -ub 512 \
  --reasoning-format none --temp 0.0 -t 8
```

### Template 3: Ultimate Multi-Stream Batching (RustingStrata v1.4.6+ | Qwen4-35B-A3B + 4x Parallel Shared Expert Reads)
```bash
export STRATA_PRELOAD=1
rustingstrata serve --gpu \
  --model Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf \
  --parallel 4 --chunk 512 --ctx 8192 \
  --kv turbo4 --vram-margin 1024
```
