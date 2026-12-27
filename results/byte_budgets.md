# Exact Byte-Level RV1103 RAM Budgets

Target SoC: **Rockchip RV1103G1** (Luckfox Pico Mini A)
- Total DDR2: `64.000 MiB`
- Hard resident AI RAM cap: **`13.500 MiB` (`14,155,776 B`)**
- Single-core CPU: ARMv7-A Cortex-A7 (`NEON`)
- Measured sequential microSD read speed on silicon: **`13.36 MB/s`**

> **Evaluation Scope:** No C99 LLM inference engine was executed on physical RV1103 silicon (the experiment stopped at the Stage B falsification gate prior to C99 porting). Memory tables below are exact tensor-level byte sums; SD swap and streaming times are **calculated** (`exact serialized bytes / 13.36 MB/s`).

---

## 1. Stage B Quantized RV1103 Stack (`12.537 MiB @ seq=256`)

This is the **only** configuration evaluated (via PC simulation on RTX 4050) in a quantized representation matching the `12.537 MiB` RV1103 budget (`W1.58A8` discrete `{-1, 0, +1}` trunk + per-row INT8 LoRA + Active-Vocab INT8 `lm_head` + `K8V4` KV cache).

Source: `scripts/05_stageB_specialists/eval_stageB_rv1103.py` (`compute_exact_ram`) and `results/eval_stageB_results_r8.json`.

| Component | Exact Bytes | MiB | Notes |
|---|---:|---:|---|
| 140× Dense 2D Trunk (`41,197,568` params, 5-trit `1.6 bpw`) | `8,239,577` | `7.858` | Packed 5 trits/byte (`unique(trits) ⊆ {-1,0,1}`) |
| Per-Row BitNet FP16 Scales (140 matrices) | `144,832` | `0.138` | `7.996 MiB` combined trunk + scales |
| `attn.gate_proj` FP16 (`81,920` w + `160` b) | `164,160` | `0.157` | Kept in FP16 |
| Non-ternary FP16 (`SubLN`, norms, `canon`, `value_residual`) + decode state | `479,756` | `0.458` | Includes Canon rolling window (`k-1=3`), AttnRes scratch |
| `K8V4` KV Cache @ `seq=256` (`L0_win=16`) | `976,000` | `0.931` | `16 + 19×256 = 4,880` token-layer slots |
| Layer-16 Router (FP16, `33,411` params) | `66,822` | `0.064` | 3-way classifier (`CHAT`, `READER`, `TECH`) |
| Active `r=8` INT8 LoRA Specialist | `1,364,224` | `1.301` | **Calculated** SD swap: `102.1 ms` |
| Active-Vocab `3,328` INT8 `lm_head` (`2560+512+256`) | `1,710,592` | `1.631` | `0` OOV across all held-out torture turns |
| **TOTAL @ `seq=256`** | **`13,145,963`** | **`12.537`** | **FIT (`+0.963 MiB` headroom vs `13.500 MiB`)** |

*Note on Stage B Pass 1 (FP16 LoRA reference on hard 5-trit trunk):* FP16 `r=8` LoRA = `2.322 MiB` (**calculated** SD swap: `182.2 ms`).

---

## 2. Evaluated PC Precision vs. Projected RV1103 Budget

| Architecture / Configuration | Evaluated Weight Precision & Size *(PC)* | Projected RV1103 Budget @ `seq=256` | Calculated SD I/O (`13.36 MB/s`) |
|---|---:|---:|---|
| Unpruned `Haidass-Chat-2.0-146M` (5-trit audit) | BF16 base + fake-quant `INT4` head/`K8V4` | `28.271 MiB` (**OVER**, `-14.771 MiB`) | `0.50–0.69 tok/s` *(calculated per-token stream)* |
| Monolithic SFT `PyraLM-50M` | **PC Unquantized:** FP32 (`~157.5 MiB` trunk / `~190 MiB` total, **OVER**) | *N/A (not quantized)* | N/A |
| `PyraLM-50M` BF16 + `r=8` INT8 LoRA (PoC v2, `P4`) | **PC Unquantized Trunk:** BF16 (`~78.7 MiB` trunk / `~95 MiB` total, **OVER**) | `12.342 MiB` *(projected if 5-trit)* | `102.1 ms` *(calculated swap)* |
| `PyraLM-50M` BF16 + `r=8` INT8 LoRA (PoC v2, `seq=512`) | **PC Unquantized Trunk:** BF16 (**OVER**) | `13.270 MiB` *(projected @ `seq=512`)* | `102.1 ms` *(calculated swap)* |
| **Stage B Full RV1103 Stack (`W1.58A8` + INT8 LoRA)** | **Quantized Match: `12.537 MiB`** | **`12.537 MiB` (FIT, `+0.963 MiB`)** | **`102.1 ms`** *(calculated swap)* |

---

## 3. Calculated Per-Query SD Swap vs. Per-Token Streaming

- **Calculated per-token streaming ceiling:** Reading a full `146M` trunk from a `13.36 MB/s` microSD card on every generated token bounds throughput to **`0.50–0.69 tok/s`** regardless of CPU/NPU compute speed.
- **Calculated per-query adapter swap:** Swapping a `1.301 MiB` `r=8` INT8 LoRA specialist **once per query** (only when the Layer-16 Router changes domain) calculates to **`102.1 ms`** amortized across the entire response, and `0.0 ms` on consecutive same-specialist turns (e.g., `T4 → T5`, `T1 → T2`, `Virgin Australia → Tomoaki Komorida`).
