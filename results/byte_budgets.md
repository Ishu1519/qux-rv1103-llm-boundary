# Exact Byte-Level RV1103 RAM Budgets

Target SoC: **Rockchip RV1103G1** (Luckfox Pico Mini A)
- Total DDR2: `64.000 MiB`
- Hard resident AI RAM cap: **`13.500 MiB` (`14,155,776 B`)**
- Single-core CPU: ARMv7-A Cortex-A7 (`NEON`)
- Measured sequential microSD read speed: **`13.36 MB/s`**

---

## 1. Full 12.537 MiB RV1103 Stack (`PyraLM-50M` Stage A Hard 5-Trit + Stage B `r=8` INT8 LoRA)

Source: `scripts/05_stageB_specialists/eval_stageB_rv1103.py` (`compute_exact_ram`) and `results/eval_stageB_results_r8.json`.

| Component | Exact Bytes | MiB | Notes |
|---|---:|---:|---|
| 140× Dense 2D Trunk (`41,197,568` params, 5-trit `1.6 bpw`) | `8,239,577` | `7.858` | Packed 5 trits/byte (`unique(trits) ⊆ {-1,0,1}`) |
| Per-Row BitNet FP16 Scales (140 matrices) | `144,832` | `0.138` | `7.996 MiB` combined trunk + scales |
| `attn.gate_proj` FP16 (`81,920` w + `160` b) | `164,160` | `0.157` | Kept in FP16 |
| Non-ternary FP16 (`SubLN`, norms, `canon`, `value_residual`) + decode state | `479,756` | `0.458` | Includes Canon rolling window (`k-1=3`), AttnRes scratch |
| `K8V4` KV Cache @ `seq=256` (`L0_win=16`) | `976,000` | `0.931` | `16 + 19×256 = 4,880` token-layer slots |
| Layer-16 Router (FP16, `33,411` params) | `66,822` | `0.064` | 3-way classifier (`CHAT`, `READER`, `TECH`) |
| Active `r=8` INT8 LoRA Specialist | `1,364,224` | `1.301` | Swapped per query from SD in `102.1 ms` |
| Active-Vocab `3,328` INT8 `lm_head` (`2560+512+256`) | `1,710,592` | `1.631` | `0` OOV across all held-out torture turns |
| **TOTAL @ `seq=256`** | **`13,145,963`** | **`12.537`** | **FIT (`+0.963 MiB` headroom vs `13.500 MiB`)** |

*Note on Stage B Pass 1 (BF16/FP16 LoRA reference):* FP16 `r=8` LoRA = `2.322 MiB` (`182.2 ms` SD swap).

---

## 2. Candidate Comparison Summary

| Architecture / Configuration | Resident AI RAM | Headroom vs `13.500 MiB` | SD I/O Behavior (`13.36 MB/s`) |
|---|---:|---:|---|
| Unpruned `Haidass-Chat-2.0-146M` (5-trit audit) | `28.271 MiB` | **`-14.771 MiB` (OVER)** | Per-token SD streaming caps decode at **`0.50–0.69 tok/s`** |
| `PyraLM-50M` + `r=8` INT8 LoRA (PoC v2, `seq=256`) | `12.342 MiB` | `+1.158 MiB` (FIT) | Per-query adapter swap: **`102.1 ms`** |
| `PyraLM-50M` + `r=8` INT8 LoRA (PoC v2, `seq=512`) | `13.270 MiB` | `+0.230 MiB` (FIT) | Per-query adapter swap: **`102.1 ms`** |
| **Full RV1103 Stack (`Stage A` + `Stage B`, `seq=256`)** | **`12.537 MiB`** | **`+0.963 MiB` (FIT)** | Per-query adapter swap: **`102.1 ms`** |

---

## 3. Why Per-Query SD Swapping Beats Per-Token Weight Streaming

- Reading a full `146M` trunk from a `13.36 MB/s` microSD card on **every generated token** hard-bounds throughput to `0.50–0.69 tok/s` regardless of CPU/NPU compute speed.
- Swapping a `1.301 MiB` `r=8` INT8 LoRA specialist **once per query** (only when the Layer-16 Router changes domain) costs `102.1 ms` amortized across the entire response, and `0.0 ms` on consecutive same-specialist turns (e.g., `T4 → T5`, `T1 → T2`, `Virgin Australia → Tomoaki Komorida`).
