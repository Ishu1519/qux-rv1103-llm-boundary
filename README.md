# Empirical Memory and Capacity Boundaries of Sub-13.5 MiB Grounded Language Models on 64 MB Embedded Linux SoCs (Rockchip RV1103)

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Target: RV1103G1](https://img.shields.io/badge/SoC-Rockchip%20RV1103G1%20(64%20MiB)-orange)](#hardware-constraints--evaluation-protocol)
[![Budget: 13.5 MiB](https://img.shields.io/badge/Resident%20AI%20Cap-13.500%20MiB-red)](#master-results-table)
[![Hugging Face](https://img.shields.io/badge/Checkpoints-Hugging%20Face-yellow)](https://huggingface.co/Ishu1519/PyraLM-50M-W1.58A8-BitDistill-RV1103)

> I tried to fit a grounded chat model into a 13.5 MiB RAM budget for a 64 MB embedded Linux chip (Rockchip RV1103). In PC-simulated quantized evaluation, the memory budget fit (12.537 MiB), but the model passed only 5 of 10 targeted probes under this training recipe. As a result, in Project QUX the RV1103 handles vision and deterministic local cognition, while open-ended language runs on a separate host.

> **Pre-trained Checkpoints (Stage A `W1.58A8` hard 5-trit trunk, Stage B `r=8` LoRA specialists, Layer-16 Router):** https://huggingface.co/Ishu1519/PyraLM-50M-W1.58A8-BitDistill-RV1103

## Abstract

This repository presents a falsifiable **negative result study on sub-13.5 MiB edge LLM limits** for **Project QUX**, testing whether a grounded, multi-turn conversational language model can fit inside a **13.500 MiB (`14,155,776 B`)** resident AI RAM ceiling on a **64 MiB Rockchip RV1103G1** embedded Linux SoC (Luckfox Pico Mini A) with zero prompt templates, zero regex intent routers, and zero hardcoded reply fallbacks.

All accuracy and perplexity numbers below come from **PC-simulated quantized evaluation on an RTX 4050 GPU**; no C99 LLM inference engine was executed on physical RV1103 silicon because the study stopped at the Stage B falsification gate prior to C99 porting. Likewise, microSD swap and streaming numbers (`102.1 ms`, `0.50–0.69 tok/s`) are **calculated** from exact serialized byte counts divided by the measured `13.36 MB/s` RV1103 sequential microSD throughput, not end-to-end measured runtime latency.

Only the **Stage B stack** (`W1.58A8` discrete `{-1, 0, +1}` trunk + per-row INT8 `r=8` LoRA + Active-Vocab INT8 `lm_head` + `K8V4` KV cache) was evaluated in a quantized representation matching the **`12.537 MiB`** RV1103 budget (`+0.963 MiB` headroom vs `13.500 MiB` cap). Under this 1,000-step Stage A recipe and 10-probe evaluation, strict human-audited factual accuracy reached **`5/10`** (`6/10` automated keyword check), leaving open-ended grounded language below the project reliability target.

---

## Hardware Constraints & Evaluation Protocol

| Parameter | Value & Provenance |
|---|---|
| Target SoC | Rockchip **RV1103G1** (Luckfox Pico Mini A) |
| Total System RAM | `64.000 MiB` DDR2 |
| Hard Resident AI RAM Cap | **`13.500 MiB` (`14,155,776 B`)** |
| CPU | Single-core ARMv7-A Cortex-A7 (`NEON`) |
| Sequential microSD Read Speed | **`13.36 MB/s`** *(measured on RV1103 silicon)* |
| Evaluation Host (Simulation) | RTX 4050 Laptop GPU (`6 GB` VRAM, `< 3.5 GiB` reserved cap) |

**Strict Anti-Shortcut & Verification Rules:**
1. **Zero shortcuts:** No regex routers, keyword wrappers, or canned fallback replies. 100% of visible tokens come from greedy neural decoding (`do_sample=False`).
2. **Exact tensor byte accounting:** Every RAM claim is computed directly from `named_parameters()` / `safetensors` with tied weights deduplicated via `data_ptr()`—never approximated as `total_params / 5`.
3. **Strict decontamination:** Training datasets are regex-filtered to exclude all held-out evaluation entities (`led`, `room cooler`, `evaporation`, `wet pad`, `pwm`, `duty cycle`, `virgin australia`, `tomoaki`, `komorida`, `locker`, `brownout`, `esp32`), and `eos_token_id=1` is forbidden inside any prompt.
4. **KV-cache parity:** Verified `use_cache=True` matches `use_cache=False` logits (`max |Δlogits| < 1e-4`).
5. **10-Item Verbatim Greedy Torture Suite:**
   - **Dolly verbatim date checks (2):** `Virgin Australia` (`31 August 2000`), `Tomoaki Komorida` (`July 10, 1981`).
   - **8-turn unseen-card dialogue:** `T1` greeting (`hello`), `T2` user pushback, `T3` out-of-scope abstention (`locker number`), `T4` `led.txt` definition, `T5` `led.txt` 5V follow-up (tests Delta-Turn KV reuse), `T6` `room_cooler.txt` wet-pad evaporation, `T7` `dc_motor_pwm.txt` duty cycle / average voltage, `T8` ESP32 motor brownout troubleshooting (`[CARD: NONE]`).

---

## Master Results Table

*Note: All perplexity/accuracy rows are **PC-simulated evaluation (RTX 4050)**; SD swap/streaming rates are **calculated** (`serialized bytes / 13.36 MB/s`). Only **Stage B** was evaluated in a quantized representation matching the `12.537 MiB` RV1103 budget.*

| Configuration | Evaluated Weight Precision & Size *(PC)* | Projected RV1103 Budget @ `seq=256` | Calculated SD I/O (`13.36 MB/s`) | Router Acc *(PC)* | Verbatim Pass *(PC)* | Finding |
|---|---|---|---|---:|---:|---|
| Unpruned `Haidass-Chat-2.0-146M` | BF16 base + fake-quant `INT4` head/`K8V4` audit | `28.271 MiB` (**OVER**, `-14.771 MiB`) | `0.50–0.69 tok/s` *(per-token stream)* | N/A | Fail (`INT4` head + `K8V4`) | Exceeds `13.500 MiB` cap; calculated SD streaming `< 0.7 tok/s` |
| Monolithic SFT `PyraLM-50M` | **PC Unquantized Baseline:** FP32 (`~157.5 MiB` trunk / `~190 MiB` total, **OVER**) | *N/A (not quantized)* | N/A | N/A | **`0/10`** | Gradient interference + `T1` early EOS collapse |
| `PyraLM-50M` BF16 Trunk + `r=8` INT8 LoRA (PoC v2, `P4`) | **PC Unquantized Trunk Baseline:** BF16 (`~78.7 MiB` trunk / `~95 MiB` total, **OVER**) | `12.342 MiB` *(projected if 5-trit)* | `102.1 ms` *(calculated swap)* | `10/10` (`98.33%` val) | Partial (`T4/T5/T8` errors) | Zero INT8 LoRA collapse; `0` OOV on `Active-Vocab INT8` |
| `PyraLM-50M` Naive PTQ 5-Trit (PoC v2, `P5`) | Simulated discrete 5-trit PTQ (`12.342 MiB` eq.) | `12.342 MiB` | `102.1 ms` *(calculated swap)* | `5/10` | **`0/10`** (collapse) | Naive absmean PTQ destroys logits (`oov=23/34` on Dolly) |
| **Stage B Full RV1103 Stack (`Stage A` `W1.58A8` + `r=8` INT8 LoRA, `P2`)** | **Quantized Match:** discrete `{-1,0,+1}` trunk + INT8 LoRA + Active INT8 + `K8V4` (**`12.537 MiB`**) | **`12.537 MiB` (FIT, `+0.963 MiB`)** | **`102.1 ms`** *(calculated swap)* | **`9/10`** (`99.58%` val) | **`5/10` strict** (`6/10` auto\*) | `T6` misrouted, `T5`/`T7` incomplete, `T8` garbled (`100 nFlow`) |

*\*In `results/eval_stageB_results_r8.json`, automated keyword `p2_checks` marked `T8` `true` (`6/10`), but verbatim inspection shows garbled phrasing (`"100 nFlow reset-causeers"`). Strict human-audited factual accuracy is **`5/10`**.*

---

## Stage A `W1.58A8` BitDistill Recovery Curve (`PyraLM-50M`, `41,197,568` Params)

PC-simulated QAT (RTX 4050, peak CUDA reserved **`1.723 GiB`**): quantized `140` linear matrices (`attn.{q,k,v,o}_proj`, `mlp.{gate,up,down}_proj` across 20 layers) to symmetric per-row absmean ternary `{-1, 0, +1}` with STE and frozen BF16 teacher KL distillation (`best_step=1000`).

| Step | `edu_ce` | `edu_kl` | `pas_ce` | `pas_kl` | `avg_kl` |
|---:|---:|---:|---:|---:|---:|
| Teacher (BF16) | `3.0035` | `0.0000` | `2.9114` | `0.0000` | `0.0000` |
| `0` (`SubLN w=1.0`, `λ=0`) | `3.0035` | — | `2.9115` | — | — |
| `0` (`λ=1`, pre-QAT) | `9.4169` | `6.4192` | `9.4374` | `6.5444` | **`6.4818`** |
| `200` | `3.9734` | `1.0254` | `3.8205` | `0.9845` | `1.0049` |
| `400` | `3.6248` | `0.6794` | `3.4839` | `0.6594` | `0.6694` |
| `600` | `3.5196` | `0.5755` | `3.3839` | `0.5635` | `0.5695` |
| `800` | `3.4287` | `0.4938` | `3.2919` | `0.4819` | `0.4878` |
| **`1000` (best)** | **`3.3944`** | **`0.4547`** | **`3.2528`** | **`0.4404`** | **`0.4475`** |

Reloading the packed discrete hard-trit checkpoint (`unique(trits) ⊆ {-1, 0, +1}`) in Mode 3 on PC yielded `pas_ce = 3.2571` (`+0.3457` vs teacher) and Layer-16 cosine similarity **`0.8956`**. Both Dolly dates (`31 August 2000`, `July 10, 1981`) remained verbatim intact in the base trunk.

---

## Key Engineering Findings

1. **`SubLN w=1.0` eliminates `Peri-LN` Step-0 shock:** Standard per-channel `SubLN` initialization (`sqrt(E[x_c^2])`) tripped **`+3.024 / +3.026` nats** Step-0 loss spikes because `PyraLM-50M`'s `Peri-LN` creates extreme channel RMS skew (`9.9×` on `layers.19.mlp.down_proj`, **`16.1×`** on `layers.0.mlp.down_proj`). Initializing `SubLN.weight = 1.0` produced an exact identity at Step 0 (`Δ = +0.0000004` on `edu_ce`, `+0.000149` on `pas_ce`).
2. **`eos_token_id=1` `doc_masking` trap:** `PyraLM-50M` resets document attention masks on `eos_token_id=1`. Placing `EOS` between conversation turns blinds multi-turn history; emitting `EOS` strictly once at sequence end (stopping on `"\nUser:"` at inference) restores multi-turn grounding.
3. **`Delta-Turn KV` reuse works across multi-turn follow-ups:** On `T5`, **`187/238` prompt tokens** were reused directly from the `T4` KV cache with **`0.0 ms`** adapter swap overhead.
4. **`Active-Vocab INT8` `lm_head` achieves `0` OOV in `1.631 MiB`:** Combining `2,560` core tokens + `512` specialist tokens + up to `256` dynamic prompt tokens (`≤ 3,328` rows; peak `3,106` observed) eliminated full-vocabulary SD scans with **zero OOV** on every held-out torture turn.
5. **Calculated per-query SD swapping vs. per-token streaming:** Divided by the measured `13.36 MB/s` sequential RV1103 microSD throughput, streaming a `146M` trunk per token is bounded at **`0.50–0.69 tok/s`**, whereas swapping a `1.301 MiB` `r=8` INT8 LoRA specialist **once per query** calculates to **`102.1 ms`** amortized across the entire reply (`0.0 ms` on same-specialist turns).
6. **Below target under this recipe:** Even after recovering Stage A KL from `6.4818 → 0.4475` and reaching `99.58%` router validation accuracy, the `7.996 MiB` hard 5-trit `50M` trunk + `r=8` LoRA **did not reach the reliability target under this 1,000-step Stage A recipe and 10-probe evaluation** (`5/10` strict factual pass).

---

## Limitations

- **Unconverged Stage A QAT horizon:** `avg_kl` was still declining at step `1,000` (`0.4878 → 0.4475` from step `800` to `1,000`). Longer QAT schedules, alternative ternary recipes, or different base architectures were not tested here.
- **Small diagnostic suite:** The held-out torture suite consists of **`10` targeted probes** (2 Dolly date checks + 8 multi-turn dialogue/card/troubleshooting turns); it is a falsification gate, not a broad NLP benchmark.
- **No on-chip LLM runtime execution:** No C99 LLM inference engine was executed on physical RV1103 silicon. Memory budgets are exact tensor-level sums and SD I/O times are calculated from measured `13.36 MB/s` sequential reads; all model outputs come from PC-simulated evaluation on an RTX 4050.

---

## Architectural Conclusion in Project QUX

This negative result led directly to Project QUX's current hardware split:
- **RV1103G1 (`0.5 TOPS` INT8 NPU + `64 MiB` DDR2):** Handles real-time vision (`SC3336` camera) and deterministic local cognition.
- **ESP32-S3:** Handles low-latency reflexes, audio I/O, and hardware safety interlocks.
- **Separate Host:** Handles open-ended language generation outside the `13.500 MiB` RV1103 envelope.

### Next Direction

Rather than continuing to force open-ended language modeling into a 13.5 MiB budget on the RV1103, these empirical boundaries directly motivate our production robotics architecture in **QUX-OS** (https://github.com/Ishu1519/QUX-OS). In QUX-OS, the 64 MB RV1103G1 runs deterministic C99 orchestration, persistent memory, lightweight neuro-symbolic/VSA processing, and NPU vision alongside an ESP32-S3 real-time spinal cord, while open-ended language runs on a separate host.

---

## Repository Structure

```text
qux-rv1103-llm-boundary/
├── README.md
├── CITATION.cff                             # Citation metadata (v1.0.1)
├── LICENSE                                  # MIT
├── .gitignore
├── requirements.txt                         # Minimal exact Python dependencies
├── scripts/
│   ├── 01_audit_pyralm50m.py                # Tensor-by-tensor RV1103 RAM & cache audit
│   ├── 02_sft_pyralm50m_monolithic.py       # Monolithic FP32-master SFT baseline (0/10)
│   ├── 03_audit_haidass146m_quant.py        # Haidass-146M quantization & SD I/O audit
│   ├── 04_stageA_bitdistill/
│   │   ├── train_stageA_bitdistill.py       # BitDistill W1.58A8 QAT + SubLN w=1.0 fix
│   │   └── eval_stageA_hard_trit.py         # Discrete packed 5-trit evaluator
│   └── 05_stageB_specialists/
│       ├── build_datasets_stageB.py         # Leak-filtered specialist & router datasets
│       ├── train_stageB_specialists.py      # r=8 LoRA specialists + Layer-16 Router
│       └── eval_stageB_rv1103.py            # End-to-end 12.537 MiB stack evaluator
├── results/
│   ├── byte_budgets.md                      # Exact byte-level RV1103 memory accounting
│   ├── verbatim_transcripts.md              # Raw greedy outputs (Stage A & Stage B)
│   ├── stageA_summary.json                  # Step 0..1000 KL/CE recovery curve
│   ├── eval_stageA_results.json             # Discrete Mode 1/2/3 hard-trit eval
│   ├── stageB_train_summary.json            # Specialist val CE & router CM
│   ├── eval_stageB_results_r8.json          # Full P1/P2/P3 torture results
│   └── poc_v2_train_summary_r8.json         # BF16-trunk PoC v2 training summary
└── report/
    └── technical_report.tex                 # 2-column IEEE-style LaTeX paper (Overleaf-ready)
```

*(Large binary checkpoints `*.pt`, datasets `*.jsonl`, and HuggingFace caches are excluded via `.gitignore`.)*
