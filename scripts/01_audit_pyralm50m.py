#!/usr/bin/env python3
"""Zero-training RV1103 RAM, KV-cache parity, and base-completion audit for EmotionMachine/PyraLM-50M.

Follows QUX_workspace/.antigravityrules:
  - Zero training, zero shortcuts, zero post-processing.
  - Exact byte-level RAM audit directly from config.json + safetensors (deduped via data_ptr()).
  - Reports 5-trit (1.6 bpw) + BitNet per-row FP16 + group-64 FP16 scales AND 2.25 bpw codebook estimate.
  - Reports native 8Q/2KV GQA KV cache (FP16, INT8, K8V4 0.75 B/elem) at seq=256, 512, 1024
    plus Canon rolling state (k-1=3) and Block AttnRes (size=4) scratch.
  - Verifies use_cache=True vs use_cache=False parity (max|dlogits| < 1e-4) in FP32.
  - Runs greedy plain text-completion probes (no chat template, max_new_tokens=64).
"""

from __future__ import annotations

import glob
import json
import math
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
HELDOUT = ROOT / "cards" / "heldout"
REPO = "EmotionMachine/PyraLM-50M"
CAP_MIB = 13.5

DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4, "I64": 8, "U64": 8, "F64": 8,
}


def mib(b: float) -> str:
    return f"{b / (1024 ** 2):.3f} MiB"


def prod(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def classify_tensor(name: str, shape: tuple[int, ...]) -> str:
    ln = name.lower()
    if ln.endswith("embed_tokens.weight") or ln == "model.embed_tokens.weight":
        return "sparse_embed"
    if ln.endswith("lm_head.weight"):
        return "sparse_lm_head"
    if "depth_queries" in ln:
        # 40 x 512 depth-attention query vectors (Block AttnRes)
        return "non_tern_depth_queries"
    if "canon_" in ln:
        return "non_tern_canon_conv"
    if "v_res_gate" in ln:
        return "non_tern_v_res_gate"
    if "unet_skip_alphas" in ln or "token_smear" in ln:
        return "non_tern_misc"
    if "norm" in ln or len(shape) <= 1:
        return "non_tern_norm_bias"
    if len(shape) == 2:
        if ".attn.gate_proj." in ln:
            return "dense_2d_attn_gate"
        if ".attn." in ln:
            return "dense_2d_attn"
        if ".mlp." in ln:
            return "dense_2d_mlp"
        return "dense_2d_other"
    return "other"


def suffix(name: str) -> str:
    if name.startswith("model.layers."):
        return ".".join(name.split(".")[3:])
    return name


def audit_ram(model: Any) -> None:
    snap = Path(snapshot_download(
        REPO,
        allow_patterns=["config.json", "generation_config.json", "*.safetensors"],
    ))
    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    print("\n============================================================")
    print("PART 1: EXACT TENSOR-BY-TENSOR RV1103 RAM BREAKDOWN")
    print("============================================================")
    print("config.json key fields:", json.dumps({
        k: cfg.get(k) for k in (
            "n_layer", "d_model", "n_head", "n_kv_head", "head_dim",
            "vocab_size", "max_seq_len", "ffn_by_layer", "canon_a", "canon_c",
            "canon_kernel", "block_attnres_size", "layer0_window",
            "headwise_gate", "qk_norm", "use_value_residual",
            "partial_rope_fraction", "use_token_smear", "use_unet_skip",
            "tie_word_embeddings",
        )
    }, indent=2))

    sf_files = sorted(glob.glob(str(snap / "*.safetensors")))
    sf_keys: set[str] = set()
    buckets: dict[str, dict[str, int]] = {}
    by_suffix: dict[str, list[Any]] = {}

    lin2d_tensors = 0
    lin2d_numel = 0
    w_5trit_ceil = 0
    w_row_fp16 = 0
    w_tensor_fp16 = 0
    w_g64_fp16 = 0
    w_225_raw = 0
    w_225_cb_per_matrix = 0  # e.g. 512x4 FP16 vector codebook per linear matrix (9 bits / 4 weights = 2.25 bpw)

    for sf in sf_files:
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                sf_keys.add(k)
                sl = f.get_slice(k)
                sh = tuple(sl.get_shape())
                dt = sl.get_dtype()
                n = prod(sh)
                nb = n * DTYPE_BYTES.get(dt, 2)
                b = classify_tensor(k, sh)
                ent = buckets.setdefault(b, {"numel": 0, "stored_bytes": 0, "tensors": 0})
                ent["numel"] += n
                ent["stored_bytes"] += nb
                ent["tensors"] += 1
                if b.startswith("dense_2d_"):
                    lin2d_tensors += 1
                    lin2d_numel += n
                    w_5trit_ceil += (n + 4) // 5
                    w_row_fp16 += sh[0] * 2
                    w_tensor_fp16 += 2
                    w_g64_fp16 += ((n + 63) // 64) * 2
                    # 2.25 bpw = 9 bits per 4 weights (ceil per tensor to whole byte)
                    w_225_raw += math.ceil(n * 2.25 / 8.0)
                    # Codebook of 2^9 = 512 entries of dim-4 FP16 = 4,096 B per matrix (if per-matrix VPTQ)
                    w_225_cb_per_matrix += 512 * 4 * 2
                sk = f"[{b}] {suffix(k)}"
                if sk not in by_suffix:
                    by_suffix[sk] = [0, str(sh), dt, 0]
                by_suffix[sk][0] += n
                by_suffix[sk][3] += 1

    # Cross-check runtime named_parameters + named_buffers deduped via data_ptr()
    seen: set[int] = set()
    rt_params = rt_buffers = 0
    missing_in_sf = []
    tied_info = (
        model.get_input_embeddings().weight.data_ptr()
        == model.get_output_embeddings().weight.data_ptr()
    )
    for name, p in model.named_parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        rt_params += p.numel()
        if name not in sf_keys:
            missing_in_sf.append(("param", name, tuple(p.shape), str(p.dtype)))
    for name, buf in model.named_buffers():
        if buf.data_ptr() in seen:
            continue
        seen.add(buf.data_ptr())
        rt_buffers += buf.numel()
        if name not in sf_keys:
            missing_in_sf.append(("buffer", name, tuple(buf.shape), str(buf.dtype)))

    print(f"\n=== RUNTIME CROSS-CHECK (deduped by data_ptr) ===")
    print(f"unique_params={rt_params:,} | unique_buffers={rt_buffers:,} | total={rt_params + rt_buffers:,} | tied_embed_lm_head={tied_info}")
    print(f"tensors_not_in_safetensors={missing_in_sf}")

    print("\n=== PARAM/BUFFER BUCKETS (EXACT UNIQUE SAFETENSORS) ===")
    print("  [SD-STREAMABLE SPARSE LOOKUPS]")
    for k in ("sparse_embed", "sparse_lm_head"):
        if k in buckets:
            e = buckets[k]
            print(f"    {k:26s}: {e['numel']:>11,} elems ({e['tensors']:2d} tensors, stored={mib(e['stored_bytes'])}, fp16={mib(e['numel']*2)})")

    print("  [RESIDENT DENSE 2D TERNARIZABLE TRUNK]")
    for k in sorted(buckets):
        if k.startswith("dense_2d_"):
            e = buckets[k]
            print(f"    {k:26s}: {e['numel']:>11,} elems ({e['tensors']:3d} tensors, 5-trit={mib(e['numel']/5)})")
    print(f"    {'DENSE 2D TOTAL':26s}: {lin2d_numel:>11,} elems ({lin2d_tensors} tensors)")
    print(f"      5-trit raw (n/5)          : {lin2d_numel / 5:>12,.1f} B ({mib(lin2d_numel / 5)})")
    print(f"      5-trit ceil/tensor        : {w_5trit_ceil:>12,} B ({mib(w_5trit_ceil)})")
    print(f"      BitNet per-tensor FP16    : {w_tensor_fp16:>12,} B ({mib(w_tensor_fp16)})")
    print(f"      BitNet per-row FP16       : {w_row_fp16:>12,} B ({mib(w_row_fp16)})")
    print(f"      group-64 FP16 scales      : {w_g64_fp16:>12,} B ({mib(w_g64_fp16)})")
    print(f"      2.25 bpw indices (ceil/t) : {w_225_raw:>12,} B ({mib(w_225_raw)})")
    # Also show 1 shared global 512x4 FP16 codebook (4 KiB) vs per-matrix 512x4 FP16 codebook (640 KiB)
    w_225_cb_global = 512 * 4 * 2
    # Plus typical YAQA/VPTQ 65536-entry? Note 2.25 bpw vector=4 -> 9 bits -> 512 entries, vector=8 -> 18 bits -> 262k entries (too big),
    # so on RV1103 2.25 bpw uses dim-4 (512 entries = 4 KiB/matrix) or residual 2-stage 4-bit+4-bit; report BOTH global & per-matrix!
    print(f"      2.25 bpw cb (1 global 512x4 FP16)   : {w_225_cb_global:>10,} B ({mib(w_225_cb_global)}) + per-row FP16 scales={mib(w_row_fp16)}")
    print(f"      2.25 bpw cb (per-matrix 512x4 FP16) : {w_225_cb_per_matrix:>10,} B ({mib(w_225_cb_per_matrix)}) + per-row FP16 scales={mib(w_row_fp16)}")

    print("  [RESIDENT NON-TERNARIZABLE (keep FP16/FP32)]")
    non_tern_n = 0
    for k in sorted(buckets):
        if k.startswith("non_tern_") or k == "other":
            e = buckets[k]
            non_tern_n += e["numel"]
            print(f"    {k:26s}: {e['numel']:>11,} elems ({e['tensors']:3d} tensors, fp16={mib(e['numel']*2)}, fp32={mib(e['numel']*4)})")
    nt_fp16 = non_tern_n * 2
    nt_fp32 = non_tern_n * 4
    print(f"    {'NON-TERN TOTAL':26s}: {non_tern_n:>11,} elems (fp16={nt_fp16:,} B / {mib(nt_fp16)} | fp32={nt_fp32:,} B / {mib(nt_fp32)})")

    # Note: what if depth_queries (20,480) were viewed inside dense 2D instead? Only +/- 0.036 MiB difference.
    dq_n = buckets.get("non_tern_depth_queries", {"numel": 0})["numel"]
    print(f"    (Note: depth_queries kept FP16 = {dq_n*2:,} B / {mib(dq_n*2)}; if 5-trit instead: ~{mib(dq_n/5)} — delta ~{mib(dq_n*2 - dq_n/5)})")

    print("\n=== PER-SUFFIX DETAIL ===")
    for sk in sorted(by_suffix):
        cnt, sh, dt, occ = by_suffix[sk]
        print(f"  x{occ:<2d} {sk:52s} shape={sh:16s} dtype={dt:4s} numel={cnt:>10,}")

    # Exact runtime state (batch=1)
    L = int(cfg["n_layer"])
    d = int(cfg["d_model"])
    n_kv = int(cfg["n_kv_head"])
    hd = int(cfg["head_dim"])
    ck = int(cfg["canon_kernel"])
    n_canon = int(bool(cfg.get("canon_a"))) + int(bool(cfg.get("canon_c")))
    bsz = int(cfg["block_attnres_size"])
    l0w = int(cfg["layer0_window"] or 0)

    canon_state_elems = L * n_canon * (ck - 1) * d
    canon_state_fp16 = canon_state_elems * 2
    canon_state_docs_b = L * n_canon * (ck - 1) * 4  # int32 doc ids

    # Block AttnRes peak live blocks: embed + floor((L-1)/bsz) completed + 1 partial = 1 + 4 + 1 = 6 blocks
    n_completed_peak = 1 + ((L - 1) // bsz)
    n_attnres_blocks = n_completed_peak + 1  # + current partial block
    attnres_dec_elems = n_attnres_blocks * d  # T=1 decode
    attnres_dec_fp16 = attnres_dec_elems * 2
    attnres_dec_scores_fp32 = (2 * L * n_completed_peak) * 4  # upper bound precomputed scores for T=1
    v0_dec_fp16 = n_kv * hd * 2  # single-token v0 scratch (not cached across tokens!)

    print("\n=== EXACT RUNTIME STATE (batch=1) ===")
    print(f"  Canon rolling window ({L}L x {n_canon} [A,C] x k-1={ck-1} x d={d}): {canon_state_elems:,} elems = {canon_state_fp16:,} B ({mib(canon_state_fp16)}) FP16 | {mib(canon_state_elems*4)} FP32 (+{canon_state_docs_b} B doc_id)")
    print(f"  Block AttnRes (size={bsz}, peak={n_completed_peak} completed + 1 partial = {n_attnres_blocks} blocks):")
    print(f"    Decode T=1 scratch: {attnres_dec_elems:,} elems = {attnres_dec_fp16:,} B ({mib(attnres_dec_fp16)}) FP16 | {mib(attnres_dec_elems*4)} FP32 (+{attnres_dec_scores_fp32} B max precomputed scores)")
    print(f"    Prefill scratch (if full T stored FP16): T=256 -> {mib(n_attnres_blocks*256*d*2)}, T=512 -> {mib(n_attnres_blocks*512*d*2)}, T=1024 -> {mib(n_attnres_blocks*1024*d*2)}")
    print(f"  Value residual v0 decode scratch (T=1, not cached): {v0_dec_fp16} B FP16 ({v0_dec_fp16*2} B FP32)")

    state_fixed_fp16 = canon_state_fp16 + canon_state_docs_b + attnres_dec_fp16 + attnres_dec_scores_fp32 + v0_dec_fp16

    w_5trit_row = w_5trit_ceil + w_row_fp16 + nt_fp16
    w_5trit_g64 = w_5trit_ceil + w_g64_fp16 + nt_fp16
    w_225_global = w_225_raw + w_225_cb_global + w_row_fp16 + nt_fp16
    w_225_permat = w_225_raw + w_225_cb_per_matrix + w_row_fp16 + nt_fp16

    print("\n=== RESIDENT WEIGHTS SUMMARY (excl. sparse embed_tokens 16384x512 = 16.000 MiB FP16) ===")
    print(f"  5-trit (1.6 bpw) + per-row FP16 + nt FP16       : {w_5trit_row:>10,} B ({mib(w_5trit_row)})")
    print(f"  5-trit (1.6 bpw) + group-64 FP16 + nt FP16      : {w_5trit_g64:>10,} B ({mib(w_5trit_g64)})")
    print(f"  2.25 bpw + global 512x4 cb + per-row + nt FP16  : {w_225_global:>10,} B ({mib(w_225_global)})")
    print(f"  2.25 bpw + per-mat 512x4 cb + per-row + nt FP16 : {w_225_permat:>10,} B ({mib(w_225_permat)})")
    print(f"  Fixed decode state (Canon + AttnRes T=1 + v0)   : {state_fixed_fp16:>10,} B ({mib(state_fixed_fp16)})")

    print("\n=== TOTAL RESIDENT AI RAM vs 13.500 MiB CAP (8Q/2KV GQA, hd=64) ===")
    for seq in (256, 512, 1024):
        # Exact KV with layer-0 window=16 ring buffer vs full 20L
        kv_elems_full = L * 2 * seq * n_kv * hd
        kv_elems_l0w = (L - 1) * 2 * seq * n_kv * hd + 2 * min(seq, l0w) * n_kv * hd
        print(f"\n  seq={seq} (L0_win={l0w} exact KV elems={kv_elems_l0w:,} | full 20L={kv_elems_full:,}):")
        kv_opts = [
            ("FP16", kv_elems_l0w * 2, kv_elems_full * 2),
            ("INT8", kv_elems_l0w * 1, kv_elems_full * 1),
            ("K8V4", (kv_elems_l0w * 3) // 4, (kv_elems_full * 3) // 4),
        ]
        for qlabel, wb in [
            ("5-trit+rowFP16", w_5trit_row),
            ("5-trit+g64FP16", w_5trit_g64),
            ("2.25bpw+globCB", w_225_global),
            ("2.25bpw+matCB ", w_225_permat),
        ]:
            for kname, kb_l0, kb_full in kv_opts:
                tot = wb + state_fixed_fp16 + kb_l0
                tot_full = wb + state_fixed_fp16 + kb_full
                hr = CAP_MIB - tot / (1024 ** 2)
                tag = "FIT " if hr >= 0 else "OVER"
                print(
                    f"    [{tag} {hr:+.3f} MiB] {qlabel} + {kname}({mib(kb_l0)}, 20L={mib(kb_full)}) "
                    f"+ state({mib(state_fixed_fp16)}) = {mib(tot)} (20L={mib(tot_full)})"
                )


def check_kv_cache_parity(model_fp32: Any, tok: Any) -> None:
    print("\n============================================================")
    print("PART 2: KV-CACHE PARITY CHECK (FP32, use_cache=True vs False)")
    print("============================================================")
    text = (
        "Virgin Australia commenced services on 31 August 2000 as Virgin Blue, "
        "with two aircraft on a single route. It suddenly found itself as a major airline."
    )
    ids = tok(text, return_tensors="pt").input_ids.cuda()
    L = ids.shape[1]
    split = L - 8
    with torch.no_grad():
        logits_full = model_fp32(ids, use_cache=False).logits.float()

        # Prefill up to split, then decode remaining 8 tokens one-by-one with cache
        out_p = model_fp32(ids[:, :split], use_cache=True)
        cache = out_p.past_key_values
        cached_steps = [out_p.logits[:, -1:, :].float()]
        for t in range(split, L - 1):
            o = model_fp32(ids[:, t:t + 1], past_key_values=cache, use_cache=True)
            cache = o.past_key_values
            cached_steps.append(o.logits.float())
        logits_cached = torch.cat(cached_steps, dim=1)
        ref_slice = logits_full[:, split - 1:L - 1, :]
        max_diff = (ref_slice - logits_cached).abs().max().item()
        mean_diff = (ref_slice - logits_cached).abs().mean().item()
        top1_eq = (ref_slice.argmax(-1) == logits_cached.argmax(-1)).all().item()

        # Also check prefill logits exact match at split
        prefill_diff = (logits_full[:, :split, :] - out_p.logits.float()).abs().max().item()

    status = "PASS" if max_diff < 1e-4 else "FAIL"
    print(f"seq_len={L} (prefill={split}, inc_decode=8): cache_type={type(cache).__name__}, seen_tokens={cache.seen_tokens}")
    print(f"  prefill max|dlogits| = {prefill_diff:.3e}")
    print(f"  decode  max|dlogits| = {max_diff:.3e} | mean|dlogits| = {mean_diff:.3e} | top1_all_match={top1_eq} | <1e-4: {status}")

    # Test layer-0 window=16 boundary (prefill 24 tokens -> >16, decode 8 more)
    ids2 = torch.cat([ids, ids[:, :16]], dim=1)
    L2 = ids2.shape[1]
    sp2 = 24
    with torch.no_grad():
        lf2 = model_fp32(ids2, use_cache=False).logits.float()
        op2 = model_fp32(ids2[:, :sp2], use_cache=True)
        c2 = op2.past_key_values
        cs2 = [op2.logits[:, -1:, :].float()]
        for t in range(sp2, L2 - 1):
            o = model_fp32(ids2[:, t:t + 1], past_key_values=c2, use_cache=True)
            c2 = o.past_key_values
            cs2.append(o.logits.float())
        lc2 = torch.cat(cs2, dim=1)
        md2 = (lf2[:, sp2 - 1:L2 - 1, :] - lc2).abs().max().item()
        t2 = (lf2[:, sp2 - 1:L2 - 1, :].argmax(-1) == lc2.argmax(-1)).all().item()
    print(f"  L0-window(>16) seq_len={L2} (prefill={sp2}, inc_decode={L2-sp2}): max|dlogits|={md2:.3e} | top1_all_match={t2} | <1e-4: {'PASS' if md2 < 1e-4 else 'FAIL'}")


def run_base_completions(model: Any, tok: Any) -> None:
    print("\n============================================================")
    print("PART 3: PLAIN TEXT-COMPLETION PROBES (BASE, GREEDY, max_new=64)")
    print("============================================================")
    ds = load_dataset("databricks/databricks-dolly-15k", split="train", streaming=True)
    targets = {
        "Virgin Australia": "When did Virgin Australia start operating?",
        "Tomoaki Komorida": "When was Tomoaki Komorida born?",
    }
    dolly = {}
    for row in ds:
        q = (row.get("instruction") or "").strip()
        for k, tq in targets.items():
            if k not in dolly and q == tq:
                dolly[k] = row["context"].strip()
        if len(dolly) == 2:
            break

    cooler = (HELDOUT / "room_cooler.txt").read_text(encoding="utf-8").strip()
    pwm = (HELDOUT / "dc_motor_pwm.txt").read_text(encoding="utf-8").strip()

    probes = [
        ("Virgin Australia", f"{dolly['Virgin Australia']}\n\nVirgin Australia started operating on"),
        ("Tomoaki Komorida", f"{dolly['Tomoaki Komorida']}\n\nTomoaki Komorida was born on"),
        ("room_cooler.txt", f"{cooler}\n\nA room cooler cools the air by"),
        ("dc_motor_pwm.txt", f"{pwm}\n\nPWM controls a DC motor's speed by"),
    ]
    for label, prompt in probes:
        x = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.cuda()
        with torch.no_grad():
            out = model.generate(
                x, max_new_tokens=64, do_sample=False, use_cache=True,
                eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id,
            )
        cont = tok.decode(out[0, x.shape[1]:].tolist(), skip_special_tokens=False)
        print(f"\n--- [{label}] (prompt_tokens={x.shape[1]}) ---")
        print(f"PROMPT_TAIL: {prompt[-80:]!r}")
        print(f"CONT_VERBATIM: {cont!r}")
        print(cont, flush=True)


def main() -> None:
    print(f"Auditing {REPO} (zero training)...", flush=True)
    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True, local_files_only=False)
    model_fp32 = AutoModelForCausalLM.from_pretrained(
        REPO, trust_remote_code=True, local_files_only=False, dtype=torch.float32
    ).cuda().eval()
    audit_ram(model_fp32)
    check_kv_cache_parity(model_fp32, tok)
    run_base_completions(model_fp32, tok)


if __name__ == "__main__":
    main()
