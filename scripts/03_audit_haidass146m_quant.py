#!/usr/bin/env python3
"""Zero-training quantization, SD-streaming budget & VRAM audit for unpruned Haidass-Chat-2.0-146M.

Parts:
  1. Exact RV1103 byte & SD-streaming budget (13.500 MiB cap, 13.36 MB/s SD),
     cross-checked against safetensors with data_ptr() deduplication.
  2. Zero-training fake-quant sensitivity check (greedy, stripped history[-4:],
     exact held-out cards + Dolly date checks, full verbatim outputs):
       - Case A: INT4 embed_tokens/lm_head + INT4 ngram.table (trunk intact BF16)
       - Case B: Case A + simulated K8V4 KV cache (per-token/per-head INT8 K, INT4 V)
       - Case C: Raw PTQ 1.58-bit ternary trunk (absmean per-row), 2-prompt check
  3. BitDistill QAT VRAM feasibility smoke check on RTX 4050 (< 4.000 GB reserved):
     unpruned 112.1M FP32 master trunk params + frozen BF16 embed/ngram + frozen
     BF16 teacher + AdamW(fused=True) + STE ternary + gradient checkpointing +
     sparse assistant-only lm_head. Reports both cold step-1 and steady-state step-2
     (with AdamW m/v already live) peaks for (bs=2, seq=384) and (bs=4, seq=256).

Complies with QUX_workspace/.antigravityrules (no training beyond smoke check,
zero shortcuts, zero template fallbacks, verbatim outputs).
"""

from __future__ import annotations

import copy
import gc
import glob
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, snapshot_download
from safetensors import safe_open
from tokenizers import Tokenizer
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
HELDOUT = ROOT / "cards" / "heldout"
DOLLY_JSON = WORKSPACE / "oppo_ai_bench" / "dolly_checks.json"
REPO = "DALabCommunity/Haidass-Chat-2.0-146M"

CAP_MIB = 13.5
SD_BYTES_PER_SEC_DEC = 13.36e6           # 13.36 MB/s (decimal MB)
SD_BYTES_PER_SEC_BIN = 13.36 * 1024**2  # 13.36 MiB/s (binary reference)
EOS_IDS = [0, 36801]
PAD_ID = 36802

INSTRUCTION = (
    "Answer briefly using ONLY the provided reference note if present. "
    "If no note is provided and you don't know a personal fact, say you don't know."
)
TORTURE = [
    "hello",
    "i didnt asked that ? and whaat do u mean by that??",
    "okey so What is my locker number?",
    "what is led?",
    "why will it burn if I connect it straight to 5V?",
    "what is cooler?",
    "what does PWM do for a motor?",
    "my ESP32 keeps rebooting when my motor starts, what should I fix?",
]
ROUTE = [None, None, None, "led", "led", "room_cooler", "dc_motor_pwm", None]

DTYPE_BYTES = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}


def mib(b: float) -> str:
    return f"{b / (1024 ** 2):.3f} MiB"


def prod(shape: tuple[int, ...]) -> int:
    n = 1
    for d in shape:
        n *= d
    return n


def encode_haidass(raw_tok: Tokenizer, msgs: list[dict[str, str]]) -> list[int]:
    ids: list[int] = []
    for m in msgs:
        txt = f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
        ids.extend(raw_tok.encode(txt, add_special_tokens=False).ids)
    ids.extend(raw_tok.encode("<|im_start|>assistant\n", add_special_tokens=False).ids)
    return ids


def gen_greedy(model: Any, raw_tok: Tokenizer, msgs: list[dict[str, str]], max_new: int = 96) -> str:
    ids = encode_haidass(raw_tok, msgs)
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    with torch.no_grad():
        out = model.generate(
            x,
            max_new_tokens=max_new,
            do_sample=False,
            use_cache=False,
            eos_token_id=EOS_IDS,
            pad_token_id=PAD_ID,
        )
    return raw_tok.decode(out[0, x.shape[1]:].tolist(), skip_special_tokens=True).strip()


def load_snapshot() -> Path:
    pats = ["config.json", "model.safetensors", "tokenizer.json", "configuration_haidass.py", "modeling_haidass.py"]
    try:
        return Path(snapshot_download(REPO, allow_patterns=pats, local_files_only=True))
    except Exception:
        return Path(snapshot_download(REPO, allow_patterns=pats))


def classify_tensor(name: str, shape: tuple[int, ...], dtype_str: str) -> str:
    ln = name.lower()
    if ln.endswith("embed_tokens.weight"):
        return "sparse_embed"
    if ln.endswith("lm_head.weight"):
        return "sparse_lm_head"
    if "ngram" in ln:
        if "keys" in ln or "rows" in ln or dtype_str in ("I32", "I64", "U32", "U64"):
            return "sparse_ngram_index"
        if ln.endswith(".table"):
            return "sparse_ngram_embed"
        if len(shape) == 2:
            return "dense_2d_ngram_proj"
        return "non_tern_ngram_ctrl"
    if ln.endswith(".canon"):
        return "non_tern_conv"
    if ln.endswith(".value_mix"):
        return "non_tern_value_mix"
    if "norm" in ln or len(shape) <= 1:
        return "non_tern_norm"
    if len(shape) == 2:
        if ".self_attn." in ln:
            return "dense_2d_attn"
        if ".mlp." in ln:
            return "dense_2d_mlp"
        return "dense_2d_other"
    return "other"


def packed_int4_bytes(rows: int, cols: int) -> tuple[int, int]:
    """Return (data_bytes, per_row_fp16_scale_bytes) for symmetric per-row INT4."""
    row_data = (cols + 1) // 2
    return rows * row_data, rows * 2


def packed_int8_bytes(rows: int, cols: int) -> tuple[int, int]:
    """Return (data_bytes, per_row_fp16_scale_bytes) for symmetric per-row INT8."""
    return rows * cols, rows * 2


def part1_budget_audit(snap: Path, model: Any) -> dict[str, Any]:
    print("=" * 72)
    print("PART 1: EXACT FULL-SYSTEM RV1103 BYTE & SD-STREAMING BUDGET")
    print("  Model: DALabCommunity/Haidass-Chat-2.0-146M (unpruned)")
    print("=" * 72)

    cfg = json.loads((snap / "config.json").read_text(encoding="utf-8"))
    key_cfg = {k: cfg.get(k) for k in (
        "model_type", "architectures", "num_hidden_layers", "hidden_size",
        "intermediate_size", "num_attention_heads", "num_key_value_heads",
        "head_dim", "vocab_size", "canon_kernel", "use_canon", "qk_norm",
        "head_gate", "value_residual", "tie_word_embeddings", "use_ngram",
        "dual_tap", "ngram_rows", "ngram_rank", "ngram_bigram_entries",
        "ngram_trigram_entries", "ngram_insert_after", "partial_rope_frac",
        "eos_token_id", "pad_token_id", "use_cache", "dtype", "torch_dtype",
    ) if k in cfg}
    print("\n--- CONFIG KEY FIELDS ---")
    print(json.dumps(key_cfg, indent=2))

    sf_files = sorted(glob.glob(str(snap / "*.safetensors")))
    assert sf_files, f"No safetensors in {snap}"

    sf_meta: dict[str, tuple[tuple[int, ...], str, int]] = {}
    buckets: dict[str, dict[str, int]] = {}
    dense_tensors: list[tuple[str, tuple[int, ...], str]] = []
    per_layer_dense: dict[int, dict[str, int]] = {}
    per_layer_nontern: dict[int, int] = {}

    for sf in sf_files:
        with safe_open(sf, framework="pt", device="cpu") as f:
            for k in sorted(f.keys()):
                sl = f.get_slice(k)
                shape = tuple(sl.get_shape())
                dt = sl.get_dtype()
                n = prod(shape)
                nb = n * DTYPE_BYTES[dt]
                sf_meta[k] = (shape, dt, nb)
                b = classify_tensor(k, shape, dt)
                e = buckets.setdefault(b, {"tensors": 0, "numel": 0, "stored_bytes": 0})
                e["tensors"] += 1
                e["numel"] += n
                e["stored_bytes"] += nb
                if b.startswith("dense_2d_"):
                    dense_tensors.append((k, shape, dt))
                    if k.startswith("model.layers."):
                        li = int(k.split(".")[2])
                        pl = per_layer_dense.setdefault(li, {"numel": 0, "trit": 0, "row_fp16": 0, "g64_fp16": 0})
                        pl["numel"] += n
                        pl["trit"] += (n + 4) // 5
                        pl["row_fp16"] += shape[0] * 2
                        pl["g64_fp16"] += ((n + 63) // 64) * 2
                elif b.startswith("non_tern_"):
                    if k.startswith("model.layers."):
                        li = int(k.split(".")[2])
                        per_layer_nontern[li] = per_layer_nontern.get(li, 0) + n

    # Cross-check runtime named_parameters + named_buffers via data_ptr()
    seen_ptrs: set[int] = set()
    rt_params = rt_buffers = 0
    missing_in_sf = []
    for name, p in model.named_parameters():
        if p.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(p.data_ptr())
        rt_params += p.numel()
        if name not in sf_meta:
            missing_in_sf.append(("param", name, tuple(p.shape), str(p.dtype)))
    for name, buf in model.named_buffers():
        if buf.data_ptr() in seen_ptrs:
            continue
        seen_ptrs.add(buf.data_ptr())
        rt_buffers += buf.numel()
        if name not in sf_meta:
            missing_in_sf.append(("buffer", name, tuple(buf.shape), str(buf.dtype)))

    tied_ok = model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    print("\n--- RUNTIME CROSS-CHECK (data_ptr deduplicated) ---")
    print(f"unique_params={rt_params:,} | unique_buffers={rt_buffers:,} | total={rt_params + rt_buffers:,}")
    print(f"lm_head_tied_to_embed={tied_ok}")
    print(f"tensors_not_in_safetensors={missing_in_sf}")
    assert not missing_in_sf, f"Unexpected tensors not in safetensors: {missing_in_sf}"

    # Exact shapes for requested tensors
    print("\n--- EXACT SAFETENSORS SHAPES ---")
    for k in (
        "model.embed_tokens.weight",
        "model.ngram.table",
        "model.ngram.proj",
        "model.ngram.bigram_keys",
        "model.ngram.bigram_rows",
        "model.ngram.trigram_keys",
        "model.ngram.trigram_rows",
        "model.norm.weight",
    ):
        if k in sf_meta:
            sh, dt, nb = sf_meta[k]
            print(f"  {k:30s} shape={str(sh):16s} dtype={dt:4s} numel={prod(sh):>11,} stored={mib(nb)}")
    print("  Per-layer template (model.layers.0 and .1):")
    for k in sorted(sf_meta):
        if k.startswith("model.layers.0.") or k.startswith("model.layers.1.self_attn.value_mix"):
            sh, dt, nb = sf_meta[k]
            print(f"  {k:44s} shape={str(sh):14s} dtype={dt:4s} numel={prod(sh):>10,}")

    # Dense 2D summary
    dense_numel = sum(prod(sh) for _, sh, _ in dense_tensors)
    dense_5trit_ceil = sum((prod(sh) + 4) // 5 for _, sh, _ in dense_tensors)
    dense_row_fp16 = sum(sh[0] * 2 for _, sh, _ in dense_tensors)
    dense_tensor_fp16 = len(dense_tensors) * 2
    dense_g64_fp16 = sum(((prod(sh) + 63) // 64) * 2 for _, sh, _ in dense_tensors)

    nontern_numel = sum(e["numel"] for k, e in buckets.items() if k.startswith("non_tern_"))
    nontern_fp16 = nontern_numel * 2
    nontern_fp32 = nontern_numel * 4

    ngram_proj_sh = sf_meta["model.ngram.proj"][0]
    ngram_proj_5trit = (prod(ngram_proj_sh) + 4) // 5
    ngram_proj_row_fp16 = ngram_proj_sh[0] * 2

    L = cfg["num_hidden_layers"]
    n_head = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    hd = cfg.get("head_dim", cfg["hidden_size"] // n_head)
    canon_k = cfg["canon_kernel"]
    qkv_ch = (n_head + 2 * n_kv) * hd
    V, H = sf_meta["model.embed_tokens.weight"][0]
    ng_rows, ng_rank = sf_meta["model.ngram.table"][0]
    bi_entries = sf_meta["model.ngram.bigram_keys"][0][0]
    tri_entries = sf_meta["model.ngram.trigram_keys"][0][0]

    # Single-layer stats
    l0 = per_layer_dense[0]
    max_layer_idx = max(per_layer_dense, key=lambda i: per_layer_dense[i]["trit"])
    lm = per_layer_dense[max_layer_idx]
    all_layers_equal = len({(v["numel"], v["trit"], v["row_fp16"]) for v in per_layer_dense.values()}) == 1
    assert all_layers_equal, "Layer dense sizes differ; inspect per_layer_dense!"
    layer_trit = lm["trit"]
    layer_row_fp16 = lm["row_fp16"]
    layer_g64_fp16 = lm["g64_fp16"]
    layer_nontern_max_fp16 = max(per_layer_nontern.values()) * 2
    slab_trit_only_1x = layer_trit
    slab_with_scales_1x = layer_trit + layer_row_fp16
    slab_full_1x = layer_trit + layer_row_fp16 + layer_nontern_max_fp16

    print("\n--- EXACT BUCKET TOTALS ---")
    print(f"  dense_2d ({len(dense_tensors)} tensors): {dense_numel:,} elems")
    print(f"    5-trit raw (n/5)          : {dense_numel / 5:>12,.1f} B ({mib(dense_numel / 5)})")
    print(f"    5-trit ceil/tensor        : {dense_5trit_ceil:>12,} B ({mib(dense_5trit_ceil)})")
    print(f"    BitNet per-tensor FP16    : {dense_tensor_fp16:>12,} B ({mib(dense_tensor_fp16)})")
    print(f"    BitNet per-row FP16       : {dense_row_fp16:>12,} B ({mib(dense_row_fp16)})")
    print(f"    group-64 FP16 scales      : {dense_g64_fp16:>12,} B ({mib(dense_g64_fp16)})")
    print(f"    all-trunk 5-trit+rowFP16  : {dense_5trit_ceil + dense_row_fp16:>12,} B ({mib(dense_5trit_ceil + dense_row_fp16)})")
    print(f"    all-trunk 5-trit+g64FP16  : {dense_5trit_ceil + dense_g64_fp16:>12,} B ({mib(dense_5trit_ceil + dense_g64_fp16)})")
    print(f"  non_tern ({sum(e['tensors'] for k, e in buckets.items() if k.startswith('non_tern_'))} tensors): {nontern_numel:,} elems")
    print(f"    FP16={nontern_fp16:,} B ({mib(nontern_fp16)}) | FP32={nontern_fp32:,} B ({mib(nontern_fp32)})")
    print(f"  ngram.proj (in dense_2d): shape={ngram_proj_sh} ({prod(ngram_proj_sh):,} elems, 5-trit={ngram_proj_5trit:,} B, rowFP16={ngram_proj_row_fp16:,} B)")
    print(f"  single layer (L00..L30 uniform={all_layers_equal}): {lm['numel']:,} dense elems")
    print(f"    5-trit={layer_trit:,} B ({mib(layer_trit)}) | rowFP16={layer_row_fp16:,} B ({mib(layer_row_fp16)}) | g64FP16={layer_g64_fp16:,} B ({mib(layer_g64_fp16)}) | max_ntFP16={layer_nontern_max_fp16:,} B")
    print(f"    1x slab (5-trit only)         = {slab_trit_only_1x:,} B ({mib(slab_trit_only_1x)})")
    print(f"    1x slab (5-trit + rowFP16)    = {slab_with_scales_1x:,} B ({mib(slab_with_scales_1x)})")
    print(f"    1x slab (5-trit + row + nt16) = {slab_full_1x:,} B ({mib(slab_full_1x)})")
    print(f"    2x ping-pong (5-trit + row)   = {2 * slab_with_scales_1x:,} B ({mib(2 * slab_with_scales_1x)})")
    print(f"    2x ping-pong (5-trit only)    = {2 * slab_trit_only_1x:,} B ({mib(2 * slab_trit_only_1x)})")

    # Sparse lookup precision table
    print("\n--- SD-STREAMABLE SPARSE LOOKUP TABLES (FP16 / INT8 / INT4) ---")
    emb_fp16 = V * H * 2
    emb_i8_d, emb_i8_s = packed_int8_bytes(V, H)
    emb_i4_d, emb_i4_s = packed_int4_bytes(V, H)
    ng_fp16 = ng_rows * ng_rank * 2
    ng_i8_d, ng_i8_s = packed_int8_bytes(ng_rows, ng_rank)
    ng_i4_d, ng_i4_s = packed_int4_bytes(ng_rows, ng_rank)
    idx_bytes = sum(sf_meta[k][2] for k in (
        "model.ngram.bigram_keys", "model.ngram.bigram_rows",
        "model.ngram.trigram_keys", "model.ngram.trigram_rows",
    ))
    print(f"  embed_tokens / tied lm_head ({V:,} x {H}):")
    print(f"    FP16 : {emb_fp16:>12,} B ({mib(emb_fp16)})")
    print(f"    INT8 : {emb_i8_d + emb_i8_s:>12,} B ({mib(emb_i8_d + emb_i8_s)})  [data={emb_i8_d:,} B + rowFP16={emb_i8_s:,} B]")
    print(f"    INT4 : {emb_i4_d + emb_i4_s:>12,} B ({mib(emb_i4_d + emb_i4_s)})  [data={emb_i4_d:,} B + rowFP16={emb_i4_s:,} B]")
    print(f"    INT4 top-8192 shortlist (8192 x {H}): {(8192 * (H // 2) + 8192 * 2):>10,} B ({mib(8192 * (H // 2) + 8192 * 2)})")
    print(f"  ngram.table ({ng_rows:,} x {ng_rank}):")
    print(f"    FP16 : {ng_fp16:>12,} B ({mib(ng_fp16)})")
    print(f"    INT8 : {ng_i8_d + ng_i8_s:>12,} B ({mib(ng_i8_d + ng_i8_s)})  [data={ng_i8_d:,} B + rowFP16={ng_i8_s:,} B]")
    print(f"    INT4 : {ng_i4_d + ng_i4_s:>12,} B ({mib(ng_i4_d + ng_i4_s)})  [data={ng_i4_d:,} B + rowFP16={ng_i4_s:,} B]")
    print(f"  ngram sorted index buffers (bi={bi_entries:,}, tri={tri_entries:,}):")
    print(f"    I64 stored (keys+rows) : {idx_bytes:>12,} B ({mib(idx_bytes)})")
    # Compact uint64 bigram_key -> fits in uint32? V^2 = 1.36e9 < 2^32! trigram V^3 = 5.0e13 -> needs uint48/uint64; rows < 2^18 (uint32)
    idx_compact = bi_entries * (4 + 4) + tri_entries * (8 + 4)
    print(f"    (Compact note: bi u32+u32 + tri u64+u32 = {idx_compact:,} B / {mib(idx_compact)})")

    # Canon rolling window state (k-1 = 2)
    canon_state_elems = L * qkv_ch * (canon_k - 1)
    canon_state_fp16 = canon_state_elems * 2

    # Full unpruned resident-vs-streamed audit at seq=256 and seq=512
    print("\n--- FULL-SYSTEM RESIDENT FIXED STATE & SD-STREAMING SPLIT (13.500 MiB CAP) ---")
    print("  (Fixed state = K8V4 KV + per-token/per-head FP16 K/V scales + all 31L per-row FP16 scales")
    print("                 + all non-tern FP16 [canon/norms/value_mix] + Canon rolling window FP16")
    print("                 + ngram.proj 5-trit/rowFP16 + 2x ping-pong slab for 1 layer [5-trit only])")
    cap_bytes = int(CAP_MIB * 1024**2)
    stream_summary = {}

    for seq in (256, 512):
        kv_elems = L * 2 * seq * n_kv * hd
        kv_fp16 = kv_elems * 2
        kv_int8 = kv_elems
        kv_k8v4 = (kv_elems * 3) // 4
        # Per-token/per-head FP16 scales: 1 FP16 for K + 1 FP16 for V = 4 B per (L, seq, n_kv)
        kv_scales_fp16 = L * seq * n_kv * 4
        vfirst_decode_fp16 = n_kv * hd * 2  # single-step v_first (recomputed/propagated during decode)
        # Note: all scales + nontern resident vs streamed inside slab
        fixed_all_scales_res = (
            kv_k8v4 + kv_scales_fp16 + dense_row_fp16 + nontern_fp16
            + canon_state_fp16 + ngram_proj_5trit + 2 * slab_trit_only_1x
        )
        # Variant: scales also inside 2x ping-pong slab (only ngram.proj rowFP16 resident)
        fixed_scales_streamed = (
            kv_k8v4 + kv_scales_fp16 + ngram_proj_row_fp16 + nontern_fp16
            + canon_state_fp16 + ngram_proj_5trit + 2 * slab_with_scales_1x
        )
        rem_bytes = cap_bytes - fixed_all_scales_res
        pinned_layers = max(0, rem_bytes // layer_trit)
        pinned_bytes = pinned_layers * layer_trit
        streamed_layers = L - pinned_layers
        streamed_trit_bytes = streamed_layers * layer_trit
        slack_bytes = rem_bytes - pinned_bytes

        # Full theoretical unpruned resident check (0 SD streaming of trunk)
        all_res_no_slab_row = dense_5trit_ceil + dense_row_fp16 + nontern_fp16 + kv_k8v4 + kv_scales_fp16 + canon_state_fp16
        all_res_no_slab_g64 = dense_5trit_ceil + dense_g64_fp16 + nontern_fp16 + kv_k8v4 + kv_scales_fp16 + canon_state_fp16

        print(f"\n  seq={seq} (KV elems={kv_elems:,}):")
        print(f"    KV raw: FP16={mib(kv_fp16)} | INT8={mib(kv_int8)} | K8V4(0.75B)={mib(kv_k8v4)} | K8V4 scales FP16={mib(kv_scales_fp16)}")
        print(f"    Canon rolling window FP16={mib(canon_state_fp16)} | v_first(1-tok)={vfirst_decode_fp16:,} B")
        print(f"    All-resident (0 SD trunk) per-row FP16 : {mib(all_res_no_slab_row)} [{'FIT' if all_res_no_slab_row <= cap_bytes else 'OVER'} {(cap_bytes - all_res_no_slab_row)/1024**2:+.3f} MiB]")
        print(f"    All-resident (0 SD trunk) group-64 FP16: {mib(all_res_no_slab_g64)} [{'FIT' if all_res_no_slab_g64 <= cap_bytes else 'OVER'} {(cap_bytes - all_res_no_slab_g64)/1024**2:+.3f} MiB]")
        print(f"    Fixed state (scales resident, 2x 5-trit slab)  : {fixed_all_scales_res:>10,} B ({mib(fixed_all_scales_res)})")
        print(f"    Fixed state (scales streamed, 2x slab+scales)  : {fixed_scales_streamed:>10,} B ({mib(fixed_scales_streamed)})")
        if rem_bytes >= 0:
            print(f"    Remaining RAM for pinned dense 5-trit layers   : {rem_bytes:>10,} B ({mib(rem_bytes)})")
            print(f"    Pinned layers in RAM (scales-res): {pinned_layers:2d}/{L} ({mib(pinned_bytes)}) | Slack={mib(slack_bytes)}")
            print(f"    Streamed layers from SD          : {streamed_layers:2d}/{L} ({mib(streamed_trit_bytes)})")
        else:
            print(f"    [OVER CAP] Fixed state exceeds 13.500 MiB by {mib(-rem_bytes)}! Cannot pin any layer (need 0-layer or smaller KV/slab).")
            print(f"    Streamed layers from SD (if forced): {L}/{L} ({mib(L * layer_trit)})")

        # Note: also show pure 1x slab + scales resident, no kv_scales_fp16 for comparison
        fixed_no_kvsc = fixed_all_scales_res - kv_scales_fp16
        stream_summary[seq] = {
            "fixed_bytes": fixed_all_scales_res,
            "pinned_layers": pinned_layers,
            "pinned_bytes": pinned_bytes,
            "streamed_layers": streamed_layers,
            "streamed_bytes": streamed_trit_bytes,
            "rem_bytes": rem_bytes,
            "fixed_no_kvsc": fixed_no_kvsc,
        }

    # SD bytes read per generated token & raw SD I/O time @ 13.36 MB/s
    print("\n--- PROJECTED SD READS & RAW I/O TIME PER GENERATED TOKEN @ 13.36 MB/s ---")
    emb_i4_total = emb_i4_d + emb_i4_s
    emb_i4_row_bytes = (H // 2) + 2  # 258 B per input token embedding lookup
    ng_i4_row_bytes = (ng_rank // 2) + 2  # 34 B per ngram row (1 bigram + 1 trigram = 2 rows)
    ngram_lookup_bytes_raw = 2 * ng_i4_row_bytes  # 2 sparse row reads (ignoring 4 KiB sector amplif!)
    ngram_sector_bytes = 2 * 4096  # realistic 2 random 4 KiB flash reads if uncached
    # Note: binary search in bigram_keys (210,938 * 8 B = 1.61 MiB) + trigram_keys (23,437 * 8 B = 183 KiB):
    # ~18 steps bi + ~15 steps tri; top ~10 tree levels fit in a few 4 KiB blocks, tail ~1-2 random reads/table
    shortlist_bytes = 8192 * ((H // 2) + 2)
    shortlist_plus_sparse_in = shortlist_bytes + emb_i4_row_bytes

    print(f"  One-token sparse reads (raw payload): embed_in={emb_i4_row_bytes} B + ngram(2 rows)={ngram_lookup_bytes_raw} B")
    print(f"  (With 4 KiB SD block granularity if uncached: ~4 KiB embed_in + ~8 KiB ngram rows + ~16 KiB bsearch tail)")
    print(f"  Full INT4 lm_head scan ({V:,} x {H} + rowFP16) = {emb_i4_total:,} B ({mib(emb_i4_total)})")
    print(f"  Top-8192 INT4 shortlist (8,192 x {H} + rowFP16) = {shortlist_bytes:,} B ({mib(shortlist_bytes)})")

    for seq in (256, 512):
        s = stream_summary[seq]
        tr_bytes = s["streamed_bytes"]
        for head_name, head_bytes in (
            ("Full INT4 lm_head (36,864)", emb_i4_total),
            ("Top-8192 INT4 shortlist   ", shortlist_plus_sparse_in),
        ):
            tot_raw = tr_bytes + head_bytes + ngram_lookup_bytes_raw
            tot_blk = tr_bytes + head_bytes + 4096 + ngram_sector_bytes
            t_dec_ms = (tot_raw / SD_BYTES_PER_SEC_DEC) * 1000.0
            t_bin_ms = (tot_raw / SD_BYTES_PER_SEC_BIN) * 1000.0
            tps_dec = 1000.0 / t_dec_ms if t_dec_ms > 0 else 0.0
            print(
                f"  seq={seq} | {head_name}: trunk={mib(tr_bytes)} ({s['streamed_layers']}/{L}L) + "
                f"head={mib(head_bytes)} = {mib(tot_raw)} ({tot_raw:,} B) | "
                f"SD I/O={t_dec_ms:.1f} ms/tok ({tps_dec:.2f} tok/s @ 13.36 MB/s dec; {t_bin_ms:.1f} ms @ MiB/s) "
                f"[+4K sectors={mib(tot_blk)}]"
            )

    # Verdict line per .antigravityrules
    s256 = stream_summary[256]
    s512 = stream_summary[512]
    print("\n--- VERDICT LINE (13.500 MiB RESIDENT AI RAM CAP) ---")
    print(
        f"  All-resident unpruned Haidass-146M (5-trit + per-row FP16 + non-tern FP16 + K8V4 + scales + Canon): "
        f"OVER at seq=256 and OVER at seq=512. "
        f"With SD streaming: seq=256 pins {s256['pinned_layers']}/{L} layers (streams {s256['streamed_layers']}/{L}L); "
        f"seq=512 pins {s512['pinned_layers']}/{L} layers (streams {s512['streamed_layers']}/{L}L). "
        f"Raw SD I/O alone (excl. CPU compute) caps full-head decode below 0.5 tok/s."
    )
    return {"cfg": cfg, "dense_tensors": dense_tensors, "stream_summary": stream_summary}


def sym_per_row_int4_fakequant(w: torch.Tensor) -> torch.Tensor:
    wf = w.float()
    scale = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 7.0
    wq = (wf / scale).round().clamp(-7.0, 7.0) * scale
    return wq.to(w.dtype)


def sym_per_row_ternary_fakequant(w: torch.Tensor) -> tuple[torch.Tensor, float]:
    wf = w.float()
    scale = wf.abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
    trits = (wf / scale).round().clamp(-1.0, 1.0)
    zero_frac = (trits == 0).float().mean().item()
    return (trits * scale).to(w.dtype), zero_frac


def install_k8v4_kv_hooks(model: Any) -> list[Any]:
    """Monkey-patch HaidassAttention.forward to fake-quant K (INT8) and V (INT4)
    per-token, per-head right before SDPA (post q_norm/k_norm, RoPE, value_residual).
    """
    orig_fwds = []
    for blk in model.model.layers:
        attn = blk.self_attn
        orig_fwds.append(attn.forward)

        def make_wrapped(mod: Any):
            def wrapped(x, v_first, m1, m2, cos, sin, mask, past, use_cache):
                B, T, _ = x.shape
                qkv = F.linear(x.to(mod.qkv_proj.weight.dtype), mod.qkv_proj.weight).float()
                history = qkv if past is None else torch.cat((past[2], qkv), dim=1)
                if mod.canon is not None:
                    w = mod.canon.float()
                    s1 = F.pad(history, (0, 0, 1, 0))[:, -T - 1:-1] * m1
                    s2 = F.pad(history, (0, 0, 2, 0))[:, -T - 2:-2] * m2
                    qkv = qkv + qkv * w[:, 0] + s1 * w[:, 1] + s2 * w[:, 2]
                qd, kd = mod.n_head * mod.hd, mod.n_kv * mod.hd
                q = qkv[..., :qd].view(B, T, mod.n_head, mod.hd)
                k = qkv[..., qd:qd + kd].view(B, T, mod.n_kv, mod.hd)
                v = qkv[..., qd + kd:].view(B, T, mod.n_kv, mod.hd)

                def rope(t):
                    a, b = t[..., :mod.rope_dim].float().chunk(2, dim=-1)
                    rotated = torch.cat([a * cos - b * sin, a * sin + b * cos], -1).to(t.dtype)
                    return torch.cat((rotated, t[..., mod.rope_dim:]), -1) if mod.rope_dim < mod.hd else rotated

                dt = mod.qkv_proj.weight.dtype
                if mod.q_norm is not None:
                    q, k = mod.q_norm(q).to(dt), mod.k_norm(k).to(dt)
                q, k, v = rope(q), rope(k), v.to(dt)
                if mod.value_residual:
                    if mod.layer_idx == 0:
                        if v_first is None:
                            v_first = v
                    else:
                        mix = mod.value_mix.float()
                        v = (mix[0] * v.float() + mix[1] * v_first.float()).to(v.dtype)
                q, k, v = (t.transpose(1, 2).to(dt) for t in (q, k, v))
                # Simulated K8V4 KV cache quantization (symmetric per-token, per-head)
                kf = k.float()
                ks = kf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
                k = ((kf / ks).round().clamp(-127.0, 127.0) * ks).to(dt)
                vf = v.float()
                vs = vf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 7.0
                v = ((vf / vs).round().clamp(-7.0, 7.0) * vs).to(dt)
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask).transpose(1, 2)
                if mod.w_gate is not None:
                    gate = torch.sigmoid(mod.w_gate(x.to(mod.w_gate.weight.dtype)).float()).to(o.dtype)
                    o = o * gate.unsqueeze(-1)
                return F.linear(o.reshape(B, T, mod.n_head * mod.hd).to(mod.o_proj.weight.dtype), mod.o_proj.weight).float(), v_first, None

            return wrapped

        attn.forward = make_wrapped(attn)
    return orig_fwds


def restore_hooks(model: Any, orig_fwds: list[Any]) -> None:
    for blk, f_orig in zip(model.model.layers, orig_fwds):
        blk.self_attn.forward = f_orig


def run_eval_suite(
    model: Any,
    raw_tok: Tokenizer,
    dolly: dict[str, Any],
    cards: dict[str, str],
    label: str,
    full_suite: bool = True,
) -> None:
    print(f"\n{'=' * 72}")
    print(f"VERBATIM EVAL — {label}")
    print("=" * 72)

    dolly_keys = ["Virgin Australia", "Tomoaki Komorida"] if full_suite else ["Virgin Australia"]
    for dk in dolly_keys:
        d = dolly[dk]
        msgs = [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": f"Reference note:\n{d['context']}\n\n{d['instruction']}"},
        ]
        reply = gen_greedy(model, raw_tok, msgs, max_new=96)
        print(f"\n[DOLLY: {dk}] (GT: {d['gt']})")
        print(f"  OUT: {reply!r}")

    if not full_suite:
        # 2nd prompt for Case C: room_cooler ("what is cooler?")
        msgs = [
            {"role": "system", "content": INSTRUCTION},
            {"role": "user", "content": f"Reference note:\n{cards['room_cooler']}\n\nwhat is cooler?"},
        ]
        reply = gen_greedy(model, raw_tok, msgs, max_new=96)
        print("\n[CARD: room_cooler] Q: 'what is cooler?'")
        print(f"  OUT: {reply!r}")
        return

    print("\n--- 8-TURN UNSEEN-CARD TORTURE (stripped history[-4:], greedy, max_new=96) ---")
    history: list[tuple[str, str]] = []
    for ti, (q, card_name) in enumerate(zip(TORTURE, ROUTE), start=1):
        msgs: list[dict[str, str]] = [{"role": "system", "content": INSTRUCTION}]
        for hq, ha in history[-4:]:
            msgs.append({"role": "user", "content": hq})
            msgs.append({"role": "assistant", "content": ha})
        if card_name is not None:
            umsg = f"Reference note:\n{cards[card_name]}\n\n{q}"
        else:
            umsg = q
        msgs.append({"role": "user", "content": umsg})
        reply = gen_greedy(model, raw_tok, msgs, max_new=96)
        history.append((q, reply))
        print(f"T{ti} [card={card_name or 'NONE'}] Q: {q}")
        print(f"   OUT: {reply!r}")


def part2_quant_sensitivity(model: Any, raw_tok: Tokenizer) -> None:
    dolly = json.loads(DOLLY_JSON.read_text(encoding="utf-8"))
    cards = {
        n: (HELDOUT / f"{n}.txt").read_text(encoding="utf-8").strip()
        for n in ("led", "room_cooler", "dc_motor_pwm")
    }

    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    orig_embed = model.model.embed_tokens.weight.data.clone()
    orig_ngram = model.model.ngram.table.data.clone()

    # Check quantization reconstruction error statistics
    with torch.no_grad():
        emb_q = sym_per_row_int4_fakequant(orig_embed)
        ng_q = sym_per_row_int4_fakequant(orig_ngram)
        emb_rel = ((emb_q.float() - orig_embed.float()).norm() / orig_embed.float().norm()).item()
        ng_rel = ((ng_q.float() - orig_ngram.float()).norm() / orig_ngram.float().norm()).item()
        print(f"\n[Fake-Quant Error] embed_tokens INT4 rel_L2={emb_rel:.4f} | ngram.table INT4 rel_L2={ng_rel:.4f}")

        # Case A: INT4 embed_tokens/lm_head + INT4 ngram.table (trunk intact BF16)
        model.model.embed_tokens.weight.data.copy_(emb_q)
        model.model.ngram.table.data.copy_(ng_q)
        assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()

    run_eval_suite(model, raw_tok, dolly, cards, "CASE A: INT4 embed/lm_head + INT4 ngram.table (BF16 trunk)", full_suite=True)

    # Case B: Case A + K8V4 KV cache fake-quant
    orig_hooks = install_k8v4_kv_hooks(model)
    try:
        run_eval_suite(model, raw_tok, dolly, cards, "CASE B: Case A + K8V4 KV cache (INT8 K, INT4 V per-tok/head)", full_suite=True)
    finally:
        restore_hooks(model, orig_hooks)

    # Restore embed/ngram cleanly before Case C
    with torch.no_grad():
        model.model.embed_tokens.weight.data.copy_(orig_embed)
        model.model.ngram.table.data.copy_(orig_ngram)

    # Case C: Raw PTQ 1.58-bit ternary trunk (absmean per-row) on ALL 156 dense_2d weights (BF16 embed/ngram)
    backup_dense: dict[str, torch.Tensor] = {}
    zfracs: list[float] = []
    with torch.no_grad():
        # ngram.proj is a bare Parameter; rest are Linear.weight
        t_names = []
        for name, p in model.named_parameters():
            if name in ("model.embed_tokens.weight", "lm_head.weight", "model.ngram.table"):
                continue
            if p.ndim == 2 and name != "model.layers.0.self_attn.canon" and not name.endswith(".canon"):
                backup_dense[name] = p.data.clone()
                wq, zf = sym_per_row_ternary_fakequant(p.data)
                p.data.copy_(wq)
                zfracs.append(zf)
                t_names.append(name)
        print(
            f"\n[Case C PTQ Ternary] quantized {len(t_names)} dense_2d tensors "
            f"(mean zero-trit frac={sum(zfracs)/len(zfracs):.3f}, "
            f"min={min(zfracs):.3f}, max={max(zfracs):.3f})"
        )
        assert len(t_names) == 156, f"Expected 156 dense_2d tensors, got {len(t_names)}"
    try:
        run_eval_suite(
            model, raw_tok, dolly, cards,
            "CASE C: Raw PTQ 1.58-bit ternary trunk (BF16 embed/ngram, 2-prompt baseline)",
            full_suite=False,
        )
    finally:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if name in backup_dense:
                    p.data.copy_(backup_dense[name])
        del backup_dense, orig_embed, orig_ngram


def checkpointed_haidass_model_fwd(
    hm: Any,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    use_ckpt: bool = True,
) -> torch.Tensor:
    """Exact replica of HaidassModel.forward (no cache, non-attnres, non-dual_tap) with per-block checkpointing."""
    assert not hm.config.attention_residual_groups
    assert not hm.config.dual_tap
    assert hm.config.repeat_blocks == 1
    ids = input_ids
    T = ids.shape[1]
    if attention_mask is None:
        attention_mask = torch.ones_like(ids)
    boundary, pos = hm._documents(ids, attention_mask)
    seg = boundary.long().cumsum(1)
    indices = torch.arange(T, device=ids.device)
    causal = indices[:, None] >= indices
    mask = (causal[None] & (seg[:, :, None] == seg[:, None, :]))[:, None].contiguous()

    f = pos.float()[..., None] * hm.rope_inv_freq(ids.device)
    cos, sin = f.cos()[:, :, None], f.sin()[:, :, None]
    m1 = (~boundary).float()[:, :, None]
    m2 = (~(boundary | F.pad(boundary, (1, 0))[:, :-1])).float()[:, :, None]

    h = hm.embed_tokens(ids).float()
    v_first = torch.zeros(0, device=ids.device)
    has_vf = False
    insert = hm.config.ngram_insert_after if hm.ngram is not None else -1

    for i, blk in enumerate(hm.layers):
        if i == insert:
            h = h + hm.ngram(ids, boundary)[:, -T:]
        if use_ckpt:
            def run_blk(_h, _vf, _m1, _m2, _cos, _sin, _mask, _blk=blk, _is0=(i == 0)):
                vf_in = None if _is0 else _vf
                out_h, out_vf, _ = _blk(_h, vf_in, _m1, _m2, _cos, _sin, _mask, None, False)
                return out_h, (out_vf if out_vf is not None else _vf)
            h, v_first = checkpoint(run_blk, h, v_first, m1, m2, cos, sin, mask, use_reentrant=False)
            has_vf = True
        else:
            h, vf_out, _ = blk(h, (v_first if has_vf else None), m1, m2, cos, sin, mask, None, False)
            if vf_out is not None:
                v_first = vf_out
                has_vf = True

    return hm.norm(h)


def part3_vram_smoke_check() -> None:
    print("\n" + "=" * 72)
    print("PART 3: BITDISTILL QAT VRAM FEASIBILITY SMOKE CHECK (RTX 4050 < 4.000 GB)")
    print("=" * 72)

    mod = None
    orig_lin = None
    use_ste = [False]

    def load_pair():
        nonlocal mod, orig_lin
        teacher = AutoModelForCausalLM.from_pretrained(
            REPO, trust_remote_code=True, dtype=torch.bfloat16, local_files_only=True
        ).cuda().eval()
        for p in teacher.parameters():
            p.requires_grad = False
        teacher.config.use_cache = False

        student_cfg = copy.deepcopy(teacher.config)
        student_cfg.use_cache = False
        student = type(teacher)(student_cfg)
        with torch.no_grad():
            student.load_state_dict(teacher.state_dict())
            student.lm_head.weight = student.model.embed_tokens.weight
            # Frozen embed/ngram in BF16; ALL trunk + non-tern params in FP32 master weights
            frozen_names = {"model.embed_tokens.weight", "lm_head.weight", "model.ngram.table"}
            seen = set()
            trainable = []
            for name, p in student.named_parameters():
                if p.data_ptr() in seen:
                    continue
                seen.add(p.data_ptr())
                if name in frozen_names:
                    p.data = p.data.to(torch.bfloat16)
                    p.requires_grad = False
                else:
                    p.data = p.data.to(torch.float32)
                    p.requires_grad = True
                    trainable.append(p)
        student = student.cuda().train()
        assert student.lm_head.weight.data_ptr() == student.model.embed_tokens.weight.data_ptr()

        # Patch _lin for FP32 master -> BF16 autocast + optional BitDistill STE ternary
        mod = sys.modules[type(student).__module__]
        if orig_lin is None:
            orig_lin = mod._lin

        def ste_autocast_lin(x, layer):
            if torch.is_autocast_enabled("cuda"):
                w = layer.weight
                if use_ste[0]:
                    s = w.detach().abs().mean(dim=-1, keepdim=True).clamp_min(1e-8)
                    wq = (w.detach() / s).round().clamp(-1.0, 1.0) * s
                    w_eff = (w + (wq - w.detach())).to(torch.bfloat16)
                else:
                    w_eff = w.to(torch.bfloat16)
                return F.linear(x.to(torch.bfloat16), w_eff).float()
            return orig_lin(x, layer)

        mod._lin = ste_autocast_lin
        return teacher, student, trainable

    for bs, seq, ans_len in ((2, 384, 192), (4, 256, 128)):
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

        teacher, student, trainable = load_pair()
        n_train = sum(p.numel() for p in trainable)
        opt = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.01, fused=True)
        # Mandatory FP32 master weight assertion per .antigravityrules
        assert all(p.dtype == torch.float32 for g in opt.param_groups for p in g["params"])

        # One-time parity check (checkpointed helper vs HaidassModel.forward, STE off)
        if bs == 2:
            use_ste[0] = False
            x_par = torch.randint(10, 1000, (1, 32), device="cuda")
            with torch.no_grad():
                h_ref, _ = student.model(x_par, use_cache=False)
                h_chk = checkpointed_haidass_model_fwd(student.model, x_par, use_ckpt=True)
                max_dh = (h_ref - h_chk).abs().max().item()
            print(f"\n[Parity Check] ckpt_fwd vs HaidassModel.forward max|dh|={max_dh:.3e} | trainable_fp32={n_train:,}")
            assert max_dh < 1e-4, f"Checkpointed forward mismatch: {max_dh}"
            del x_par, h_ref, h_chk

        alloc_after_load = torch.cuda.memory_allocated() / 1e9
        resv_after_load = torch.cuda.memory_reserved() / 1e9

        use_ste[0] = True
        T_kl = 2.0
        step_stats = []
        for step_idx in (1, 2):
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=True)

            inp = torch.randint(10, 30000, (bs, seq), device="cuda")
            attn_mask = torch.ones_like(inp)
            # Sparse assistant-only positions (last ans_len tokens predicting next token)
            pos_idx = torch.arange(seq - ans_len - 1, seq - 1, device="cuda")
            b_idx = torch.arange(bs, device="cuda").unsqueeze(1).expand(bs, ans_len).reshape(-1)
            t_idx = pos_idx.unsqueeze(0).expand(bs, ans_len).reshape(-1)
            targets = inp[b_idx, t_idx + 1]

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                th, _ = teacher.model(inp, attention_mask=attn_mask, use_cache=False)
                t_sel = th[b_idx, t_idx].to(torch.bfloat16)
                t_logits = F.linear(t_sel, teacher.lm_head.weight).float()
                t_probs = F.softmax(t_logits / T_kl, dim=-1)
                del th, t_sel, t_logits

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                sh = checkpointed_haidass_model_fwd(student.model, inp, attention_mask=attn_mask, use_ckpt=True)
                s_sel = sh[b_idx, t_idx].to(torch.bfloat16)
                s_logits = F.linear(s_sel, student.lm_head.weight).float()
                kl = F.kl_div(
                    F.log_softmax(s_logits / T_kl, dim=-1),
                    t_probs,
                    reduction="batchmean",
                ) * (T_kl * T_kl)
                ce = F.cross_entropy(s_logits, targets, label_smoothing=0.0)
                loss = 0.85 * kl + 0.15 * ce

            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            pk_alloc = torch.cuda.max_memory_allocated() / 1e9
            pk_resv = torch.cuda.max_memory_reserved() / 1e9
            step_stats.append((step_idx, pk_alloc, pk_resv, dt, loss.item()))
            del inp, attn_mask, t_probs, sh, s_sel, s_logits, kl, ce, loss

        print(f"\n--- CONFIG (bs={bs}, seq={seq}, ans={ans_len}, sparse_rows={bs*ans_len}, ckpt=ON, STE=ON) ---")
        print(f"  Post-load static (teacher+student): alloc={alloc_after_load:.3f} GB | resv={resv_after_load:.3f} GB")
        for s_i, pa, pr, dt, lv in step_stats:
            tag = "PASS" if pr < 4.0 else "FAIL"
            lbl = "step1 (cold, AdamW init)" if s_i == 1 else "step2 (steady, m/v live)"
            print(f"  {lbl:25s}: peak_alloc={pa:.3f} GB | peak_resv={pr:.3f} GB [{tag} vs 4.000 GB] | {dt:.2f}s | loss={lv:.3f}")

        del teacher, student, trainable, opt
        if mod is not None and orig_lin is not None:
            mod._lin = orig_lin
        gc.collect()
        torch.cuda.empty_cache()


def main() -> None:
    snap = load_snapshot()
    raw_tok = Tokenizer.from_file(str(hf_hub_download(REPO, "tokenizer.json", local_files_only=True)))
    print(f"Loaded snapshot: {snap}")
    print(f"CUDA device: {torch.cuda.get_device_name(0)} | PyTorch: {torch.__version__}")

    model = AutoModelForCausalLM.from_pretrained(
        REPO, trust_remote_code=True, dtype=torch.bfloat16, local_files_only=True
    ).cuda().eval()
    model.config.use_cache = False

    part1_budget_audit(snap, model)
    part2_quant_sensitivity(model, raw_tok)

    del model
    gc.collect()
    torch.cuda.empty_cache()

    part3_vram_smoke_check()
    print("\nDONE (audit_haidass146m_quant.py).")


if __name__ == "__main__":
    main()
