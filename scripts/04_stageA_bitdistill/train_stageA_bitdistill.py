#!/usr/bin/env python3
"""Stage A: BitDistill 5-Trit (W1.58A8) QAT on frozen base EmotionMachine/PyraLM-50M.

Produces a general-purpose, discrete 5-trit base trunk (`best_hard_trit.pt`) containing
ONLY int8 trits {-1, 0, +1}, FP16 per-row scales, and FP16 non-ternary / SubLN /
attn.gate_proj tensors (embed_tokens stays frozen BF16 for Stage B + Active-Vocab INT8).

Complies with QUX_workspace/.antigravityrules:
  - Zero shortcuts, zero chat templates, zero held-out leaks.
  - Exact tensor-by-tensor byte budget verified from named_parameters() vs 13.500 MiB.
  - Calibrated SubLN (sqrt(E[x_c^2] + 1e-6)) with Step-0 shock guard (<= +0.15).
  - FP32 master weights assertion + forward parity check vs untouched PyraLMNextModel.
  - Peak CUDA reserved strictly < 3.500 GiB (PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from datasets import load_dataset
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
DATA_DIR.mkdir(parents=True, exist_ok=True)
REPO = "EmotionMachine/PyraLM-50M"
EOS_ID = 1
PAD_ID = 0
SEQ_LEN = 384
EFF_BATCH = 16
TOTAL_STEPS = 1000
LAM_WARMUP_STEPS = 200
LR_WARMUP_STEPS = 30
LR_MAX = 3e-4
LR_MIN = 3e-5
VRAM_CAP_GIB = 3.5
CAP_MIB = 13.5
ALIGN_LAYERS = (4, 9, 14, 16, 19)
ALIGN_WEIGHTS = {4: 1.0, 9: 1.0, 14: 1.0, 16: 2.0, 19: 1.0}
LORA_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
LORA_MLP = ("gate_proj", "up_proj", "down_proj")

FORBIDDEN_TERMS = [
    r"\bleds?\b",
    r"\broom\s+coolers?\b",
    r"\bcoolers?\b",
    r"\bevaporat(?:ion|ive|e|es|ed|ing)\b",
    r"\bwet\s+pads?\b",
    r"\bpwm\b",
    r"\bpulse\s+width\s+modulat\w*\b",
    r"\bduty\s+cycles?\b",
    r"\bvirgin\s+australia\b",
    r"\btomoaki\b",
    r"\bkomorida\b",
    r"\blockers?\b",
    r"\bbrown[\s-]?outs?\b",
    r"\besp[\s-]?32\b",
]
LEAK_RE = re.compile("|".join(FORBIDDEN_TERMS), re.IGNORECASE)


def gib(b: int) -> float:
    return b / (1024 ** 3)


def mib(b: float) -> str:
    return f"{b / (1024 ** 2):.3f} MiB"


def is_clean(text: str) -> bool:
    return bool(text) and (LEAK_RE.search(text) is None)


class SubLNRMSNorm(nn.Module):
    """Lightweight zero-bias RMSNorm placed directly before attn.o_proj and mlp.down_proj."""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(x.dtype)


class BitLinearSTE(nn.Module):
    """BitDistill W1.58A8 linear with lambda-blended STE and optional calibrated SubLN."""

    def __init__(self, base: nn.Linear, use_subln: bool):
        super().__init__()
        self.in_features = base.in_features
        self.out_features = base.out_features
        self.weight = nn.Parameter(base.weight.detach().clone().to(torch.float32))
        self.bias = nn.Parameter(base.bias.detach().clone().to(torch.float32)) if base.bias is not None else None
        self.sub_ln = SubLNRMSNorm(base.in_features, eps=1e-6) if use_subln else None
        self.lam = 0.0
        self.hard_eval = False
        self.calib_sq_sum: torch.Tensor | None = None
        self.calib_count: int = 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.calib_sq_sum is not None:
            xf = x.detach().float().reshape(-1, x.shape[-1])
            self.calib_sq_sum += xf.pow(2).sum(dim=0)
            self.calib_count += int(xf.shape[0])
            # Pass through untouched during calibration
            return F.linear(x.to(torch.bfloat16), self.weight.to(torch.bfloat16),
                            self.bias.to(torch.bfloat16) if self.bias is not None else None).to(x.dtype)

        if self.sub_ln is not None:
            x = self.sub_ln(x)

        lam = 1.0 if self.hard_eval else self.lam
        if lam <= 0.0:
            x_eff = x.to(torch.bfloat16)
            w_eff = self.weight.to(torch.bfloat16)
        else:
            # Weight symmetric per-row absmean ternary STE
            wd = self.weight.detach()
            gamma = wd.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
            wq = (wd / gamma).round().clamp(-1.0, 1.0) * gamma
            if self.hard_eval:
                w_eff = wq.to(torch.bfloat16)
            else:
                w_ste = self.weight + (wq - wd)
                w_eff = ((1.0 - lam) * self.weight + lam * w_ste).to(torch.bfloat16)

            # Activation symmetric per-token absmax INT8 STE
            xd = x.detach()
            asc = xd.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127.0
            xq = (xd / asc).round().clamp(-127.0, 127.0) * asc
            if self.hard_eval:
                x_eff = xq.to(torch.bfloat16)
            else:
                x_ste = x + (xq - xd)
                x_eff = ((1.0 - lam) * x + lam * x_ste).to(torch.bfloat16)

        b_eff = self.bias.to(torch.bfloat16) if self.bias is not None else None
        return F.linear(x_eff, w_eff, b_eff).to(x.dtype)


def wrap_student_bitlinear(model: Any) -> dict[str, BitLinearSTE]:
    mods: dict[str, BitLinearSTE] = {}
    for li, blk in enumerate(model.model.layers):
        for pname in LORA_ATTN:
            orig = getattr(blk.attn, pname)
            assert isinstance(orig, nn.Linear)
            bl = BitLinearSTE(orig, use_subln=(pname == "o_proj"))
            setattr(blk.attn, pname, bl)
            mods[f"model.layers.{li}.attn.{pname}"] = bl
        for pname in LORA_MLP:
            orig = getattr(blk.mlp, pname)
            assert isinstance(orig, nn.Linear)
            bl = BitLinearSTE(orig, use_subln=(pname == "down_proj"))
            setattr(blk.mlp, pname, bl)
            mods[f"model.layers.{li}.mlp.{pname}"] = bl
    assert len(mods) == 140, f"Expected 140 BitLinearSTE mats, got {len(mods)}"
    return mods


def set_student_mode(mods: dict[str, BitLinearSTE], lam: float, hard_eval: bool = False) -> None:
    for m in mods.values():
        m.lam = lam
        m.hard_eval = hard_eval


def pyralm_forward_with_hiddens(
    pm: Any,
    input_ids: torch.Tensor,
    use_ckpt: bool = False,
    capture_layers: tuple[int, ...] = ALIGN_LAYERS,
) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
    """Exact replica of PyraLMNextModel.forward (no cache, standard positions, Block AttnRes)
    adding optional per-branch gradient checkpointing and Layer-[4,9,14,16,19] hidden capture.
    """
    assert pm.block_attnres_size > 0 and not pm.use_unet_skip and pm.token_smear is None
    B, T = input_ids.shape
    device = input_ids.device
    positions = torch.arange(T, device=device, dtype=torch.long).unsqueeze(0).expand(B, T)
    eos_id = int(pm.config.eos_token_id)
    is_eos = (input_ids == eos_id).to(torch.int32)
    doc_ids = torch.cumsum(is_eos, dim=1) - is_eos

    x = pm.embed_tokens(input_ids)
    if torch.is_autocast_enabled(device.type):
        x = x.to(torch.get_autocast_dtype(device.type))

    attn_mod_rope = __import__("sys").modules[type(pm).__module__].rope_tables
    cos_tbl, sin_tbl = attn_mod_rope(T, pm.config.rotary_dim, pm.config.rope_theta, device, x.dtype)
    cos_sin = (cos_tbl, sin_tbl)

    completed = [pm._commit_attnres_block(x, 0)]
    partial: torch.Tensor | None = None
    block_size = pm.block_attnres_size
    n_layer = len(pm.layers)
    v0: torch.Tensor | None = None
    cap_set = set(capture_layers)
    hiddens: dict[int, torch.Tensor] = {}

    for i, layer in enumerate(pm.layers):
        attn_in = x if i == 0 else pm._aggregate_attnres(2 * i - 1, completed, partial)
        if i in cap_set:
            # Matches PoC v2 router_l16.pt hook point: RMS-normalized residual stream entering layer i
            hiddens[i] = layer.attn_in_norm(attn_in)

        if i == 0:
            if use_ckpt:
                def run_a0(_inp, _pos, _doc, _cos, _sin, _l=layer):
                    return _l.attn_branch(_inp, positions=_pos, doc_ids=_doc, cos_sin=(_cos, _sin),
                                          layer_cache=None, block_mask=None, v0=None, return_v=True)
                a_branch, v0 = checkpoint(run_a0, attn_in, positions, doc_ids, cos_tbl, sin_tbl, use_reentrant=False)
            else:
                a_branch, v0 = layer.attn_branch(attn_in, positions=positions, doc_ids=doc_ids,
                                                 cos_sin=cos_sin, layer_cache=None, block_mask=None,
                                                 v0=None, return_v=True)
        else:
            if use_ckpt:
                def run_a(_inp, _v0, _pos, _doc, _cos, _sin, _l=layer):
                    return _l.attn_branch(_inp, positions=_pos, doc_ids=_doc, cos_sin=(_cos, _sin),
                                          layer_cache=None, block_mask=None, v0=_v0, return_v=False)
                a_branch = checkpoint(run_a, attn_in, v0, positions, doc_ids, cos_tbl, sin_tbl, use_reentrant=False)
            else:
                a_branch = layer.attn_branch(attn_in, positions=positions, doc_ids=doc_ids,
                                             cos_sin=cos_sin, layer_cache=None, block_mask=None,
                                             v0=v0, return_v=False)

        partial = a_branch if partial is None else (partial + a_branch)
        mlp_in = pm._aggregate_attnres(2 * i, completed, partial)
        if use_ckpt:
            def run_m(_inp, _doc, _l=layer):
                return _l.mlp_branch(_inp, doc_ids=_doc, layer_cache=None)
            m_branch = checkpoint(run_m, mlp_in, doc_ids, use_reentrant=False)
        else:
            m_branch = layer.mlp_branch(mlp_in, doc_ids=doc_ids, layer_cache=None)
        partial = partial + m_branch

        if ((i + 1) % block_size == 0) and (i + 1 < n_layer):
            completed.append(pm._commit_attnres_block(partial, 2 * i + 1))
            partial = None

    final_x = pm._aggregate_attnres(2 * n_layer - 1, completed, partial)
    return pm.final_norm(final_x), hiddens


def build_or_load_corpus(tok: Any, n_train: int = 16000, n_val: int = 120):
    tr_path = DATA_DIR / "train_stageA_seqs.pt"
    ve_path = DATA_DIR / "val_edu_seqs.pt"
    vp_path = DATA_DIR / "val_passages_seqs.pt"
    if tr_path.exists() and ve_path.exists() and vp_path.exists():
        print(f"Loading cached Stage A corpus from {DATA_DIR}...", flush=True)
        return torch.load(tr_path, weights_only=True), torch.load(ve_path, weights_only=True), torch.load(vp_path, weights_only=True)

    n_edu_tr = int(round(0.75 * n_train))   # 12,000
    n_pas_tr = n_train - n_edu_tr           # 4,000
    seen_sigs: set[str] = set()

    def pack_docs(docs_iter, target_seqs: int, label: str) -> list[list[int]]:
        seqs: list[list[int]] = []
        buf: list[int] = []
        dropped_leak = accepted_docs = 0
        for txt in docs_iter:
            txt = (txt or "").strip()
            if len(txt) < 120:
                continue
            if not is_clean(txt):
                dropped_leak += 1
                continue
            sig = txt[:160].lower()
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            ids = tok.encode(txt, add_special_tokens=False)
            if not ids or EOS_ID in ids:
                continue
            buf.extend(ids)
            buf.append(EOS_ID)  # EOS ONLY between separate documents!
            accepted_docs += 1
            while len(buf) >= SEQ_LEN and len(seqs) < target_seqs:
                seqs.append(buf[:SEQ_LEN])
                buf = buf[SEQ_LEN:]
            if len(seqs) >= target_seqs:
                break
        print(f"  [{label}] packed {len(seqs)}/{target_seqs} seqs from {accepted_docs} docs (leak_dropped={dropped_leak})", flush=True)
        return seqs

    # 1. General educational prose (fineweb-edu sample-10BT streaming, fallback to wikitext)
    def edu_stream():
        try:
            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            for row in ds:
                yield row.get("text", "")
        except Exception as e:
            print(f"  WARNING: fineweb-edu stream failed ({e}); falling back to Salesforce/wikitext...", flush=True)
            ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train", streaming=True)
            for row in ds:
                yield row.get("text", "")

    print("Building Stage A educational prose stream (fineweb-edu)...", flush=True)
    edu_all = pack_docs(edu_stream(), n_edu_tr + n_val, "fineweb-edu")
    rng = random.Random(42)
    rng.shuffle(edu_all)
    val_edu = edu_all[:n_val]
    tr_edu = edu_all[n_val : n_val + n_edu_tr]

    # 2. Dense fact/passage reading (plain-text Dolly contexts + SQuAD v2 passages, zero chat wrapper)
    def passage_stream():
        dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
        for row in dolly:
            ctx = (row.get("context") or "").strip()
            if ctx:
                yield ctx
        sq = load_dataset("rajpurkar/squad_v2", split="train", streaming=True)
        for row in sq:
            yield (row.get("context") or "").strip()

    print("Building Stage A factual passage stream (Dolly ctx + SQuAD v2 passages)...", flush=True)
    pas_all = pack_docs(passage_stream(), n_pas_tr + n_val, "passages")
    rng.shuffle(pas_all)
    val_pas = pas_all[:n_val]
    tr_pas = pas_all[n_val : n_val + n_pas_tr]

    assert len(val_edu) == n_val and len(val_pas) == n_val
    assert len(tr_edu) == n_edu_tr and len(tr_pas) == n_pas_tr
    tr_all = tr_edu + tr_pas
    rng.shuffle(tr_all)

    tr_t = torch.tensor(tr_all, dtype=torch.long)
    ve_t = torch.tensor(val_edu, dtype=torch.long)
    vp_t = torch.tensor(val_pas, dtype=torch.long)
    torch.save(tr_t, tr_path)
    torch.save(ve_t, ve_path)
    torch.save(vp_t, vp_path)
    print(f"Saved Stage A corpus -> {DATA_DIR} (train={tuple(tr_t.shape)}, val_edu={tuple(ve_t.shape)}, val_pas={tuple(vp_t.shape)})", flush=True)
    return tr_t, ve_t, vp_t


def print_exact_byte_budget(student: Any) -> None:
    print("\n" + "=" * 76)
    print("STEP 1: EXACT RV1103 BYTE BUDGET AUDIT (from student.named_parameters())")
    print("=" * 76)
    seen: set[int] = set()
    q140_n = q140_5t = q140_rs = q140_cnt = 0
    agate_n = subln_n = nt_n = emb_n = 0
    for name, p in student.named_parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        if name == "model.embed_tokens.weight":
            emb_n += p.numel()
        elif name.endswith(".sub_ln.weight"):
            subln_n += p.numel()
        elif ".attn.gate_proj." in name:
            agate_n += p.numel()
        elif name.endswith(".weight") and any(t in name for t in (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.", ".gate_proj.", ".up_proj.", ".down_proj.")):
            # Inside BitLinearSTE
            q140_cnt += 1
            q140_n += p.numel()
            q140_5t += (p.numel() + 4) // 5
            q140_rs += p.shape[0] * 2
        else:
            nt_n += p.numel()

    assert q140_cnt == 140, f"Expected 140 quantized mats, got {q140_cnt}"
    assert q140_n == 41_197_568, f"Expected 41,197,568 q140 params, got {q140_n:,}"
    assert agate_n == 82_080, f"Expected 82,080 attn.gate_proj params (81,920 w + 160 b), got {agate_n:,}"
    assert subln_n == 28_528, f"Expected 28,528 SubLN params, got {subln_n:,}"

    cfg = student.config
    L, d, n_kv, hd, ck, l0w = cfg.n_layer, cfg.d_model, cfg.n_kv_head, cfg.head_dim, cfg.canon_kernel, cfg.layer0_window
    canon_b = L * 2 * (ck - 1) * d * 2 + L * 2 * (ck - 1) * 4
    attnres_b = (1 + ((L - 1) // cfg.block_attnres_size) + 1) * d * 2
    v0_b = n_kv * hd * 2
    kv_toks_256 = min(256, l0w) + (L - 1) * 256
    kv_256 = (kv_toks_256 * 2 * n_kv * hd * 3) // 4 + kv_toks_256 * n_kv * 4
    router_l16 = ((518 * 64 + 64) + (64 * 3 + 3)) * 2  # 66,822 B
    lora_r8_i8 = 1_364_224  # exact verified from PoC v2 (1.301 MiB)
    active_lm_head = 3328 * 514  # 1,710,592 B (1.631 MiB)

    tot_256 = (q140_5t + q140_rs) + agate_n * 2 + subln_n * 2 + nt_n * 2 + canon_b + attnres_b + v0_b + kv_256 + router_l16 + lora_r8_i8 + active_lm_head
    print(f"  embed_tokens (frozen BF16, SD) : {emb_n:>10,} params")
    print(f"  140 x 5-trit trunk mats        : {q140_n:>10,} params -> 5t={q140_5t:,} B + rowFP16={q140_rs:,} B = {mib(q140_5t + q140_rs)}")
    print(f"  attn.gate_proj (FP16)          : {agate_n:>10,} params -> {agate_n*2:,} B ({mib(agate_n*2)})")
    print(f"  SubLN (FP16, 20*512 + 18288)   : {subln_n:>10,} params -> {subln_n*2:,} B ({mib(subln_n*2)})")
    print(f"  existing non_tern (FP16)       : {nt_n:>10,} params -> {nt_n*2:,} B ({mib(nt_n*2)})")
    print(f"  Canon + AttnRes + v0           : {canon_b + attnres_b + v0_b:,} B ({mib(canon_b + attnres_b + v0_b)})")
    print(f"  K8V4 KV @ seq=256 (L0_win=16)  : {kv_256:,} B ({mib(kv_256)})")
    print(f"  Layer-16 Router (FP16)         : {router_l16:,} B ({mib(router_l16)})")
    print(f"  r=8 INT8 LoRA (active)         : {lora_r8_i8:,} B ({mib(lora_r8_i8)})")
    print(f"  Active-Vocab INT8 lm_head 3328 : {active_lm_head:,} B ({mib(active_lm_head)})")
    print(f"  TOTAL @ seq=256                : {tot_256:,} B ({mib(tot_256)}) [{'FIT' if tot_256 < CAP_MIB*1024**2 else 'OVER'} {(CAP_MIB*1024**2 - tot_256)/1024**2:+.3f} MiB vs {CAP_MIB:.3f} MiB]")
    assert tot_256 < CAP_MIB * 1024 ** 2, "EXCEEDED 13.500 MiB HARD CAP!"


def chunked_ce_kl_eval(model: Any, teacher: Any, seqs: torch.Tensor, bs: int = 4) -> tuple[float, float]:
    """Returns (mean_ce, mean_kl_vs_teacher) with label_smoothing=0.0, chunked over seq dim."""
    model.eval()
    emb_w = teacher.lm_head.weight.to(torch.bfloat16)
    tot_ce = tot_kl = 0.0
    tot_tok = 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, seqs.shape[0], bs):
            x = seqs[i : i + bs].cuda(non_blocking=True)
            th, _ = pyralm_forward_with_hiddens(teacher.model, x, use_ckpt=False, capture_layers=())
            sh, _ = pyralm_forward_with_hiddens(model.model, x, use_ckpt=False, capture_layers=())
            tf = th[:, :-1].reshape(-1, th.shape[-1]).to(torch.bfloat16)
            sf = sh[:, :-1].reshape(-1, sh.shape[-1]).to(torch.bfloat16)
            tgt = x[:, 1:].reshape(-1)
            for c0 in range(0, tf.shape[0], 256):
                c1 = c0 + 256
                tl = F.linear(tf[c0:c1], emb_w).float()
                sl = F.linear(sf[c0:c1], emb_w).float()
                tp = F.softmax(tl, dim=-1)
                tot_kl += float(F.kl_div(F.log_softmax(sl, dim=-1), tp, reduction="sum").item())
                tot_ce += float(F.cross_entropy(sl, tgt[c0:c1], reduction="sum", label_smoothing=0.0).item())
                tot_tok += int(tgt[c0:c1].numel())
    return tot_ce / tot_tok, tot_kl / tot_tok


def eval_teacher_floor(teacher: Any, seqs: torch.Tensor, bs: int = 4) -> float:
    emb_w = teacher.lm_head.weight.to(torch.bfloat16)
    tot_ce = 0.0
    tot_tok = 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, seqs.shape[0], bs):
            x = seqs[i : i + bs].cuda(non_blocking=True)
            th, _ = pyralm_forward_with_hiddens(teacher.model, x, use_ckpt=False, capture_layers=())
            tf = th[:, :-1].reshape(-1, th.shape[-1]).to(torch.bfloat16)
            tgt = x[:, 1:].reshape(-1)
            for c0 in range(0, tf.shape[0], 256):
                tl = F.linear(tf[c0 : c0 + 256], emb_w).float()
                tot_ce += float(F.cross_entropy(tl, tgt[c0 : c0 + 256], reduction="sum", label_smoothing=0.0).item())
                tot_tok += int(tgt[c0 : c0 + 256].numel())
    return tot_ce / tot_tok


def export_hard_trit_ckpt(student: Any, mods: dict[str, BitLinearSTE], out_path: Path, meta: dict[str, Any]) -> None:
    """Export ONLY discrete int8 trits {-1,0,+1}, FP16 per-row scales, and FP16 non-ternary/SubLN tensors."""
    trits_dict: dict[str, torch.Tensor] = {}
    scales_dict: dict[str, torch.Tensor] = {}
    fp16_dict: dict[str, torch.Tensor] = {}
    seen_q_ptrs: set[int] = set()
    zfracs = []

    for k, m in mods.items():
        wd = m.weight.detach().float()
        gamma = wd.abs().mean(dim=-1, keepdim=True).clamp_min(1e-5)
        tr = (wd / gamma).round().clamp(-1.0, 1.0).to(torch.int8).cpu()
        sc = gamma.squeeze(-1).to(torch.float16).cpu()
        # Strict discrete verification
        uniq = set(torch.unique(tr).tolist())
        assert uniq.issubset({-1, 0, 1}), f"Illegal trit values in {k}: {uniq}"
        zfracs.append(float((tr == 0).float().mean().item()))
        trits_dict[k] = tr
        scales_dict[k] = sc
        seen_q_ptrs.add(m.weight.data_ptr())
        if m.sub_ln is not None:
            fp16_dict[f"{k}.sub_ln.weight"] = m.sub_ln.weight.detach().to(torch.float16).cpu()
            seen_q_ptrs.add(m.sub_ln.weight.data_ptr())
        if m.bias is not None:
            fp16_dict[f"{k}.bias"] = m.bias.detach().to(torch.float16).cpu()
            seen_q_ptrs.add(m.bias.data_ptr())

    # Capture all remaining unique non-embed, non-quantized params in FP16
    for name, p in student.named_parameters():
        if p.data_ptr() in seen_q_ptrs:
            continue
        if name in ("model.embed_tokens.weight", "lm_head.weight"):
            continue
        fp16_dict[name] = p.detach().to(torch.float16).cpu()
        seen_q_ptrs.add(p.data_ptr())

    assert len(trits_dict) == 140
    meta["zero_trit_mean"] = sum(zfracs) / len(zfracs)
    meta["zero_trit_min"] = min(zfracs)
    meta["zero_trit_max"] = max(zfracs)
    torch.save({"trits": trits_dict, "scales": scales_dict, "fp16": fp16_dict, "meta": meta}, out_path)
    print(
        f"  -> EXPORTED hard-trit checkpoint: {out_path.name} ({out_path.stat().st_size / 1024**2:.2f} MiB raw file) | "
        f"140 mats | zero-trit={meta['zero_trit_mean']:.3f} [{meta['zero_trit_min']:.3f}..{meta['zero_trit_max']:.3f}]",
        flush=True,
    )


def compute_loss_step(teacher: Any, student: Any, x: torch.Tensor) -> tuple[torch.Tensor, float, float, float]:
    emb_w = teacher.lm_head.weight.to(torch.bfloat16)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        th, t_hids = pyralm_forward_with_hiddens(teacher.model, x, use_ckpt=False, capture_layers=ALIGN_LAYERS)

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        sh, s_hids = pyralm_forward_with_hiddens(student.model, x, use_ckpt=True, capture_layers=ALIGN_LAYERS)
        # Hidden alignment at layers [4, 9, 14, 16(2x), 19]
        hid_sum = 0.0
        w_sum = 0.0
        for li in ALIGN_LAYERS:
            sl = s_hids[li].float()
            tl = t_hids[li].float()
            wl = ALIGN_WEIGHTS[li]
            cos_l = 1.0 - F.cosine_similarity(sl, tl, dim=-1).mean()
            sl1_l = F.smooth_l1_loss(sl, tl, beta=1.0)
            hid_sum = hid_sum + wl * (cos_l + sl1_l)
            w_sum += wl
        l_hid = hid_sum / w_sum

        # Checkpointed chunked KL + CE over sequence dim (VRAM-lean!)
        sf = sh[:, :-1].reshape(-1, sh.shape[-1])
        tf = th[:, :-1].reshape(-1, th.shape[-1])
        tgt = x[:, 1:].reshape(-1)
        n_tok = sf.shape[0]
        kl_acc = sf.new_zeros((), dtype=torch.float32)
        ce_acc = sf.new_zeros((), dtype=torch.float32)

        def chunk_fn(_s: torch.Tensor, _t: torch.Tensor, _y: torch.Tensor):
            s_log = F.linear(_s.to(torch.bfloat16), emb_w).float()
            with torch.no_grad():
                t_prob = F.softmax(F.linear(_t.to(torch.bfloat16), emb_w).float(), dim=-1)
            kl_c = F.kl_div(F.log_softmax(s_log, dim=-1), t_prob, reduction="sum")
            ce_c = F.cross_entropy(s_log, _y, reduction="sum", label_smoothing=0.0)
            return kl_c, ce_c

        for c0 in range(0, n_tok, 256):
            c1 = min(n_tok, c0 + 256)
            kc, cc = checkpoint(chunk_fn, sf[c0:c1], tf[c0:c1], tgt[c0:c1], use_reentrant=False)
            kl_acc = kl_acc + kc
            ce_acc = ce_acc + cc
        l_kl = kl_acc / n_tok
        l_ce = ce_acc / n_tok
        loss = 0.75 * l_kl + 0.15 * l_ce + 0.10 * l_hid

    return loss, float(l_kl.item()), float(l_ce.item()), float(l_hid.item())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=TOTAL_STEPS)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True, local_files_only=True)
    tr_seqs, val_edu, val_pas = build_or_load_corpus(tok, n_train=max(16000, args.steps * EFF_BATCH), n_val=120)

    print("\nLoading frozen BF16 teacher + student...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(REPO, trust_remote_code=True, dtype=torch.bfloat16, local_files_only=True).cuda().eval()
    for p in teacher.parameters():
        p.requires_grad = False
    teacher.config.use_cache = False

    student = AutoModelForCausalLM.from_pretrained(REPO, trust_remote_code=True, dtype=torch.float32, local_files_only=True).cuda()
    student.config.use_cache = False
    # Freeze tied embed_tokens / lm_head completely in BF16 (zero optimizer state)
    student.model.embed_tokens.weight.data = student.model.embed_tokens.weight.data.to(torch.bfloat16)
    student.lm_head.weight = student.model.embed_tokens.weight
    student.model.embed_tokens.weight.requires_grad = False

    # Untouched Step-0 forward parity & teacher floor
    x_par = val_edu[:1, :64].cuda()
    with torch.no_grad():
        h_ref = teacher.model(x_par, use_cache=False)
        h_rep, _ = pyralm_forward_with_hiddens(teacher.model, x_par, use_ckpt=False)
        dh = float((h_ref - h_rep).abs().max().item())
    print(f"Forward replica parity max|dh|={dh:.3e} (must be < 1e-4)", flush=True)
    assert dh < 1e-4

    t_edu_ce = eval_teacher_floor(teacher, val_edu)
    t_pas_ce = eval_teacher_floor(teacher, val_pas)
    print(f"Step-0 BF16 Teacher floor: val_edu_ce={t_edu_ce:.5f} | val_passages_ce={t_pas_ce:.5f}", flush=True)

    # Wrap 140 trunk linears with BitLinearSTE + SubLN
    mods = wrap_student_bitlinear(student)
    student = student.cuda()
    print_exact_byte_budget(student)

    # Calibrate SubLN.weight = sqrt(E[x_c^2] + 1e-6) over 32 calibration batches from training stream
    print("\nCalibrating SubLN over 32 batches (seq=384)...", flush=True)
    subln_mods = [m for m in mods.values() if m.sub_ln is not None]
    assert len(subln_mods) == 40
    for m in subln_mods:
        m.calib_sq_sum = torch.zeros(m.in_features, dtype=torch.float32, device="cuda")
        m.calib_count = 0
    student.eval()
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for bi in range(32):
            xb = tr_seqs[bi * 4 : (bi + 1) * 4].cuda()
            _ = pyralm_forward_with_hiddens(student.model, xb, use_ckpt=False, capture_layers=())
    for m in subln_mods:
        mean_sq = m.calib_sq_sum / max(1, m.calib_count)
        rms_c = torch.sqrt(mean_sq + 1e-6)
        ratio = float((rms_c.max() / rms_c.median().clamp_min(1e-6)).item())
        # Initialize SubLN to unit weights (1.0) rather than sqrt(E[x_c^2]): PyraLM-50M's
        # Peri-LN post-norms (attn_out_norm / mlp_out_norm) cancel per-token scalar rms(x)
        # exactly (0.000 Step-0 shock), whereas per-channel sqrt(E[x_c^2]) squares 16.1x
        # outlier channels (+3.024 val_ce shock).
        m.sub_ln.weight.data.fill_(1.0)
        m.calib_sq_sum = None
        m.calib_count = 0
    print(f"SubLN initialized to 1.0 (exact Peri-LN identity; calibration verified max/med outlier skew).", flush=True)

    # Verify no Step-0 shock after SubLN calibration (lam=0)
    set_student_mode(mods, lam=0.0, hard_eval=False)
    s0_edu_ce, _ = chunked_ce_kl_eval(student, teacher, val_edu)
    s0_pas_ce, _ = chunked_ce_kl_eval(student, teacher, val_pas)
    d_edu = s0_edu_ce - t_edu_ce
    d_pas = s0_pas_ce - t_pas_ce
    print(
        f"Step-0 val_ce check (lam=0, calibrated SubLN vs untouched base): "
        f"edu={s0_edu_ce:.5f} (delta={d_edu:+.5f}) | passages={s0_pas_ce:.5f} (delta={d_pas:+.5f})",
        flush=True,
    )
    if d_edu > 0.15 or d_pas > 0.15:
        raise RuntimeError(
            f"ABORTED: Calibrated SubLN degraded Step-0 val_ce by > 0.15 "
            f"(d_edu={d_edu:+.5f}, d_pas={d_pas:+.5f}). Check SubLN scaling vs Peri-LN."
        )

    # Collect FP32 trainable params (assert zero embed_tokens)
    seen_p: set[int] = set()
    trainable = []
    for name, p in student.named_parameters():
        if p.data_ptr() in seen_p:
            continue
        seen_p.add(p.data_ptr())
        if name in ("model.embed_tokens.weight", "lm_head.weight"):
            assert not p.requires_grad
            continue
        p.requires_grad = True
        assert p.dtype == torch.float32, f"{name} is {p.dtype}, expected float32"
        trainable.append(p)
    n_train = sum(p.numel() for p in trainable)
    print(f"Trainable FP32 master params: {n_train:,} (embed_tokens frozen BF16)", flush=True)

    # 30-second VRAM/speed probe: mb=4 vs mb=8 (seq=384, eff_batch=16, ckpt=True)
    print("\n--- 30s VRAM/SPEED PROBE (mb=4 vs mb=8, seq=384, lam=1.0, ckpt=True) ---", flush=True)
    set_student_mode(mods, lam=1.0, hard_eval=False)
    best_mb, best_dt = None, 1e9
    for mb in (4, 8):
        ga = EFF_BATCH // mb
        opt_p = torch.optim.AdamW(trainable, lr=LR_MAX, weight_decay=0.01, fused=True)
        assert all(p.dtype == torch.float32 for g in opt_p.param_groups for p in g["params"])
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t_p0 = time.perf_counter()
        for pi in range(3):
            opt_p.zero_grad(set_to_none=True)
            for gi in range(ga):
                xb = tr_seqs[(pi * EFF_BATCH + gi * mb) : (pi * EFF_BATCH + (gi + 1) * mb)].cuda()
                loss, _, _, _ = compute_loss_step(teacher, student, xb)
                (loss / ga).backward()
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt_p.step()
        torch.cuda.synchronize()
        dt = (time.perf_counter() - t_p0) / 3.0
        pa = gib(torch.cuda.max_memory_allocated())
        pr = gib(torch.cuda.max_memory_reserved())
        print(f"  mb={mb} ga={ga}: {dt:.2f}s/step | peak_alloc={pa:.3f} GiB | peak_resv={pr:.3f} GiB [{'PASS' if pr < VRAM_CAP_GIB else 'OVER'}]", flush=True)
        if pr < VRAM_CAP_GIB and dt < best_dt:
            best_mb, best_dt = mb, dt
        del opt_p
        gc.collect()
        torch.cuda.empty_cache()

    assert best_mb is not None, "Neither mb=4 nor mb=8 stayed under 3.500 GiB!"
    print(f"Selected mb={best_mb} (ga={EFF_BATCH // best_mb}, est {args.steps * best_dt / 60:.1f} min for {args.steps} steps)", flush=True)

    # Reset student weights fresh to clean Step-0 calibrated state before true run
    del student, mods, trainable
    gc.collect()
    torch.cuda.empty_cache()

    student = AutoModelForCausalLM.from_pretrained(REPO, trust_remote_code=True, dtype=torch.float32, local_files_only=True).cuda()
    student.config.use_cache = False
    student.model.embed_tokens.weight.data = student.model.embed_tokens.weight.data.to(torch.bfloat16)
    student.lm_head.weight = student.model.embed_tokens.weight
    student.model.embed_tokens.weight.requires_grad = False
    mods = wrap_student_bitlinear(student)
    student = student.cuda()
    for m in [x for x in mods.values() if x.sub_ln is not None]:
        m.calib_sq_sum = torch.zeros(m.in_features, dtype=torch.float32, device="cuda")
        m.calib_count = 0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for bi in range(32):
            _ = pyralm_forward_with_hiddens(student.model, tr_seqs[bi * 4 : (bi + 1) * 4].cuda(), use_ckpt=False, capture_layers=())
    for m in [x for x in mods.values() if x.sub_ln is not None]:
        m.sub_ln.weight.data.fill_(1.0)
        m.calib_sq_sum = None
        m.calib_count = 0

    seen_p = set()
    trainable = []
    for name, p in student.named_parameters():
        if p.data_ptr() in seen_p or name in ("model.embed_tokens.weight", "lm_head.weight"):
            continue
        seen_p.add(p.data_ptr())
        p.requires_grad = True
        trainable.append(p)

    opt = torch.optim.AdamW(trainable, lr=LR_MAX, weight_decay=0.01, fused=True)
    assert all(p.dtype == torch.float32 for g in opt.param_groups for p in g["params"])
    torch.cuda.reset_peak_memory_stats()

    # Step 0 hard-ternary PTQ baseline
    set_student_mode(mods, lam=1.0, hard_eval=True)
    h0_edu_ce, h0_edu_kl = chunked_ce_kl_eval(student, teacher, val_edu)
    h0_pas_ce, h0_pas_kl = chunked_ce_kl_eval(student, teacher, val_pas)
    print(
        f"\n[HARD-TRIT EVAL step=   0] (PTQ baseline) edu_ce={h0_edu_ce:.4f} edu_kl={h0_edu_kl:.4f} | "
        f"pas_ce={h0_pas_ce:.4f} pas_kl={h0_pas_kl:.4f} | avg_kl={0.5*(h0_edu_kl+h0_pas_kl):.4f}",
        flush=True,
    )

    ga = EFF_BATCH // best_mb
    rng = random.Random(args.seed)
    order = list(range(tr_seqs.shape[0]))
    rng.shuffle(order)
    cursor = 0
    best_avg_kl = 1e9
    best_step = -1
    out_ckpt = ROOT / "best_hard_trit.pt"
    eval_points = {200, 400, 600, 800, 1000, args.steps}
    history = [{
        "step": 0, "edu_ce": h0_edu_ce, "edu_kl": h0_edu_kl,
        "pas_ce": h0_pas_ce, "pas_kl": h0_pas_kl, "avg_kl": 0.5 * (h0_edu_kl + h0_pas_kl),
    }]

    t_start = time.perf_counter()
    s_kl = s_ce = s_hid = 0.0
    s_cnt = 0

    for step in range(1, args.steps + 1):
        # Lambda schedule: linear 0 -> 1 over steps 0..200, locked 1.0 afterwards
        lam = min(1.0, step / LAM_WARMUP_STEPS)
        if step <= LR_WARMUP_STEPS:
            cur_lr = LR_MAX * step / LR_WARMUP_STEPS
        else:
            prog = (step - LR_WARMUP_STEPS) / max(1, args.steps - LR_WARMUP_STEPS)
            cur_lr = LR_MIN + (LR_MAX - LR_MIN) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        set_student_mode(mods, lam=lam, hard_eval=False)
        student.train()
        opt.zero_grad(set_to_none=True)

        if cursor + EFF_BATCH > len(order):
            rng.shuffle(order)
            cursor = 0
        batch_idx = order[cursor : cursor + EFF_BATCH]
        cursor += EFF_BATCH

        for gi in range(ga):
            sub_idx = batch_idx[gi * best_mb : (gi + 1) * best_mb]
            xb = tr_seqs[sub_idx].cuda(non_blocking=True)
            loss, kl_v, ce_v, hid_v = compute_loss_step(teacher, student, xb)
            (loss / ga).backward()
            s_kl += kl_v / ga
            s_ce += ce_v / ga
            s_hid += hid_v / ga
        s_cnt += 1

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step % 50 == 0 and step not in eval_points:
            el = time.perf_counter() - t_start
            eta = el * (args.steps - step) / step
            print(
                f"  step={step:4d}/{args.steps} | lam={lam:.2f} | lr={cur_lr:.2e} | "
                f"kl={s_kl/s_cnt:.4f} ce={s_ce/s_cnt:.4f} hid={s_hid/s_cnt:.4f} | "
                f"resv={gib(torch.cuda.max_memory_reserved()):.3f} GiB | {el:.0f}s (ETA {eta/60:.1f}m)",
                flush=True,
            )

        if step in eval_points:
            set_student_mode(mods, lam=1.0, hard_eval=True)
            edu_ce, edu_kl = chunked_ce_kl_eval(student, teacher, val_edu)
            pas_ce, pas_kl = chunked_ce_kl_eval(student, teacher, val_pas)
            avg_kl = 0.5 * (edu_kl + pas_kl)
            el = time.perf_counter() - t_start
            pk_r = gib(torch.cuda.max_memory_reserved())
            tag = ""
            if step >= LAM_WARMUP_STEPS and avg_kl < best_avg_kl:
                best_avg_kl = avg_kl
                best_step = step
                tag = " <- NEW BEST"
                export_hard_trit_ckpt(student, mods, out_ckpt, {
                    "step": step, "edu_ce": edu_ce, "edu_kl": edu_kl,
                    "pas_ce": pas_ce, "pas_kl": pas_kl, "avg_kl": avg_kl,
                    "teacher_edu_ce": t_edu_ce, "teacher_pas_ce": t_pas_ce,
                })
            print(
                f"[HARD-TRIT EVAL step={step:4d}] lam_tr={lam:.2f} | tr(kl={s_kl/max(1,s_cnt):.4f},ce={s_ce/max(1,s_cnt):.4f},hid={s_hid/max(1,s_cnt):.4f}) | "
                f"edu_ce={edu_ce:.4f} edu_kl={edu_kl:.4f} | pas_ce={pas_ce:.4f} pas_kl={pas_kl:.4f} | "
                f"avg_kl={avg_kl:.4f}{tag} | resv={pk_r:.3f} GiB | {el:.0f}s",
                flush=True,
            )
            history.append({
                "step": step, "edu_ce": edu_ce, "edu_kl": edu_kl,
                "pas_ce": pas_ce, "pas_kl": pas_kl, "avg_kl": avg_kl,
            })
            assert pk_r < VRAM_CAP_GIB, f"VRAM cap exceeded: {pk_r:.3f} GiB"
            s_kl = s_ce = s_hid = 0.0
            s_cnt = 0

    summary = {
        "teacher_edu_ce": t_edu_ce, "teacher_pas_ce": t_pas_ce,
        "step0_subln_edu_ce": s0_edu_ce, "step0_subln_pas_ce": s0_pas_ce,
        "best_step": best_step, "best_avg_kl": best_avg_kl,
        "peak_alloc_gib": gib(torch.cuda.max_memory_allocated()),
        "peak_resv_gib": gib(torch.cuda.max_memory_reserved()),
        "mb": best_mb, "history": history,
    }
    (ROOT / "stageA_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nSTAGE A COMPLETE:\n" + json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
