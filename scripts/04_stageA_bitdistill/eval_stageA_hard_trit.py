#!/usr/bin/env python3
"""Step 4 (Stage A): Reload discrete int8 hard-trit trunk and verify under 3 runtime modes.

Zero STE, zero FP32 shadow weights. Dequantizes int8 trits * FP16 per-row scales into
fresh nn.Linear weights directly from best_hard_trit.pt. Verifies:
  1. unique(trits) subset {-1, 0, 1}, zero-trit stats, use_cache=True vs False parity < 1e-4.
  2. val_edu & val_passages CE/KL + Layer-16 mean cosine similarity vs frozen BF16 teacher under:
       - Mode 1: Hard 5-trit trunk + A_FP32 activations + FP16 KV
       - Mode 2: Hard 5-trit trunk + A_INT8 activations + K8V4 KV (L0_win=16)
       - Mode 3: Mode 2 + Active-Vocab INT8 embed_tokens (full INT8 for CE/KL, strict <=3,328 for gen)
  3. Full verbatim greedy base continuations (max_new_tokens=64, zero chat template) under Mode 1 & Mode 3.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
LAB_ROOT = ROOT.parent
WORKSPACE = LAB_ROOT.parent
HELDOUT = LAB_ROOT / "cards" / "heldout"
DOLLY_JSON = WORKSPACE / "oppo_ai_bench" / "dolly_checks.json"
V2_VOCAB = LAB_ROOT / "exp_specialist_poc_v2" / "vocab"

REPO = "EmotionMachine/PyraLM-50M"
EOS_ID = 1


class SubLNRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(x.dtype)


class HardTernaryLinear(nn.Module):
    """Exact reloaded hard-trit linear (zero STE, zero FP32 shadows). Optional A_INT8 toggle."""

    def __init__(self, trits_i8: torch.Tensor, scale_fp16: torch.Tensor, subln_w: torch.Tensor | None, bias_fp16: torch.Tensor | None):
        super().__init__()
        self.in_features = trits_i8.shape[1]
        self.out_features = trits_i8.shape[0]
        # Dequantize discrete int8 {-1, 0, +1} * FP16 per-row scale once at load time
        w_deq = (trits_i8.float() * scale_fp16.float().unsqueeze(-1)).to(torch.float32)
        self.register_buffer("weight", w_deq)
        if bias_fp16 is not None:
            self.register_buffer("bias", bias_fp16.float())
        else:
            self.bias = None
        if subln_w is not None:
            self.sub_ln = SubLNRMSNorm(self.in_features, eps=1e-6)
            self.sub_ln.weight.data.copy_(subln_w.float())
        else:
            self.sub_ln = None
        self.act_int8 = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.sub_ln is not None:
            x = self.sub_ln(x)
        xf = x.float()
        if self.act_int8:
            asc = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127.0
            xf = (xf / asc).round().clamp(-127.0, 127.0) * asc
        out = F.linear(xf, self.weight, self.bias)
        return out.to(x.dtype)


def set_act_int8(mods: list[HardTernaryLinear], flag: bool) -> None:
    for m in mods:
        m.act_int8 = flag


def install_k8v4_toggle(model: Any) -> list[Any]:
    attn_mod = sys.modules[type(model.model.layers[0].attn).__module__]
    apply_rope, rope_tables, dense_mask = attn_mod.apply_rope, attn_mod.rope_tables, attn_mod.dense_mask
    flags = [False]
    origs = []
    for blk in model.model.layers:
        attn = blk.attn
        origs.append(attn.forward)

        def make_w(self_mod: Any):
            def wrapped(h, *, positions, doc_ids, cos_sin=None, layer_cache=None, block_mask=None, v0=None, return_v=False):
                B, T, _ = h.shape
                H, Hkv, hd = self_mod.n_head, self_mod.n_kv_head, self_mod.head_dim
                q = self_mod.q_proj(h).view(B, T, H, hd).transpose(1, 2)
                k = self_mod.k_proj(h).view(B, T, Hkv, hd).transpose(1, 2)
                v = self_mod.v_proj(h).view(B, T, Hkv, hd).transpose(1, 2)
                v_out = v if return_v else None
                if self_mod.v_res_gate is not None and v0 is not None:
                    v0_m = self_mod._match_v0(v0)
                    g = torch.sigmoid(self_mod.v_res_gate).to(v.dtype).view(1, Hkv, 1, 1)
                    v = (1.0 - g) * v + g * v0_m
                if self_mod.q_norm is not None:
                    q, k = self_mod.q_norm(q), self_mod.k_norm(k)
                if cos_sin is not None:
                    cos_t, sin_t = cos_sin
                else:
                    cos, sin = rope_tables(self_mod.max_seq_len, self_mod.rotary_dim, self_mod.rope_theta, h.device, q.dtype)
                    cos_t, sin_t = cos[positions], sin[positions]
                q = apply_rope(q, cos_t, sin_t, self_mod.rotary_dim)
                k = apply_rope(k, cos_t, sin_t, self_mod.rotary_dim)
                if flags[0]:
                    kf = k.float()
                    ks = kf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
                    k = ((kf / ks).round().clamp(-127.0, 127.0) * ks).to(q.dtype)
                    vf = v.float()
                    vs = vf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 7.0
                    v = ((vf / vs).round().clamp(-7.0, 7.0) * vs).to(q.dtype)
                k_pos, k_doc, k_all, v_all = positions, doc_ids, k, v
                if layer_cache is not None:
                    if layer_cache.get("k") is not None:
                        k_all = torch.cat((layer_cache["k"], k), dim=2)
                        v_all = torch.cat((layer_cache["v"], v), dim=2)
                        k_pos = torch.cat((layer_cache["positions"], positions), dim=1)
                        if doc_ids is not None and layer_cache.get("doc_ids") is not None:
                            k_doc = torch.cat((layer_cache["doc_ids"], doc_ids), dim=1)
                    layer_cache["k"] = k_all
                    layer_cache["v"] = v_all
                    layer_cache["positions"] = k_pos
                    layer_cache["doc_ids"] = k_doc
                mask = dense_mask(positions, k_pos, doc_ids, k_doc, self_mod.attn_window)
                out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, scale=self_mod.scale, enable_gqa=(Hkv != H))
                if self_mod.gate_proj is not None:
                    gate = torch.sigmoid(self_mod.gate_proj(h)).permute(0, 2, 1).unsqueeze(-1)
                    out = out * gate.to(out.dtype)
                proj = self_mod.o_proj(out.transpose(1, 2).reshape(B, T, H * hd))
                return (proj, v_out) if return_v else proj
            return wrapped
        attn.forward = make_w(attn)
    return flags


def sym_per_row_int8(w: torch.Tensor) -> torch.Tensor:
    wf = w.float()
    sc = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
    return ((wf / sc).round().clamp(-127.0, 127.0) * sc).to(w.dtype)


def eval_metrics(student: Any, teacher: Any, seqs: torch.Tensor, bs: int = 4) -> tuple[float, float, float]:
    """Returns (ce, kl_vs_teacher, layer16_mean_cos)."""
    t_cap, s_cap = [], []
    ht = teacher.model.layers[16].attn_in_norm.register_forward_hook(lambda m, i, o: t_cap.append(o.detach().float()))
    hs = student.model.layers[16].attn_in_norm.register_forward_hook(lambda m, i, o: s_cap.append(o.detach().float()))
    tot_ce = tot_kl = cos_sum = 0.0
    tot_tok = cos_n = 0
    try:
        with torch.no_grad():
            for i in range(0, seqs.shape[0], bs):
                x = seqs[i : i + bs].cuda()
                t_cap.clear(); s_cap.clear()
                th = teacher.model(x, use_cache=False).float()
                sh = student.model(x, use_cache=False).float()
                cos_sum += float(F.cosine_similarity(s_cap[0], t_cap[0], dim=-1).sum().item())
                cos_n += int(t_cap[0].shape[0] * t_cap[0].shape[1])
                tf = th[:, :-1].reshape(-1, th.shape[-1])
                sf = sh[:, :-1].reshape(-1, sh.shape[-1])
                tgt = x[:, 1:].reshape(-1)
                tw = teacher.lm_head.weight.float()
                sw = student.lm_head.weight.float()
                for c0 in range(0, tf.shape[0], 256):
                    tl = F.linear(tf[c0 : c0 + 256], tw)
                    sl = F.linear(sf[c0 : c0 + 256], sw)
                    tot_kl += float(F.kl_div(F.log_softmax(sl, dim=-1), F.softmax(tl, dim=-1), reduction="sum").item())
                    tot_ce += float(F.cross_entropy(sl, tgt[c0 : c0 + 256], reduction="sum", label_smoothing=0.0).item())
                    tot_tok += int(tgt[c0 : c0 + 256].numel())
    finally:
        ht.remove(); hs.remove()
    return tot_ce / tot_tok, tot_kl / tot_tok, cos_sum / max(1, cos_n)


def gen_greedy_base(model: Any, tok: Any, prompt: str, max_new: int = 64, active_ids: torch.Tensor | None = None) -> tuple[str, str]:
    p_ids = tok.encode(prompt, add_special_tokens=False)
    x = torch.tensor([p_ids], dtype=torch.long, device="cuda")
    cap_h: list[torch.Tensor] = []
    hook = None
    w_sub = None
    if active_ids is not None:
        hook = model.model.final_norm.register_forward_hook(lambda m, i, o: cap_h.append(o[:, -1:, :].detach().float()))
        w_sub = model.lm_head.weight[active_ids].float()
    gen_ids: list[int] = []
    stop = "max_new"
    try:
        with torch.no_grad():
            cap_h.clear()
            out = model(x, use_cache=True)
            cache = out.past_key_values
            if active_ids is not None:
                nxt = int(active_ids[int(F.linear(cap_h[-1][:, 0, :], w_sub).argmax(-1).item())].item())
            else:
                nxt = int(out.logits[:, -1, :].float().argmax(-1).item())
            for _ in range(max_new):
                if nxt == EOS_ID:
                    stop = "eos"
                    break
                gen_ids.append(nxt)
                sx = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
                cap_h.clear()
                out = model(sx, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                if active_ids is not None:
                    nxt = int(active_ids[int(F.linear(cap_h[-1][:, 0, :], w_sub).argmax(-1).item())].item())
                else:
                    nxt = int(out.logits[:, -1, :].float().argmax(-1).item())
    finally:
        if hook is not None:
            hook.remove()
    return tok.decode(gen_ids, skip_special_tokens=False), stop


def main() -> None:
    ckpt_path = ROOT / "best_hard_trit.pt"
    assert ckpt_path.exists(), f"Missing {ckpt_path}"
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    meta = ckpt["meta"]
    print("=" * 76)
    print(f"STAGE A HARD-TRIT RELOAD VERIFICATION — {ckpt_path.name} (step={meta['step']})")
    print("=" * 76)

    # Strict discrete trit assertion
    zfracs = []
    for k, tr in ckpt["trits"].items():
        u = set(torch.unique(tr).tolist())
        assert u.issubset({-1, 0, 1}), f"Illegal trits in {k}: {u}"
        assert tr.dtype == torch.int8
        zfracs.append(float((tr == 0).float().mean().item()))
    print(
        f"Discrete trit assertion PASS: 140 mats, dtype=int8, unique subset {{-1,0,1}} | "
        f"zero-trit mean={sum(zfracs)/len(zfracs):.3f} [{min(zfracs):.3f}..{max(zfracs):.3f}]"
    )

    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True, local_files_only=True)
    teacher = AutoModelForCausalLM.from_pretrained(REPO, trust_remote_code=True, dtype=torch.float32, local_files_only=True).cuda().eval()
    student = AutoModelForCausalLM.from_pretrained(REPO, trust_remote_code=True, dtype=torch.float32, local_files_only=True).cuda().eval()

    # Load FP16 non-ternary params + install HardTernaryLinear with zero FP32 shadows
    fp16_d = ckpt["fp16"]
    with torch.no_grad():
        for name, p in student.named_parameters():
            if name in fp16_d:
                p.data.copy_(fp16_d[name].float().cuda())
    mods: list[HardTernaryLinear] = []
    for k, tr in ckpt["trits"].items():
        parts = k.split(".")
        li, grp, pname = int(parts[2]), parts[3], parts[4]
        sw = fp16_d.get(f"{k}.sub_ln.weight")
        bw = fp16_d.get(f"{k}.bias")
        hl = HardTernaryLinear(tr, ckpt["scales"][k], sw, bw).cuda()
        setattr(getattr(student.model.layers[li], grp), pname, hl)
        mods.append(hl)

    # Check tied embed & KV-cache parity < 1e-4 in FP32
    assert student.lm_head.weight.data_ptr() == student.model.embed_tokens.weight.data_ptr()
    val_edu = torch.load(DATA_DIR / "val_edu_seqs.pt", weights_only=True)
    val_pas = torch.load(DATA_DIR / "val_passages_seqs.pt", weights_only=True)
    xp = val_edu[:1, :48].cuda()
    split = 32
    with torch.no_grad():
        full_l = student(xp, use_cache=False).logits.float()
        op = student(xp[:, :split], use_cache=True)
        cache = op.past_key_values
        cl = [op.logits[:, -1:, :].float()]
        for t in range(split, 47):
            op = student(xp[:, t : t + 1], past_key_values=cache, use_cache=True)
            cache = op.past_key_values
            cl.append(op.logits.float())
        d_cache = float((torch.cat(cl, dim=1) - full_l[:, split - 1 : -1, :]).abs().max().item())
    print(f"use_cache=True vs False parity: max|dlogits|={d_cache:.3e} [{'PASS' if d_cache < 1e-4 else 'FAIL'}]")
    assert d_cache < 1e-4

    # Prepare K8V4 toggle + original embed backup
    k8v4_flag = install_k8v4_toggle(student)
    orig_emb = student.model.embed_tokens.weight.data.clone()
    emb_i8_all = sym_per_row_int8(orig_emb)

    # Evaluate Modes 1, 2, 3
    print(f"\nBF16 Teacher floor (from Stage A): edu_ce={meta['teacher_edu_ce']:.4f} | passages_ce={meta['teacher_pas_ce']:.4f}")
    mode_results = {}
    for m_id, m_name, a8, kv8, e8 in (
        (1, "Mode 1: Hard 5-trit + A_FP32 + FP16 KV", False, False, False),
        (2, "Mode 2: Hard 5-trit + A_INT8 + K8V4 KV", True, True, False),
        (3, "Mode 3: Mode 2 + INT8 embed_tokens", True, True, True),
    ):
        set_act_int8(mods, a8)
        k8v4_flag[0] = kv8
        with torch.no_grad():
            student.model.embed_tokens.weight.data.copy_(emb_i8_all if e8 else orig_emb)
        ece, ekl, ecos = eval_metrics(student, teacher, val_edu)
        pce, pkl, pcos = eval_metrics(student, teacher, val_pas)
        mode_results[m_id] = {
            "edu_ce": ece, "edu_kl": ekl, "edu_l16_cos": ecos,
            "pas_ce": pce, "pas_kl": pkl, "pas_l16_cos": pcos,
            "pas_ce_delta": pce - meta["teacher_pas_ce"],
        }
        print(
            f"  {m_name:42s} | edu_ce={ece:.4f} kl={ekl:.4f} L16cos={ecos:.4f} | "
            f"pas_ce={pce:.4f} (d={pce - meta['teacher_pas_ce']:+.4f}) kl={pkl:.4f} L16cos={pcos:.4f}"
        )

    # Base continuation probes (zero chat template, greedy, max_new_tokens=64)
    dolly = json.loads(DOLLY_JSON.read_text(encoding="utf-8"))
    cards = {n: (HELDOUT / f"{n}.txt").read_text(encoding="utf-8").strip() for n in ("led", "room_cooler", "dc_motor_pwm")}
    probes = [
        ("Virgin Australia", f"{dolly['Virgin Australia']['context']}\nVirgin Australia started operating on"),
        ("Tomoaki Komorida", f"{dolly['Tomoaki Komorida']['context']}\nTomoaki Komorida was born on"),
        ("led", f"{cards['led']}\nAn LED needs a resistor on 5V because"),
        ("room_cooler", f"{cards['room_cooler']}\nA room cooler cools the air by"),
        ("dc_motor_pwm", f"{cards['dc_motor_pwm']}\nPWM controls a DC motor's speed by"),
    ]

    # Active-vocab base set for Mode 3 continuation probes (2560 core + 512 reader shortlist + <=256 dynamic)
    core_ids = json.loads((V2_VOCAB / "core_vocab_2560.json").read_text(encoding="utf-8")) if (V2_VOCAB / "core_vocab_2560.json").exists() else list(range(2560))
    sl_ids = json.loads((V2_VOCAB / "shortlist_reader_512.json").read_text(encoding="utf-8")) if (V2_VOCAB / "shortlist_reader_512.json").exists() else []
    base_vocab_set = set(core_ids) | set(sl_ids)

    probe_outs: dict[int, dict[str, str]] = {1: {}, 3: {}}
    for m_id, m_label, a8, kv8, e8 in (
        (1, "MODE 1 — Hard 5-trit + A_FP32 + FP16 KV (full vocab)", False, False, False),
        (3, "MODE 3 — Hard 5-trit + A_INT8 + K8V4 KV + Active-Vocab INT8 lm_head (<=3328)", True, True, True),
    ):
        set_act_int8(mods, a8)
        k8v4_flag[0] = kv8
        with torch.no_grad():
            student.model.embed_tokens.weight.data.copy_(emb_i8_all if e8 else orig_emb)
        print("\n" + "=" * 76)
        print(f"VERBATIM BASE CONTINUATIONS — {m_label}")
        print("=" * 76)
        for pname, prompt in probes:
            act_t = None
            vinfo = ""
            if m_id == 3:
                p_ids = tok.encode(prompt, add_special_tokens=False)
                act = list(base_vocab_set)
                seen = set(act)
                dyn = 0
                for tid in p_ids:
                    if int(tid) not in seen and dyn < 256:
                        act.append(int(tid))
                        seen.add(int(tid))
                        dyn += 1
                act.sort()
                act_t = torch.tensor(act, dtype=torch.long, device="cuda")
                vinfo = f" vocab={len(act)}(dyn={dyn})"
            out, stop = gen_greedy_base(student, tok, prompt, max_new=64, active_ids=act_t)
            probe_outs[m_id][pname] = out
            print(f"\n[{pname}] (stop={stop}{vinfo})")
            print(f"  PROMPT TAIL: ...{prompt.splitlines()[-1]!r}")
            print(f"  OUT        : {out!r}")

    # Gate verdict evaluation (explicitly printed)
    m3 = mode_results[3]
    va_ok = "31 august 2000" in probe_outs[3]["Virgin Australia"].lower()
    tk_ok = ("july 10, 1981" in probe_outs[3]["Tomoaki Komorida"].lower()) or ("july 10,1981" in probe_outs[3]["Tomoaki Komorida"].lower())
    l16_ok = m3["pas_l16_cos"] >= 0.90
    ce_ok = m3["pas_ce_delta"] <= 0.35
    print("\n" + "=" * 76)
    print("STAGE A FALSIFICATION GATE CHECK (Mode 3)")
    print("=" * 76)
    print(f"  Virgin Australia '31 August 2000' : {'PASS' if va_ok else 'FAIL'}")
    print(f"  Tomoaki Komorida 'July 10, 1981'  : {'PASS' if tk_ok else 'FAIL'}")
    print(f"  val_passages CE delta <= +0.35    : {m3['pas_ce_delta']:+.4f} [{'PASS' if ce_ok else 'FAIL'}]")
    print(f"  Layer-16 mean cos >= 0.90         : {m3['pas_l16_cos']:.4f} (edu={m3['edu_l16_cos']:.4f}) [{'PASS' if l16_ok else 'FAIL'}]")

    if va_ok and tk_ok and ce_ok and l16_ok:
        verdict = "PASS — Proceed to Stage B (re-fit r=8 INT8 LoRA specialists + Layer-16 Router on frozen 5-trit trunk)."
    elif (va_ok or tk_ok) or (m3["pas_ce_delta"] <= 0.65 and m3["pas_l16_cos"] >= 0.85):
        verdict = "PARTIAL — Check loss curve slope; consider extending Stage A to 2,000-3,000 steps."
    else:
        verdict = "FAIL — Close RV1103 LLM track and pivot to SC3336 NPU Vision + Soul B."
    print(f"\nVERDICT: {verdict}")

    (ROOT / "eval_stageA_results.json").write_text(
        json.dumps({"modes": mode_results, "probes": probe_outs, "verdict": verdict}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
