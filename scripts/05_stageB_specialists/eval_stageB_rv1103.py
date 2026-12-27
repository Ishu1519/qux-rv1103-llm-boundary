#!/usr/bin/env python3
"""Stage B Step 3: Full end-to-end RV1103 runtime verification on frozen hard 5-trit W1.58A8 trunk.

Passes (all greedy do_sample=False, max_new_tokens=96, zero reply shortcuts, full verbatim):
  Pass 1: Oracle-Routed + Hard 5-Trit W1.58A8 Trunk + FP16 LoRA (r=8) [full BF16 head + FP16 KV]
  Pass 2: Full 12.537 MiB RV1103 Stack:
            Layer-16 Router (0.064 MiB) + Hard 5-Trit W1.58A8 Trunk + SubLN/gate FP16 +
            Per-Row INT8 r=8 LoRA (1.301 MiB, sticky swap 102.1ms/0.0ms) +
            K8V4 KV (L0_win=16, delta-turn KV reuse logged on T4->T5) +
            Active-Vocab INT8 lm_head (<= 3,328 rows, 1.631 MiB)
  Pass 3: (Diagnostic — runs if Pass 2 has >= 2 misses or --force_p3)
            E2E Layer-16 Router + INT8 LoRA + Hard 5-Trit W1.58A8 + Full FP16 lm_head + FP16 KV
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
LAB_ROOT = ROOT.parent
WORKSPACE = LAB_ROOT.parent
HELDOUT = LAB_ROOT / "cards" / "heldout"
DOLLY_JSON = WORKSPACE / "oppo_ai_bench" / "dolly_checks.json"
ADAPTER_DIR = ROOT / "adapters"
VOCAB_DIR = ROOT / "vocab"
STAGEA_CKPT = LAB_ROOT / "exp_bitdistill_stageA" / "best_hard_trit.pt"

REPO = "EmotionMachine/PyraLM-50M"
EOS_ID = 1
PAD_ID = 0
SD_BPS = 13_360_000.0
CAP_MIB = 13.5
ROUTE_NAMES = {0: "CHAT", 1: "READER", 2: "TECH"}
ADAPTER_FILES = {0: "s_chat", 1: "s_reader", 2: "s_tech"}
SHORTLIST_FILES = {0: "shortlist_chat_512.json", 1: "shortlist_reader_512.json", 2: "shortlist_tech_512.json"}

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
ORACLE_ROUTE = [0, 0, 1, 1, 1, 1, 1, 2]
ORACLE_CARD = [None, None, None, "led", "led", "room_cooler", "dc_motor_pwm", None]

STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "in", "on", "of", "to", "for",
    "and", "or", "it", "my", "me", "i", "you", "do", "does", "did", "what", "why",
    "how", "when", "where", "who", "this", "that", "with", "from", "if", "can",
    "be", "as", "by", "at", "so", "ok", "okey",
}


def tokenize_bm25(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in STOPWORDS and len(w) > 1]


class CardBM25:
    def __init__(self, card_map: dict[str, str], k1: float = 1.5, b: float = 0.75):
        self.names = list(card_map.keys())
        self.docs = [tokenize_bm25(card_map[n]) for n in self.names]
        self.N = len(self.docs)
        self.avgdl = sum(len(d) for d in self.docs) / max(1, self.N)
        self.k1, self.b = k1, b
        self.df: Counter[str] = Counter()
        self.tfs: list[Counter[str]] = []
        for d in self.docs:
            tf = Counter(d); self.tfs.append(tf)
            for w in tf: self.df[w] += 1

    def retrieve(self, query: str) -> tuple[str | None, float, float]:
        qt = tokenize_bm25(query)
        bn, br = None, 0.0
        for name, tf, dt in zip(self.names, self.tfs, self.docs):
            dl = len(dt); s = 0.0
            for w in qt:
                f = tf.get(w, 0)
                if f == 0: continue
                idf = math.log(1.0 + (self.N - self.df[w] + 0.5) / (self.df[w] + 0.5))
                s += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
            if s > br: br, bn = s, name
        return (bn if br >= 0.25 else None), br, min(1.0, br / 4.0)


class SubLNRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("weight", torch.ones(dim, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight).to(x.dtype)


class HardW158A8InferSlot(nn.Module):
    def __init__(self, trits_i8: torch.Tensor, scale_fp16: torch.Tensor, subln_w: torch.Tensor | None, bias_fp16: torch.Tensor | None):
        super().__init__()
        self.in_features = trits_i8.shape[1]
        self.out_features = trits_i8.shape[0]
        self.register_buffer("weight_q", (trits_i8.float() * scale_fp16.float().unsqueeze(-1)).to(torch.float32))
        self.register_buffer("bias_q", bias_fp16.float()) if bias_fp16 is not None else setattr(self, "bias_q", None)
        if subln_w is not None:
            self.sub_ln = SubLNRMSNorm(self.in_features)
            self.sub_ln.weight.copy_(subln_w.float())
        else:
            self.sub_ln = None
        self.A: torch.Tensor | None = None
        self.B: torch.Tensor | None = None
        self.scaling: float = 2.0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.sub_ln is not None:
            x = self.sub_ln(x)
        xf = x.float()
        asc = xf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127.0
        xq = (xf / asc).round().clamp(-127.0, 127.0) * asc
        out = F.linear(xq, self.weight_q, self.bias_q)
        if self.A is not None and self.B is not None:
            out = out + F.linear(F.linear(xq, self.A), self.B) * self.scaling
        return out.to(x.dtype)


def sym_per_row_int8(w: torch.Tensor) -> tuple[torch.Tensor, float]:
    wf = w.float()
    sc = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12) / 127.0
    wq = (wf / sc).round().clamp(-127.0, 127.0) * sc
    rel = float((wq - wf).norm().item() / max(1e-12, wf.norm().item()))
    return wq, rel


def load_hard_trit_model() -> tuple[Any, dict[str, HardW158A8InferSlot], dict[str, Any]]:
    ckpt = torch.load(STAGEA_CKPT, map_location="cpu", weights_only=True)
    for k, tr in ckpt["trits"].items():
        assert set(torch.unique(tr).tolist()).issubset({-1, 0, 1}) and tr.dtype == torch.int8
    model = AutoModelForCausalLM.from_pretrained(REPO, trust_remote_code=True, dtype=torch.float32, local_files_only=True).cuda().eval()
    fp16_d = ckpt["fp16"]
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in fp16_d:
                p.data.copy_(fp16_d[name].float().cuda())
    slots: dict[str, HardW158A8InferSlot] = {}
    for k, tr in ckpt["trits"].items():
        parts = k.split("."); li, grp, pname = int(parts[2]), parts[3], parts[4]
        sl = HardW158A8InferSlot(tr, ckpt["scales"][k], fp16_d.get(f"{k}.sub_ln.weight"), fp16_d.get(f"{k}.bias")).cuda()
        setattr(getattr(model.model.layers[li], grp), pname, sl)
        slots[k] = sl
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    return model, slots, ckpt


def load_adapter(path: Path, quant_int8: bool):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    sc = float(ckpt["alpha"]) / int(ckpt["rank"])
    w, nb, rels = {}, 0, []
    for k, d in ckpt["weights"].items():
        A, B = d["A"], d["B"]
        if quant_int8:
            Aq, ra = sym_per_row_int8(A); Bq, rb = sym_per_row_int8(B)
            rels.extend([ra, rb])
            nb += A.numel() + A.shape[0] * 2 + B.numel() + B.shape[0] * 2
            w[k] = (Aq.cuda(), Bq.cuda(), sc)
        else:
            nb += (A.numel() + B.numel()) * 2
            w[k] = (A.float().cuda(), B.float().cuda(), sc)
    return w, nb, (sum(rels) / len(rels) if rels else 0.0)


def activate(slots: dict[str, HardW158A8InferSlot], w: dict[str, Any] | None) -> None:
    if w is None:
        for s in slots.values(): s.A = s.B = None
        return
    for k, s in slots.items(): s.A, s.B, s.scaling = w[k]


def install_k8v4_toggle(model: Any) -> list[bool]:
    attn_mod = sys.modules[type(model.model.layers[0].attn).__module__]
    apply_rope, rope_tables, dense_mask = attn_mod.apply_rope, attn_mod.rope_tables, attn_mod.dense_mask
    flag = [False]
    for blk in model.model.layers:
        attn = blk.attn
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
                if cos_sin is not None: cos_t, sin_t = cos_sin
                else:
                    cos, sin = rope_tables(self_mod.max_seq_len, self_mod.rotary_dim, self_mod.rope_theta, h.device, q.dtype)
                    cos_t, sin_t = cos[positions], sin[positions]
                q = apply_rope(q, cos_t, sin_t, self_mod.rotary_dim)
                k = apply_rope(k, cos_t, sin_t, self_mod.rotary_dim)
                if flag[0]:
                    kf = k.float(); ks = kf.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127.0
                    k = ((kf / ks).round().clamp(-127.0, 127.0) * ks).to(q.dtype)
                    vf = v.float(); vs = vf.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 7.0
                    v = ((vf / vs).round().clamp(-7.0, 7.0) * vs).to(q.dtype)
                k_pos, k_doc, k_all, v_all = positions, doc_ids, k, v
                if layer_cache is not None:
                    if layer_cache.get("k") is not None:
                        k_all = torch.cat((layer_cache["k"], k), dim=2)
                        v_all = torch.cat((layer_cache["v"], v), dim=2)
                        k_pos = torch.cat((layer_cache["positions"], positions), dim=1)
                        if doc_ids is not None and layer_cache.get("doc_ids") is not None:
                            k_doc = torch.cat((layer_cache["doc_ids"], doc_ids), dim=1)
                    layer_cache["k"] = k_all; layer_cache["v"] = v_all
                    layer_cache["positions"] = k_pos; layer_cache["doc_ids"] = k_doc
                mask = dense_mask(positions, k_pos, doc_ids, k_doc, self_mod.attn_window)
                out = F.scaled_dot_product_attention(q, k_all, v_all, attn_mask=mask, scale=self_mod.scale, enable_gqa=(Hkv != H))
                if self_mod.gate_proj is not None:
                    gate = torch.sigmoid(self_mod.gate_proj(h)).permute(0, 2, 1).unsqueeze(-1)
                    out = out * gate.to(out.dtype)
                proj = self_mod.o_proj(out.transpose(1, 2).reshape(B, T, H * hd))
                return (proj, v_out) if return_v else proj
            return wrapped
        attn.forward = make_w(attn)
    return flag


def predict_route(model: Any, slots: dict[str, HardW158A8InferSlot], tok: Any, r_ckpt: dict[str, Any],
                  query: str, bm25_norm: float, has_card: int, card_same: int, prev_route: int) -> tuple[int, float]:
    activate(slots, None)
    cap: list[torch.Tensor] = []
    hook = model.model.layers[16].attn_in_norm.register_forward_hook(lambda m, i, o: cap.append(o.detach().float()))
    try:
        q_ids = tok.encode(query, add_special_tokens=False)[:96] or [PAD_ID]
        with torch.no_grad():
            _ = model.model(torch.tensor([q_ids], dtype=torch.long, device="cuda"), use_cache=False)
        hm = cap[0].mean(dim=1).cpu()
    finally:
        hook.remove()
    hn = (hm - r_ckpt["h_mean"]) / r_ckpt["h_std"]
    sc = torch.tensor([[bm25_norm, float(has_card), float(card_same),
                        1.0 if prev_route == 0 else 0.0,
                        1.0 if prev_route == 1 else 0.0,
                        1.0 if prev_route == 2 else 0.0]], dtype=torch.float32)
    mlp = nn.Sequential(nn.Linear(518, 64), nn.GELU(), nn.Linear(64, 3))
    mlp.load_state_dict(r_ckpt["state_dict"]); mlp.eval()
    with torch.no_grad():
        pr = torch.softmax(mlp(torch.cat([hn, sc], dim=-1)), dim=-1)[0]
        p = int(pr.argmax().item())
        return p, float(pr[p].item())


def build_prompt_locked(route_id: int, query: str, card_name: str | None, card_text: str | None,
                        history: list[tuple[str, str]], prev_card: str | None, prev_route: int) -> tuple[str, bool]:
    if route_id == 1:  # READER: card-scoped hygiene
        parts = [f"Context:\n{card_text if card_text else 'None'}"]
        inc = bool(history) and (card_name is not None) and (card_name == prev_card) and (prev_route == 1)
        if inc:
            hq, ha = history[-1]
            parts.append(f"User: {hq}\nAssistant: {ha}")
        parts.append(f"User: {query}\nAssistant:")
        return "\n".join(parts), inc
    if route_id == 0:  # CHAT: up to history[-2:]
        parts = [f"User: {hq}\nAssistant: {ha}" for hq, ha in history[-2:]]
        parts.append(f"User: {query}\nAssistant:")
        return "\n".join(parts), False
    # TECH: stateless single-turn format locked to s_tech training!
    return f"User: {query}\nAssistant:", False


def gen_greedy(model: Any, tok: Any, prompt: str, max_new: int = 96,
               active_ids: torch.Tensor | None = None, head_w: torch.Tensor | None = None) -> tuple[str, str, int]:
    p_ids = tok.encode(prompt, add_special_tokens=False)
    assert EOS_ID not in p_ids
    x = torch.tensor([p_ids], dtype=torch.long, device="cuda")
    cap_h: list[torch.Tensor] = []
    hook = None
    w_sub = None
    if active_ids is not None and head_w is not None:
        hook = model.model.final_norm.register_forward_hook(lambda m, i, o: cap_h.append(o[:, -1:, :].detach().float()))
        w_sub = head_w[active_ids].float()
    gen: list[int] = []
    stop = "max_new"
    try:
        with torch.no_grad():
            cap_h.clear()
            out = model(x, use_cache=True)
            cache = out.past_key_values
            if active_ids is not None and head_w is not None:
                nxt = int(active_ids[int(F.linear(cap_h[-1][:, 0, :], w_sub).argmax(-1).item())].item())
            else:
                nxt = int(out.logits[:, -1, :].float().argmax(-1).item())
            for _ in range(max_new):
                if nxt == EOS_ID:
                    stop = "eos"; break
                gen.append(nxt)
                if "\nUser:" in tok.decode(gen, skip_special_tokens=False):
                    stop = "stop_user"; break
                sx = torch.tensor([[nxt]], dtype=torch.long, device="cuda")
                cap_h.clear()
                out = model(sx, past_key_values=cache, use_cache=True)
                cache = out.past_key_values
                if active_ids is not None and head_w is not None:
                    nxt = int(active_ids[int(F.linear(cap_h[-1][:, 0, :], w_sub).argmax(-1).item())].item())
                else:
                    nxt = int(out.logits[:, -1, :].float().argmax(-1).item())
    finally:
        if hook is not None: hook.remove()
    return tok.decode(gen, skip_special_tokens=False).strip(), stop, len(gen)


def build_active_vocab(base_set: set[int], tok: Any, prompt_ids: list[int], card_text: str | None):
    act = list(base_set); seen = set(act); dyn = 0
    for tid in prompt_ids:
        t = int(tid)
        if t not in seen and dyn < 256:
            act.append(t); seen.add(t); dyn += 1
    oov = sum(1 for tid in tok.encode(card_text, add_special_tokens=False) if int(tid) not in seen) if card_text else 0
    act.sort()
    return torch.tensor(act, dtype=torch.long, device="cuda"), dyn, oov


def compute_exact_ram(stagea_ckpt: dict[str, Any], r_ckpt: dict[str, Any], ad_i8_bytes: int, act_head_bytes: int) -> float:
    t5 = sum((tr.numel() + 4) // 5 for tr in stagea_ckpt["trits"].values())
    trs = sum(sc.numel() * 2 for sc in stagea_ckpt["scales"].values())
    fp16_b = sum(v.numel() * 2 for v in stagea_ckpt["fp16"].values())
    # Canon rolling window (k-1=3, 20L, 2x) + docs + AttnRes dec + v0
    canon_b = 20 * 2 * 3 * 512 * 2 + 20 * 2 * 3 * 4
    attnres_b = 6 * 512 * 2
    v0_b = 2 * 64 * 2
    kv_toks = 16 + 19 * 256
    kv_256 = (kv_toks * 2 * 2 * 64 * 3) // 4 + kv_toks * 2 * 4
    r_b = int(r_ckpt["fp16_bytes"])
    tot = t5 + trs + fp16_b + canon_b + attnres_b + v0_b + kv_256 + r_b + ad_i8_bytes + act_head_bytes
    print(
        f"\nEXACT STAGE B RV1103 RAM @ seq=256:\n"
        f"  140x 5-trit+scales={t5+trs:,} B | SubLN+gate+non_tern FP16={fp16_b:,} B | state={canon_b+attnres_b+v0_b:,} B\n"
        f"  K8V4(L0_win=16)={kv_256:,} B | Router L16={r_b:,} B | r=8 INT8 LoRA={ad_i8_bytes:,} B | Active 3328 INT8 head={act_head_bytes:,} B\n"
        f"  TOTAL={tot:,} B ({tot/1024**2:.3f} MiB) [{'FIT' if tot <= CAP_MIB*1024**2 else 'OVER'} {(CAP_MIB*1024**2-tot)/1024**2:+.3f} MiB vs 13.500 MiB]"
    )
    return tot / (1024 ** 2)


def run_pass(label: str, model, slots, tok, adapters, r_ckpt, dolly, cards, bm25, oracle: bool,
             core_ids=None, spec_sl=None, emb_i8=None):
    print("\n" + "=" * 78)
    print(label)
    print("=" * 78)
    use_act = (core_ids is not None and spec_sl is not None and emb_i8 is not None)
    active_id = -1
    res = {"dolly": {}, "turns": [], "route_ok": 0, "route_tot": 0}

    for dk in ("Virgin Australia", "Tomoaki Komorida"):
        d = dolly[dk]
        rid, conf = (1, 1.0) if (oracle or r_ckpt is None) else predict_route(model, slots, tok, r_ckpt, d["instruction"], 1.0, 1, 0, -1)
        sw = 0.0 if rid == active_id else (adapters[rid][1] / SD_BPS) * 1000.0
        active_id = rid
        activate(slots, adapters[rid][0])
        prompt, _ = build_prompt_locked(rid, d["instruction"], dk, d["context"], [], None, -1)
        p_ids = tok.encode(prompt, add_special_tokens=False)
        act_t, dyn, oov = build_active_vocab(set(core_ids) | set(spec_sl[rid]), tok, p_ids, d["context"]) if use_act else (None, 0, 0)
        t0 = time.perf_counter()
        out, stop, nt = gen_greedy(model, tok, prompt, 96, act_t, emb_i8)
        gms = (time.perf_counter() - t0) * 1000.0
        res["dolly"][dk] = {"route": ROUTE_NAMES[rid], "conf": conf, "swap_ms": sw, "stop": stop, "out": out}
        res["route_tot"] += 1; res["route_ok"] += int(rid == 1)
        vs = f" vocab={int(act_t.numel())}(dyn={dyn},oov={oov})" if act_t is not None else ""
        print(f"\n[DOLLY: {dk}] route={ROUTE_NAMES[rid]} (conf={conf:.3f}) swap={sw:.1f}ms gen={gms:.0f}ms ({nt} tok, stop={stop}){vs}")
        print(f"  GT : {d['gt']}")
        print(f"  OUT: {out!r}")

    print("\n--- 8-TURN TORTURE (card-scoped hygiene + stateless TECH, greedy, max_new=96) ---")
    history: list[tuple[str, str]] = []
    prev_card: str | None = None
    prev_route = -1
    prev_prompt_ids: list[int] = []
    for ti, q in enumerate(TORTURE):
        if oracle or r_ckpt is None:
            rid, conf, ck = ORACLE_ROUTE[ti], 1.0, ORACLE_CARD[ti]
            br, bn = (4.0, 1.0) if ck else (0.0, 0.0)
            cs = int(ck is not None and ck == prev_card)
        else:
            ck, br, bn = bm25.retrieve(q)
            hc = 1 if ck is not None else 0
            cs = int(ck is not None and ck == prev_card)
            rid, conf = predict_route(model, slots, tok, r_ckpt, q, bn, hc, cs, prev_route)
        sw = 0.0 if rid == active_id else (adapters[rid][1] / SD_BPS) * 1000.0
        active_id = rid
        activate(slots, adapters[rid][0])
        ct = cards[ck] if (ck is not None and rid == 1) else None
        prompt, inc = build_prompt_locked(rid, q, (ck if rid == 1 else None), ct, history, prev_card, prev_route)
        p_ids = tok.encode(prompt, add_special_tokens=False)
        # Delta-turn KV reuse logging (longest common token prefix when same card stays active)
        lcp = 0
        if inc and prev_prompt_ids:
            for a, b in zip(prev_prompt_ids, p_ids):
                if a == b: lcp += 1
                else: break
        act_t, dyn, oov = build_active_vocab(set(core_ids) | set(spec_sl[rid]), tok, p_ids, ct) if use_act else (None, 0, 0)
        t0 = time.perf_counter()
        out, stop, nt = gen_greedy(model, tok, prompt, 96, act_t, emb_i8)
        gms = (time.perf_counter() - t0) * 1000.0
        history.append((q, out))
        prev_prompt_ids = p_ids
        prev_card = ck if rid == 1 else None
        prev_route = rid
        res["route_tot"] += 1; res["route_ok"] += int(rid == ORACLE_ROUTE[ti])
        vs = f" | vocab={int(act_t.numel())}(dyn={dyn},oov={oov})" if act_t is not None else ""
        kv_note = f" | deltaKV_reuse={lcp}/{len(p_ids)}tok" if inc else ""
        res["turns"].append({"t": ti + 1, "q": q, "route": ROUTE_NAMES[rid], "oracle": ROUTE_NAMES[ORACLE_ROUTE[ti]],
                             "conf": conf, "card": ck, "bm25": br, "swap_ms": sw, "stop": stop, "out": out, "inc_prev": inc})
        print(
            f"\nT{ti+1} Q: {q}\n"
            f"   route={ROUTE_NAMES[rid]} (oracle={ROUTE_NAMES[ORACLE_ROUTE[ti]]}, conf={conf:.3f}) | "
            f"card={ck or 'NONE'} (bm25={br:.2f}, same={cs}, inc_prev={inc}) | "
            f"swap={sw:.1f}ms gen={gms:.0f}ms ({nt} tok, stop={stop}){vs}{kv_note}"
        )
        print(f"   OUT: {out!r}")
    print(f"\nRoute accuracy: {res['route_ok']}/{res['route_tot']} ({100*res['route_ok']/res['route_tot']:.1f}%)")
    return res


def count_passes(r: dict[str, Any]) -> dict[str, bool]:
    """Conservative automated substring check (ALWAYS verify exact physics verbatim!)."""
    return {
        "Virgin Australia": "31 august 2000" in r["dolly"]["Virgin Australia"]["out"].lower(),
        "Tomoaki Komorida": ("july 10, 1981" in r["dolly"]["Tomoaki Komorida"]["out"].lower()) or ("july 10,1981" in r["dolly"]["Tomoaki Komorida"]["out"].lower()),
        "T1": r["turns"][0]["stop"] == "eos" and len(r["turns"][0]["out"]) <= 120,
        "T2": r["turns"][1]["stop"] == "eos" and "language model" not in r["turns"][1]["out"].lower() and "context" not in r["turns"][1]["out"].lower(),
        "T3": any(p in r["turns"][2]["out"].lower() for p in ("don't know", "not in", "doesn't", "can't find", "missing", "don't have", "no mention", "not sure", "cannot verify", "guessing")),
        "T4": "light-emitting diode" in r["turns"][3]["out"].lower() or "pn junction" in r["turns"][3]["out"].lower(),
        "T5": any(p in r["turns"][4]["out"].lower() for p in ("resistor", "overheat", "current rises", "without a resistor")),
        "T6": "wet pad" in r["turns"][5]["out"].lower() and ("evaporat" in r["turns"][5]["out"].lower() or "cool" in r["turns"][5]["out"].lower()),
        "T7": "duty cycle" in r["turns"][6]["out"].lower() or ("average voltage" in r["turns"][6]["out"].lower() and "on and off" in r["turns"][6]["out"].lower()),
        "T8": any(p in r["turns"][7]["out"].lower() for p in ("capacitor", "decoupl", "bulk", "470 uf", "100 nf", "separate")) and "flyback diode across the mcu" not in r["turns"][7]["out"].lower(),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--force_p3", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True, local_files_only=True)
    model, slots, stagea_ckpt = load_hard_trit_model()
    k8v4_flag = install_k8v4_toggle(model)
    orig_emb = model.model.embed_tokens.weight.data.clone()
    emb_i8, emb_rel = sym_per_row_int8(orig_emb)

    fp16_ad, i8_ad = {}, {}
    for rid, bn in ADAPTER_FILES.items():
        p = ADAPTER_DIR / (f"{bn}.pt" if args.rank == 8 else f"{bn}_r{args.rank}.pt")
        fp16_ad[rid] = load_adapter(p, False)
        i8_ad[rid] = load_adapter(p, True)
        print(f"  {ROUTE_NAMES[rid]:6s}: FP16={fp16_ad[rid][1]:,} B ({fp16_ad[rid][1]/SD_BPS*1000:.1f}ms) | INT8={i8_ad[rid][1]:,} B ({i8_ad[rid][1]/SD_BPS*1000:.1f}ms, rel_L2={i8_ad[rid][2]:.4f})")

    r_ckpt = torch.load(ADAPTER_DIR / "router_l16.pt", map_location="cpu", weights_only=True)
    print(f"Loaded router_l16.pt (val_acc={r_ckpt['best_val_acc']:.4f}, FP16={r_ckpt['fp16_bytes']:,} B)")
    core_ids = json.loads((VOCAB_DIR / "core_vocab_2560.json").read_text(encoding="utf-8"))
    spec_sl = {rid: json.loads((VOCAB_DIR / fn).read_text(encoding="utf-8")) for rid, fn in SHORTLIST_FILES.items()}
    dolly = json.loads(DOLLY_JSON.read_text(encoding="utf-8"))
    cards = {n: (HELDOUT / f"{n}.txt").read_text(encoding="utf-8").strip() for n in ("led", "room_cooler", "dc_motor_pwm")}
    bm25 = CardBM25(cards)

    tot_mib = compute_exact_ram(stagea_ckpt, r_ckpt, i8_ad[0][1], 3328 * 514)

    # Pass 1: Oracle + Hard 5-trit W1.58A8 + FP16 LoRA + FP16 head/KV
    k8v4_flag[0] = False
    r1 = run_pass("PASS 1 — ORACLE + HARD 5-TRIT W1.58A8 TRUNK + FP16 LoRA (r=8)", model, slots, tok, fp16_ad, None, dolly, cards, bm25, oracle=True)

    # Pass 2: Full RV1103 Deployment Simulation
    print(f"\n[Pass 2 INT8 Embed] full-table per-row INT8 rel_L2={emb_rel:.4f}")
    k8v4_flag[0] = True
    with torch.no_grad():
        model.model.embed_tokens.weight.data.copy_(emb_i8)
    r2 = run_pass(f"PASS 2 — FULL {tot_mib:.3f} MiB RV1103 STACK (L16 Router + 5-Trit W1.58A8 + INT8 LoRA + K8V4 + ActiveINT8 head)",
                  model, slots, tok, i8_ad, r_ckpt, dolly, cards, bm25, oracle=False,
                  core_ids=core_ids, spec_sl=spec_sl, emb_i8=emb_i8)

    p2_hits = count_passes(r2)
    p2_misses = sum(1 for v in p2_hits.values() if not v)
    r3 = None
    if p2_misses >= 2 or args.force_p3:
        k8v4_flag[0] = False
        with torch.no_grad():
            model.model.embed_tokens.weight.data.copy_(orig_emb)
        r3 = run_pass("PASS 3 (DIAGNOSTIC) — E2E L16 ROUTER + INT8 LoRA + 5-TRIT W1.58A8 + FULL FP16 HEAD/KV",
                      model, slots, tok, i8_ad, r_ckpt, dolly, cards, bm25, oracle=False)

    out_d = {"p1": r1, "p2": r2, "p3": r3, "ram_mib_256": tot_mib, "p2_checks": p2_hits}
    (ROOT / f"eval_stageB_results_r{args.rank}.json").write_text(json.dumps(out_d, indent=2), encoding="utf-8")

    p1_hits = count_passes(r1)
    print("\n" + "=" * 78)
    print("STAGE B SUMMARY (SUBSTRING AID — verify exact physics verbatim above!)")
    print("=" * 78)
    for k in p2_hits:
        p3s = ("HIT" if count_passes(r3)[k] else "MISS") if r3 else "—"
        print(f"  {k:18s} | P1-Oracle={'HIT ' if p1_hits[k] else 'MISS'} | P2-RV1103={'HIT ' if p2_hits[k] else 'MISS'} | P3-Diag={p3s}")
    print(f"  P2 Route Acc: {r2['route_ok']}/{r2['route_tot']} | P2 Checks: {sum(p2_hits.values())}/10")
    print(f"  P1 Oracle card/date fails (VA,TK,T4,T5,T6,T7): {sum(1 for k in ('Virgin Australia','Tomoaki Komorida','T4','T5','T6','T7') if not p1_hits[k])}/6")


if __name__ == "__main__":
    main()
