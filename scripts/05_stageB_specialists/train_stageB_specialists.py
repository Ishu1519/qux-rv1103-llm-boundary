#!/usr/bin/env python3
"""Stage B Step 2: Train r=8 FP32-master LoRA specialists + Layer-16 Router on frozen W1.58A8 hard 5-trit trunk.

Loads exp_bitdistill_stageA/best_hard_trit.pt, asserts unique(trits) subset {-1, 0, 1},
freezes 100% of trunk + SubLN + norms + embed_tokens, keeps exact W1.58A8 forward path active
(discrete trits * FP16 row scales + per-token absmax INT8 activation STE), attaches r=8 LoRA
side-branch y = BitLinear_W1.58A8(x) + (alpha/r) * B(A(x)), and trains one specialist at a time.
Also builds Stage B active-vocab shortlists (2,560 core + 512 per specialist).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
ADAPTER_DIR = ROOT / "adapters"
VOCAB_DIR = ROOT / "vocab"
ADAPTER_DIR.mkdir(parents=True, exist_ok=True)
VOCAB_DIR.mkdir(parents=True, exist_ok=True)
STAGEA_CKPT = ROOT.parent / "exp_bitdistill_stageA" / "best_hard_trit.pt"

REPO = "EmotionMachine/PyraLM-50M"
EOS_ID = 1
PAD_ID = 0
MAX_SEQ_LEN = 384
BUCKETS = (64, 128, 192, 256, 384)
VRAM_CAP_GIB = 3.5


def gib(b: int) -> float:
    return b / (1024 ** 3)


def bucket_len(n: int) -> int:
    for b in BUCKETS:
        if n <= b:
            return b
    return MAX_SEQ_LEN


class SubLNRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.register_buffer("weight", torch.ones(dim, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (out * self.weight).to(x.dtype)


class FrozenW158A8WithLoRA(nn.Module):
    """Frozen discrete hard 5-trit weight (trits_i8 * scale_fp16) + A_INT8 STE + optional trainable LoRA."""

    def __init__(self, trits_i8: torch.Tensor, scale_fp16: torch.Tensor, subln_w: torch.Tensor | None, bias_fp16: torch.Tensor | None):
        super().__init__()
        self.in_features = trits_i8.shape[1]
        self.out_features = trits_i8.shape[0]
        # Exact dequantized hard discrete ternary matrix stored as frozen buffer (BF16 compute, exact trit values)
        w_deq = (trits_i8.float() * scale_fp16.float().unsqueeze(-1)).to(torch.bfloat16)
        self.register_buffer("weight_q", w_deq)
        if bias_fp16 is not None:
            self.register_buffer("bias_q", bias_fp16.float().to(torch.bfloat16))
        else:
            self.bias_q = None
        if subln_w is not None:
            self.sub_ln = SubLNRMSNorm(self.in_features, eps=1e-6)
            self.sub_ln.weight.copy_(subln_w.float())
        else:
            self.sub_ln = None

        self.lora_A: nn.Parameter | None = None
        self.lora_B: nn.Parameter | None = None
        self.scaling: float = 2.0
        self.drop: nn.Module = nn.Identity()

    def attach_lora(self, r: int, alpha: float, dropout: float) -> list[nn.Parameter]:
        dev = self.weight_q.device
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.scaling = alpha / r
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        return [self.lora_A, self.lora_B]

    def detach_lora(self) -> None:
        self.lora_A = None
        self.lora_B = None
        self.drop = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.sub_ln is not None:
            x = self.sub_ln(x)
        # Per-token absmax INT8 activation quant with STE (matches Stage A W1.58A8 exactly!)
        xd = x.detach().float()
        asc = xd.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5) / 127.0
        xq = ((xd / asc).round().clamp(-127.0, 127.0) * asc).to(x.dtype)
        x_ste = x + (xq - x.detach())
        out = F.linear(x_ste.to(torch.bfloat16), self.weight_q, self.bias_q)
        if self.lora_A is not None and self.lora_B is not None:
            # Side-branch: y = BitLinear_W1.58A8(x) + (alpha/r) * B(A(x))
            xl = self.drop(x_ste).to(torch.bfloat16)
            dx = F.linear(F.linear(xl, self.lora_A.to(torch.bfloat16)), self.lora_B.to(torch.bfloat16)) * self.scaling
            out = out + dx
        return out.to(x.dtype)


def load_frozen_stageA_trunk() -> tuple[Any, dict[str, FrozenW158A8WithLoRA]]:
    assert STAGEA_CKPT.exists(), f"Missing {STAGEA_CKPT}"
    ckpt = torch.load(STAGEA_CKPT, map_location="cpu", weights_only=True)
    for k, tr in ckpt["trits"].items():
        u = set(torch.unique(tr).tolist())
        assert u.issubset({-1, 0, 1}) and tr.dtype == torch.int8, f"Bad trits in {k}"
    assert len(ckpt["trits"]) == 140
    print(f"Loaded Stage A hard-trit trunk (step={ckpt['meta']['step']}, 140 mats, unique subset {{-1,0,1}} PASS)", flush=True)

    model = AutoModelForCausalLM.from_pretrained(REPO, trust_remote_code=True, dtype=torch.bfloat16, local_files_only=True).cuda()
    model.config.use_cache = False
    fp16_d = ckpt["fp16"]
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name in fp16_d:
                p.data.copy_(fp16_d[name].to(torch.bfloat16).cuda())
    mods: dict[str, FrozenW158A8WithLoRA] = {}
    for k, tr in ckpt["trits"].items():
        parts = k.split(".")
        li, grp, pname = int(parts[2]), parts[3], parts[4]
        mod = FrozenW158A8WithLoRA(tr, ckpt["scales"][k], fp16_d.get(f"{k}.sub_ln.weight"), fp16_d.get(f"{k}.bias")).cuda()
        setattr(getattr(model.model.layers[li], grp), pname, mod)
        mods[k] = mod

    for p in model.parameters():
        p.requires_grad = False
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr()
    return model, mods


def load_encoded(tok: Any, path: Path) -> list[dict[str, Any]]:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for r in rows:
        p_ids = tok.encode(r["prompt"], add_special_tokens=False)
        r_ids = tok.encode(r["reply"], add_special_tokens=False) + [EOS_ID]
        assert EOS_ID not in p_ids and EOS_ID not in r_ids[:-1] and r_ids[-1] == EOS_ID
        ids = p_ids + r_ids
        if len(ids) > MAX_SEQ_LEN or len(r_ids) < 2:
            continue
        st = len(p_ids) - 1
        out.append({"input_ids": ids, "target_pos": list(range(st, st + len(r_ids)))})
    return out


def collate(items: list[dict[str, Any]]):
    ml = bucket_len(max(len(e["input_ids"]) for e in items))
    bs = len(items)
    x = torch.full((bs, ml), PAD_ID, dtype=torch.long)
    attn = torch.zeros((bs, ml), dtype=torch.long)
    bi_l, ti_l, tg_l = [], [], []
    for bi, e in enumerate(items):
        ids = e["input_ids"]; L = len(ids)
        x[bi, :L] = torch.tensor(ids, dtype=torch.long)
        attn[bi, :L] = 1
        for t in e["target_pos"]:
            bi_l.append(bi); ti_l.append(t); tg_l.append(ids[t + 1])
    return (
        x.cuda(non_blocking=True), attn.cuda(non_blocking=True),
        torch.tensor(bi_l, dtype=torch.long, device="cuda"),
        torch.tensor(ti_l, dtype=torch.long, device="cuda"),
        torch.tensor(tg_l, dtype=torch.long, device="cuda"),
    )


def eval_ce(model: Any, val_items: list[dict[str, Any]], bs: int = 4) -> float:
    model.eval()
    tl = tt = 0.0
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for i in range(0, len(val_items), bs):
            x, attn, bi, ti, tg = collate(val_items[i : i + bs])
            h = model.model(x, attention_mask=attn, use_cache=False)
            logits = F.linear(h[bi, ti].to(torch.bfloat16), model.lm_head.weight.to(torch.bfloat16)).float()
            tl += float(F.cross_entropy(logits, tg, reduction="sum", label_smoothing=0.0).item())
            tt += int(tg.numel())
    return tl / max(1.0, tt)


def train_one(model: Any, mods: dict[str, FrozenW158A8WithLoRA], tok: Any, name: str, tr_f: str, va_f: str, r: int, lr: float, max_ep: float, seed: int):
    print("\n" + "=" * 72, flush=True)
    print(f"STAGE B TRAINING: {name} (r={r}, alpha={2*r}, lr={lr}, frozen W1.58A8 trunk)", flush=True)
    print("=" * 72, flush=True)
    tr_items = load_encoded(tok, DATA_DIR / tr_f)
    va_items = load_encoded(tok, DATA_DIR / va_f)
    eff_bs = 16
    steps = max(40, int(round(max_ep * len(tr_items) / eff_bs)))
    eval_every = max(20, steps // 5)
    warmup = max(8, steps // 10)
    print(f"Data: train={len(tr_items)} | val={len(va_items)} | steps={steps} (~{steps*eff_bs/len(tr_items):.2f} ep, eval_every={eval_every})", flush=True)

    gc.collect(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    lora_params: list[nn.Parameter] = []
    for mod in mods.values():
        lora_params.extend(mod.attach_lora(r=r, alpha=2.0 * r, dropout=0.05))
    assert all(not p.requires_grad for n, p in model.named_parameters() if "lora_" not in n)
    opt = torch.optim.AdamW(lora_params, lr=lr, weight_decay=0.01, fused=True)
    assert all(p.dtype == torch.float32 for g in opt.param_groups for p in g["params"])
    print(f"LoRA attached: {sum(p.numel() for p in lora_params):,} FP32 params | trunk 100% frozen W1.58A8", flush=True)

    rng = random.Random(seed)
    pool: list[dict[str, Any]] = []
    def next_eb():
        nonlocal pool
        out = []
        while len(out) < eff_bs:
            if not pool:
                pool = list(tr_items); rng.shuffle(pool)
            k = min(eff_bs - len(out), len(pool))
            out.extend(pool[:k]); pool = pool[k:]
        return out

    val0 = eval_ce(model, va_items)
    best_val, best_step = val0, 0
    best_state = {k: {"A": m.lora_A.detach().cpu().clone(), "B": m.lora_B.detach().cpu().clone()} for k, m in mods.items()}
    print(f"  [EVAL step=  0] val_ce={val0:.5f}", flush=True)

    t0 = time.perf_counter()
    r_ce = r_n = 0.0
    for step in range(1, steps + 1):
        cur_lr = (lr * step / warmup) if step <= warmup else (lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, steps - warmup)))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        model.train()
        opt.zero_grad(set_to_none=True)
        eb = next_eb()
        eb.sort(key=lambda e: len(e["input_ids"]), reverse=True)
        mbs, cur, cb = [], [], 0
        for e in eb:
            b = bucket_len(len(e["input_ids"])); nb = max(cb, b)
            if cur and (len(cur) >= 8 or nb * (len(cur) + 1) > 2048):
                mbs.append(cur); cur, cb = [e], b
            else:
                cur.append(e); cb = nb
        if cur:
            mbs.append(cur)
        tot_tok = sum(len(e["target_pos"]) for e in eb)
        s_sum = 0.0
        for mb in mbs:
            x, attn, bi, ti, tg = collate(mb)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = model.model(x, attention_mask=attn, use_cache=False)
                logits = F.linear(h[bi, ti].to(torch.bfloat16), model.lm_head.weight.to(torch.bfloat16)).float()
                ls = F.cross_entropy(logits, tg, reduction="sum", label_smoothing=0.0)
                (ls / tot_tok).backward()
            s_sum += float(ls.item())
        torch.nn.utils.clip_grad_norm_(lora_params, 1.0)
        opt.step()
        r_ce += s_sum / tot_tok; r_n += 1.0

        if step % eval_every == 0 or step == steps:
            vc = eval_ce(model, va_items)
            tag = ""
            if vc < best_val:
                best_val, best_step = vc, step
                best_state = {k: {"A": m.lora_A.detach().cpu().clone(), "B": m.lora_B.detach().cpu().clone()} for k, m in mods.items()}
                tag = " <- NEW BEST"
            print(f"  [EVAL step={step:3d}/{steps}] lr={cur_lr:.2e} | tr_ce={r_ce/max(1,r_n):.4f} | val_ce={vc:.5f}{tag} | {time.perf_counter()-t0:.1f}s", flush=True)
            r_ce = r_n = 0.0

    pa, pr = gib(torch.cuda.max_memory_allocated()), gib(torch.cuda.max_memory_reserved())
    print(f"Peak VRAM ({name}): alloc={pa:.3f} GiB | resv={pr:.3f} GiB (cap < {VRAM_CAP_GIB:.3f} GiB)", flush=True)
    assert pr < VRAM_CAP_GIB
    out_path = ADAPTER_DIR / (f"{name}.pt" if r == 8 else f"{name}_r{r}.pt")
    torch.save({"name": name, "rank": r, "alpha": 2.0 * r, "best_step": best_step, "total_steps": steps,
                "val0_ce": val0, "best_val_ce": best_val, "peak_alloc_gib": pa, "peak_resv_gib": pr,
                "weights": best_state}, out_path)
    print(f"SAVED {name} -> {out_path} (best_step={best_step}, best_val_ce={best_val:.5f})", flush=True)
    for mod in mods.values():
        mod.detach_lora()
    del lora_params, opt, best_state
    gc.collect(); torch.cuda.empty_cache()
    return {"name": name, "val0_ce": val0, "best_val_ce": best_val, "best_step": best_step, "peak_alloc_gib": pa, "peak_resv_gib": pr}


def extract_l16(model: Any, tok: Any, rows: list[dict[str, Any]], bs: int = 16):
    model.eval()
    cap: list[torch.Tensor] = []
    hook = model.model.layers[16].attn_in_norm.register_forward_hook(lambda m, i, o: cap.append(o.detach().float()))
    feats, labels = [], []
    try:
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(rows), bs):
                ch = rows[i : i + bs]
                enc = [tok.encode(r["query"], add_special_tokens=False)[:96] or [PAD_ID] for r in ch]
                ml = max(len(e) for e in enc)
                x = torch.full((len(ch), ml), PAD_ID, dtype=torch.long, device="cuda")
                attn = torch.zeros((len(ch), ml), dtype=torch.long, device="cuda")
                for bi, e in enumerate(enc):
                    x[bi, :len(e)] = torch.tensor(e, dtype=torch.long, device="cuda"); attn[bi, :len(e)] = 1
                cap.clear()
                _ = model.model(x, attention_mask=attn, use_cache=False)
                m = attn.unsqueeze(-1).float()
                hm = (cap[0] * m).sum(dim=1) / m.sum(dim=1).clamp_min(1.0)
                sc = torch.tensor([[
                    float(r["top1_bm25_norm"]), float(r["has_card"]), float(r["card_same_as_prev"]),
                    1.0 if int(r["prev_route"]) == 0 else 0.0,
                    1.0 if int(r["prev_route"]) == 1 else 0.0,
                    1.0 if int(r["prev_route"]) == 2 else 0.0,
                ] for r in ch], dtype=torch.float32, device="cuda")
                feats.append(torch.cat([hm, sc], dim=-1).cpu())
                labels.extend(int(r["label"]) for r in ch)
    finally:
        hook.remove()
    return torch.cat(feats, dim=0), torch.tensor(labels, dtype=torch.long)


def train_router(model: Any, tok: Any, seed: int):
    print("\n" + "=" * 72, flush=True)
    print("STAGE B LAYER-16 ROUTER (518 -> 64 -> 3, frozen hard 5-trit W1.58A8 hidden states)", flush=True)
    print("=" * 72, flush=True)
    torch.manual_seed(seed)
    tr_r = [json.loads(l) for l in (DATA_DIR / "data_router_B.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    va_r = [json.loads(l) for l in (DATA_DIR / "val_router_B.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    X_tr, y_tr = extract_l16(model, tok, tr_r)
    X_va, y_va = extract_l16(model, tok, va_r)
    hm, hs = X_tr[:, :512].mean(0, keepdim=True), X_tr[:, :512].std(0, keepdim=True).clamp_min(1e-4)
    X_tn = torch.cat([(X_tr[:, :512] - hm) / hs, X_tr[:, 512:]], dim=-1)
    X_vn = torch.cat([(X_va[:, :512] - hm) / hs, X_va[:, 512:]], dim=-1)
    cw = y_tr.numel() / (3.0 * torch.bincount(y_tr, minlength=3).float().clamp_min(1.0))
    mlp = nn.Sequential(nn.Linear(518, 64), nn.GELU(), nn.Linear(64, 3))
    opt = torch.optim.AdamW(mlp.parameters(), lr=1.5e-3, weight_decay=1e-2)
    b_acc, b_ep, b_st = -1.0, 0, None
    for ep in range(1, 41):
        mlp.train(); perm = torch.randperm(X_tn.shape[0])
        for i in range(0, X_tn.shape[0], 32):
            idx = perm[i : i + 32]; opt.zero_grad()
            F.cross_entropy(mlp(X_tn[idx]), y_tr[idx], weight=cw).backward(); opt.step()
        mlp.eval()
        with torch.no_grad():
            acc = float((mlp(X_vn).argmax(-1) == y_va).float().mean().item())
            if acc >= b_acc:
                b_acc, b_ep = acc, ep; b_st = {k: v.clone() for k, v in mlp.state_dict().items()}
    mlp.load_state_dict(b_st)
    with torch.no_grad():
        pred = mlp(X_vn).argmax(-1)
        cm = torch.zeros(3, 3, dtype=torch.long)
        for yt, yp in zip(y_va.tolist(), pred.tolist()):
            cm[yt, yp] += 1
        bys: dict[str, list[int]] = {}
        for r, yp in zip(va_r, pred.tolist()):
            sc = bys.setdefault(r["slice"], [0, 0]); sc[0] += int(yp == int(r["label"])); sc[1] += 1
    np_r = sum(p.numel() for p in mlp.parameters())
    fp16_b = np_r * 2
    print(f"Router B BEST ep={b_ep} | val_acc={b_acc:.4f} | params={np_r:,} ({fp16_b:,} B FP16)", flush=True)
    print(f"Confusion matrix (rows=CHAT/READER/TECH, cols=pred): {cm.tolist()}", flush=True)
    print("Per-slice:", {k: f"{v[0]}/{v[1]} ({100*v[0]/v[1]:.1f}%)" for k, v in sorted(bys.items())}, flush=True)
    torch.save({"state_dict": b_st, "h_mean": hm, "h_std": hs, "best_ep": b_ep, "best_val_acc": b_acc,
                "params": np_r, "fp16_bytes": fp16_b, "layer": 16}, ADAPTER_DIR / "router_l16.pt")
    return {"best_val_acc": b_acc, "params": np_r, "fp16_bytes": fp16_b, "cm": cm.tolist()}


def build_vocab(tok: Any):
    uc: Counter[int] = Counter(); sc: dict[str, Counter[int]] = {}
    for sn, fn in (("chat", "data_chat_B.jsonl"), ("reader", "data_reader_B.jsonl"), ("tech", "data_tech_B.jsonl")):
        c: Counter[int] = Counter()
        for l in (DATA_DIR / fn).read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                ids = tok.encode(r["prompt"] + r["reply"], add_special_tokens=False)
                c.update(ids); uc.update(ids)
        sc[sn] = c
    core = [PAD_ID, EOS_ID]
    for tid, _ in uc.most_common():
        if len(core) >= 2560: break
        if tid not in core: core.append(int(tid))
    cset = set(core)
    (VOCAB_DIR / "core_vocab_2560.json").write_text(json.dumps(sorted(core)), encoding="utf-8")
    for sn, c in sc.items():
        ex = [int(tid) for tid, _ in c.most_common() if tid not in cset][:512]
        if len(ex) < 512:
            used = cset | set(ex)
            for tid, _ in uc.most_common():
                if len(ex) >= 512: break
                if tid not in used: ex.append(int(tid)); used.add(int(tid))
        (VOCAB_DIR / f"shortlist_{sn}_512.json").write_text(json.dumps(ex), encoding="utf-8")
    print(f"Vocab shortlists built: 2560 core + 512/spec + 256 dyn = 3328 x 514 B = {3328*514:,} B (1.631 MiB)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True, local_files_only=True)
    model, mods = load_frozen_stageA_trunk()
    sums = [
        train_one(model, mods, tok, "s_reader", "data_reader_B.jsonl", "val_reader_B.jsonl", args.rank, args.lr, 2.3, args.seed),
        train_one(model, mods, tok, "s_chat",   "data_chat_B.jsonl",   "val_chat_B.jsonl",   args.rank, args.lr, 2.3, args.seed),
        train_one(model, mods, tok, "s_tech",   "data_tech_B.jsonl",   "val_tech_B.jsonl",   args.rank, args.lr, 3.0, args.seed),
    ]
    sums.append({"name": "router_l16", **train_router(model, tok, args.seed)})
    build_vocab(tok)
    (ADAPTER_DIR / f"train_summary_B_r{args.rank}.json").write_text(json.dumps(sums, indent=2), encoding="utf-8")
    print("\nSTAGE B TRAINING COMPLETE:\n" + json.dumps(sums, indent=2))


if __name__ == "__main__":
    main()
