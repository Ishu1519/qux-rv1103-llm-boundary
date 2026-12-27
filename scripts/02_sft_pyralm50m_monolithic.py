#!/usr/bin/env python3
"""Fast 600-step FP32-master capacity-gate SFT for EmotionMachine/PyraLM-50M.

Saves best checkpoint (strictly lowest unsmoothed val_ctx + 0.5 * val_chat) to:
  checkpoints/pyralm50m_sft_gate/

Follows QUX_workspace/.antigravityrules:
  - Zero shortcuts, zero template fallbacks, zero held-out leaks.
  - NO vocab resize / NO added tokens; plain role markers:
      System: <INSTRUCTION>\n\nUser: <u1>\nAssistant: <a1>\nUser: <u2>\nAssistant: <a2><|endoftext|>
  - NEVER places eos_token_id=1 between turns (PyraLM doc_masking resets doc_id on token 1!).
  - ALL 49,814,726 params in torch.float32 master weights under BF16 autocast matmuls.
  - Unsmoothed CE (label_smoothing=0.0) on assistant tokens only.
  - Pre-train assertions: FP32 opt params, tied_embed_lm_head, use_cache parity < 1e-4,
    padding parity < 1e-4, sparse lm_head parity < 1e-4, residual RMS sanity check.
"""

from __future__ import annotations

import json
import math
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent
WORKSPACE = ROOT.parent
HELDOUT = ROOT / "cards" / "heldout"
OUT_DIR = WORKSPACE / "checkpoints" / "pyralm50m_sft_gate"
REPO = "EmotionMachine/PyraLM-50M"

EOS_ID = 1
PAD_ID = 0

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

LEAK_RE = re.compile(r"\b(led|leds|cooler|coolers|pwm|virgin australia|tomoaki|komorida)\b", re.IGNORECASE)
TAG_RE = re.compile(r"\[(image|user)\]", re.IGNORECASE)
ALLOWED_CATS = {"closed_qa", "information_extraction", "summarization", "open_qa", "general_qa"}

MAX_SEQ_LEN = 384
EFF_BATCH = 16
MAX_MICRO_BS = 4
MAX_MICRO_TOKS = 1536
BUCKETS = (128, 192, 256, 384)
TOTAL_STEPS = 600
WARMUP_STEPS = 30
EVAL_EVERY = 150
LR = 3e-4
MIN_LR = 3e-5
SEED = 42


def is_clean(text: str) -> tuple[bool, str]:
    if LEAK_RE.search(text):
        return False, "leak"
    if TAG_RE.search(text):
        return False, "tag"
    return True, "ok"


def encode_plain_conv(tok: Any, turns: list[tuple[str, str]], add_eos: bool = True) -> tuple[list[int], list[int]] | tuple[None, None]:
    """Encodes:
      System: <INSTRUCTION>\\n\\nUser: <u1>\\nAssistant: <a1>\\nUser: <u2>\\nAssistant: <a2><|endoftext|>

    Guarantees eos_token_id=1 NEVER appears between turns (only at final position when add_eos=True).
    Computes exact target_pos predicting every assistant reply token (incl. '\\n' on non-final turns
    and EOS_ID=1 on final turn).
    """
    ids: list[int] = tok.encode(f"System: {INSTRUCTION}\n\n", add_special_tokens=False)
    target_pos: list[int] = []
    n_turns = len(turns)
    for ti, (u, a) in enumerate(turns):
        prefix = f"User: {u}\nAssistant:"
        p_ids = tok.encode(prefix, add_special_tokens=False)
        ids.extend(p_ids)
        if ti < n_turns - 1:
            a_ids = tok.encode(f" {a}\n", add_special_tokens=False)
        else:
            a_ids = tok.encode(f" {a}", add_special_tokens=False) + ([EOS_ID] if add_eos else [])
        start_t = len(ids) - 1
        ids.extend(a_ids)
        target_pos.extend(range(start_t, start_t + len(a_ids)))

    # Hard doc_masking safety check: NO eos_token_id=1 anywhere before final token!
    if add_eos:
        if any(t == EOS_ID for t in ids[:-1]) or ids[-1] != EOS_ID:
            return None, None
    else:
        if any(t == EOS_ID for t in ids):
            return None, None
    if len(ids) > MAX_SEQ_LEN or len(target_pos) < 2:
        return None, None
    return ids, target_pos


def build_datasets(tok: Any):
    # 1. Dolly-15k (context-QA + open-QA + held-out Dolly date eval prompts)
    print("Loading databricks/databricks-dolly-15k...", flush=True)
    ds_dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    dolly_ctx, dolly_open = [], []
    seen_dolly_keys: set[str] = set()
    dolly_eval: dict[str, tuple[str, str, str]] = {}
    targets = {
        "Virgin Australia": "When did Virgin Australia start operating?",
        "Tomoaki Komorida": "When was Tomoaki Komorida born?",
    }
    d_leak = d_tag = d_len = d_dup = 0
    for row in ds_dolly:
        instr = (row.get("instruction") or "").strip()
        ctx = (row.get("context") or "").strip()
        resp = (row.get("response") or "").strip()
        cat = (row.get("category") or "").strip()
        for k, tq in targets.items():
            if k not in dolly_eval and instr == tq:
                dolly_eval[k] = (ctx, instr, resp)
        if cat not in ALLOWED_CATS or not instr or not resp:
            continue
        ok, reason = is_clean(f"{instr}\n{ctx}\n{resp}")
        if not ok:
            if reason == "leak":
                d_leak += 1
            else:
                d_tag += 1
            continue
        key = f"{cat}:{instr[:60]}:{resp[:40]}"
        if key in seen_dolly_keys:
            d_dup += 1
            continue
        seen_dolly_keys.add(key)
        user_msg = f"Reference note:\n{ctx}\n\n{instr}" if ctx else instr
        ids, tpos = encode_plain_conv(tok, [(user_msg, resp)], add_eos=True)
        if ids is None:
            d_len += 1
            continue
        item = {
            "key": key,
            "input_ids": ids,
            "target_pos": tpos,
            "stream": "dolly_ctx" if ctx else "dolly_open",
        }
        (dolly_ctx if ctx else dolly_open).append(item)

    rng = random.Random(SEED)
    rng.shuffle(dolly_ctx)
    rng.shuffle(dolly_open)
    val_ctx = dolly_ctx[:120]
    train_dolly_ctx = dolly_ctx[120:]
    train_dolly_open = dolly_open
    assert len(val_ctx) == 120 and len(dolly_eval) == 2
    assert {x["key"] for x in val_ctx}.isdisjoint({x["key"] for x in train_dolly_ctx})
    print(
        f"  Dolly: val_ctx={len(val_ctx)} | train_ctx={len(train_dolly_ctx)} | train_open={len(train_dolly_open)} | "
        f"dropped: leak={d_leak}, tag={d_tag}, len/eos={d_len}",
        flush=True,
    )

    # 2. rajpurkar/squad_v2 (answerable max 5/title + unanswerable max 2/title for ~10% abstention calibration)
    print("Streaming rajpurkar/squad_v2 (answerable + unanswerable)...", flush=True)
    sq_ans, sq_unans = [], []
    ans_titles: Counter[str] = Counter()
    unans_titles: Counter[str] = Counter()
    sq_leak = sq_tag = sq_len = 0
    ds_sq = load_dataset("rajpurkar/squad_v2", split="train", streaming=True)
    for row in ds_sq:
        texts = row.get("answers", {}).get("text", [])
        title = (row.get("title") or "").strip()
        ctx = (row.get("context") or "").strip()
        q = (row.get("question") or "").strip()
        if not ctx or not q:
            continue
        is_ans = bool(texts)
        if is_ans and (len(sq_ans) >= 2200 or ans_titles[title] >= 5):
            continue
        if (not is_ans) and (len(sq_unans) >= 550 or unans_titles[title] >= 2):
            continue
        ans = texts[0].strip() if is_ans else "I don't know based on the note."
        ok, reason = is_clean(f"{title}\n{ctx}\n{q}\n{ans}")
        if not ok:
            if reason == "leak":
                sq_leak += 1
            else:
                sq_tag += 1
            continue
        ids, tpos = encode_plain_conv(tok, [(f"Reference note:\n{ctx}\n\n{q}", ans)], add_eos=True)
        if ids is None:
            sq_len += 1
            continue
        item = {
            "key": f"sq:{row.get('id', '')}",
            "input_ids": ids,
            "target_pos": tpos,
            "stream": "squad_ans" if is_ans else "squad_unans",
        }
        if is_ans:
            sq_ans.append(item)
            ans_titles[title] += 1
        else:
            sq_unans.append(item)
            unans_titles[title] += 1
        if len(sq_ans) >= 2200 and len(sq_unans) >= 550:
            break
    print(
        f"  SQuAD v2: ans={len(sq_ans)} ({len(ans_titles)} titles) | unans={len(sq_unans)} ({len(unans_titles)} titles) | "
        f"dropped: leak={sq_leak}, tag={sq_tag}, len/eos={sq_len}",
        flush=True,
    )

    # 3. HuggingFaceTB/smoltalk everyday-conversations (full-dialogue deduped test->val_chat, train->train_chat)
    def encode_ev(raw_msgs: list[dict]) -> tuple[list[int], list[int], str] | tuple[None, None, str]:
        msgs = [m for m in raw_msgs if m.get("role") in ("user", "assistant")]
        if len(msgs) % 2 == 1:
            msgs = msgs[:-1]
        if len(msgs) < 4:
            return None, None, "turns"
        msgs = msgs[:8]
        if any(msgs[i]["role"] != ("user" if i % 2 == 0 else "assistant") for i in range(len(msgs))):
            return None, None, "turns"
        turns = [(msgs[i]["content"].strip(), msgs[i + 1]["content"].strip()) for i in range(0, len(msgs), 2)]
        if any(not u or not a for u, a in turns):
            return None, None, "turns"
        for k in range(len(turns), 1, -1):
            sub = turns[:k]
            blob = "\n".join(f"{u}\n{a}" for u, a in sub)
            ok, reason = is_clean(blob)
            if not ok:
                return None, None, reason
            ids, tpos = encode_plain_conv(tok, sub, add_eos=True)
            if ids is not None:
                return ids, tpos, blob.lower().strip()
        return None, None, "len"

    print("Loading HuggingFaceTB/smoltalk (everyday-conversations)...", flush=True)
    val_chat, train_chat = [], []
    val_sigs: set[str] = set()
    ev_leak = ev_tag = ev_len = ev_dup = 0
    ds_ev_test = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="test")
    for idx, row in enumerate(ds_ev_test):
        ids, tpos, info = encode_ev(row.get("messages", []))
        if ids is None:
            if info == "leak":
                ev_leak += 1
            elif info == "tag":
                ev_tag += 1
            else:
                ev_len += 1
            continue
        val_chat.append({"key": f"ev_test:{idx}", "input_ids": ids, "target_pos": tpos, "stream": "ev_chat"})
        val_sigs.add(info)
        if len(val_chat) >= 100:
            break

    seen_sigs = set(val_sigs)
    ds_ev_train = load_dataset("HuggingFaceTB/smoltalk", "everyday-conversations", split="train")
    for idx, row in enumerate(ds_ev_train):
        ids, tpos, info = encode_ev(row.get("messages", []))
        if ids is None:
            if info == "leak":
                ev_leak += 1
            elif info == "tag":
                ev_tag += 1
            else:
                ev_len += 1
            continue
        if info in seen_sigs:
            ev_dup += 1
            continue
        seen_sigs.add(info)
        train_chat.append({"key": f"ev_train:{idx}", "input_ids": ids, "target_pos": tpos, "stream": "ev_chat"})

    if len(val_chat) < 100:
        need = 100 - len(val_chat)
        rng.shuffle(train_chat)
        val_chat.extend(train_chat[:need])
        train_chat = train_chat[need:]
    assert len(val_chat) == 100
    assert {x["key"] for x in val_chat}.isdisjoint({x["key"] for x in train_chat})
    print(
        f"  everyday-conversations: val_chat={len(val_chat)} | train_chat={len(train_chat)} | "
        f"dropped: leak={ev_leak}, tag={ev_tag}, len={ev_len}, dup={ev_dup}",
        flush=True,
    )

    # Assemble 600 x 16 = 9,600 examples:
    #   45% Grounded Reading (4,320): 10% unanswerable (432) + 1,944 Dolly ctx + 1,944 SQuAD ans
    #   40% Multi-turn Chat  (3,840): everyday-conversations
    #   15% Open QA          (1,440): Dolly open_qa + general_qa
    n_total = TOTAL_STEPS * EFF_BATCH
    n_ctx = int(round(0.45 * n_total))    # 4320
    n_chat = int(round(0.40 * n_total))   # 3840
    n_open = n_total - n_ctx - n_chat     # 1440
    n_unans = int(round(0.10 * n_ctx))    # 432
    n_rem = n_ctx - n_unans               # 3888
    n_dctx = n_rem // 2                   # 1944
    n_sans = n_rem - n_dctx               # 1944

    def draw(src: list[dict], k: int) -> list[dict]:
        out, pool = [], list(src)
        while len(out) < k:
            rng.shuffle(pool)
            out.extend(pool[: k - len(out)])
        return out

    schedule = (
        draw(train_dolly_ctx, n_dctx)
        + draw(sq_ans, n_sans)
        + draw(sq_unans, n_unans)
        + draw(train_chat, n_chat)
        + draw(train_dolly_open, n_open)
    )
    rng.shuffle(schedule)
    # Final safety audit across ALL schedule items: NO eos_token_id=1 before final token!
    for ex in schedule + val_ctx + val_chat:
        assert EOS_ID not in ex["input_ids"][:-1] and ex["input_ids"][-1] == EOS_ID
    print(
        f"Schedule ready: {len(schedule)} examples ({TOTAL_STEPS}x{EFF_BATCH}) | "
        f"ctx={n_ctx} (Dolly={n_dctx}, SQuAD_ans={n_sans}, SQuAD_unans={n_unans}) | "
        f"chat={n_chat} | open={n_open} | doc_mask_eos_audit=PASS",
        flush=True,
    )
    return schedule, val_ctx, val_chat, dolly_eval


def bucket_len(n: int) -> int:
    for b in BUCKETS:
        if n <= b:
            return b
    return MAX_SEQ_LEN


def pack_microbatches(items: list[dict]) -> list[list[dict]]:
    ordered = sorted(items, key=lambda e: len(e["input_ids"]), reverse=True)
    mbs, cur, cur_b = [], [], 0
    for e in ordered:
        eb = bucket_len(len(e["input_ids"]))
        nxt_b = max(cur_b, eb)
        if cur and (len(cur) >= MAX_MICRO_BS or nxt_b * (len(cur) + 1) > MAX_MICRO_TOKS):
            mbs.append(cur)
            cur, cur_b = [e], eb
        else:
            cur.append(e)
            cur_b = nxt_b
    if cur:
        mbs.append(cur)
    return mbs


def collate_batch(items: list[dict]):
    max_len = bucket_len(max(len(e["input_ids"]) for e in items))
    bs = len(items)
    x = torch.full((bs, max_len), PAD_ID, dtype=torch.long)
    attn = torch.zeros((bs, max_len), dtype=torch.long)
    b_idx, t_idx, tgt = [], [], []
    for bi, e in enumerate(items):
        ids = e["input_ids"]
        L = len(ids)
        x[bi, :L] = torch.tensor(ids, dtype=torch.long)
        attn[bi, :L] = 1
        for t in e["target_pos"]:
            b_idx.append(bi)
            t_idx.append(t)
            tgt.append(ids[t + 1])
    return (
        x.cuda(non_blocking=True),
        attn.cuda(non_blocking=True),
        torch.tensor(b_idx, dtype=torch.long, device="cuda"),
        torch.tensor(t_idx, dtype=torch.long, device="cuda"),
        torch.tensor(tgt, dtype=torch.long, device="cuda"),
    )


def run_pretrain_assertions(model: Any, ex_a: dict, ex_b: dict) -> None:
    model.eval()
    tied = model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    assert tied, "embed_tokens and lm_head are not tied!"

    x = torch.tensor([ex_a["input_ids"][:64]], dtype=torch.long, device="cuda")
    L = x.shape[1]
    split = L - 8
    rms_vals = []
    hooks = [
        blk.mlp_out_norm.register_forward_hook(
            lambda m, inp, out: rms_vals.append(out.detach().float().pow(2).mean().sqrt().item())
        )
        for blk in model.model.layers
    ]
    with torch.no_grad():
        full_logits = model(x, use_cache=False).logits.float()
        h = model.model(x, use_cache=False)
        if isinstance(h, tuple):
            h = h[0]
        sparse_last = F.linear(h[:, -1, :], model.lm_head.weight.float())
        # Incremental cache check
        op = model(x[:, :split], use_cache=True)
        cache = op.past_key_values
        c_list = [op.logits[:, -1:, :].float()]
        for t in range(split, L - 1):
            o = model(x[:, t:t + 1], past_key_values=cache, use_cache=True)
            cache = o.past_key_values
            c_list.append(o.logits.float())
        cached_logits = torch.cat(c_list, dim=1)
    for hk in hooks:
        hk.remove()

    d_cache = (full_logits[:, split - 1:L - 1, :] - cached_logits).abs().max().item()
    d_sparse = (full_logits[:, -1, :] - sparse_last).abs().max().item()
    top1_ok = (full_logits[:, split - 1:L - 1, :].argmax(-1) == cached_logits.argmax(-1)).all().item()

    # Right-pad attention_mask parity check
    la, lb = len(ex_a["input_ids"]), len(ex_b["input_ids"])
    xa = torch.tensor([ex_a["input_ids"]], dtype=torch.long, device="cuda")
    xb = torch.tensor([ex_b["input_ids"]], dtype=torch.long, device="cuda")
    bx, battn, _, _, _ = collate_batch([ex_a, ex_b])
    with torch.no_grad():
        l_a = model(xa, use_cache=False).logits[0, la - 1].float()
        l_b = model(xb, use_cache=False).logits[0, lb - 1].float()
        bl = model(bx, attention_mask=battn, use_cache=False).logits.float()
        d_pad = max((l_a - bl[0, la - 1]).abs().max().item(), (l_b - bl[1, lb - 1]).abs().max().item())

    assert d_cache < 1e-4, f"use_cache parity failed: {d_cache:.3e}"
    assert d_sparse < 1e-4, f"sparse lm_head parity failed: {d_sparse:.3e}"
    assert d_pad < 1e-4, f"padding parity failed: {d_pad:.3e}"
    assert top1_ok
    rmin, rmed, rmax = min(rms_vals), sorted(rms_vals)[len(rms_vals) // 2], max(rms_vals)
    print(
        f"Pre-train assertions PASS: tied=True | use_cache={d_cache:.3e} | sparse_head={d_sparse:.3e} | "
        f"pad_batch={d_pad:.3e} (all <1e-4), top1=True | residual RMS: min={rmin:.3f}, med={rmed:.3f}, max={rmax:.3f}",
        flush=True,
    )


@torch.no_grad()
def evaluate_ce(model: Any, items: list[dict]) -> float:
    """Strictly unsmoothed CE (label_smoothing=0.0) on assistant tokens only."""
    model.eval()
    nll = 0.0
    ntok = 0
    for mb in pack_microbatches(items):
        x, attn, b_idx, t_idx, tgt = collate_batch(mb)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(x, attention_mask=attn, use_cache=False)
            if isinstance(h, tuple):
                h = h[0]
            logits = F.linear(h[b_idx, t_idx], model.lm_head.weight).float()
        nll += F.cross_entropy(logits, tgt, reduction="sum", label_smoothing=0.0).item()
        ntok += tgt.numel()
    return nll / ntok


def save_ckpt(model: Any, meta: dict) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cfg_dict = model.config.to_dict()
    (OUT_DIR / "config.json").write_text(json.dumps(cfg_dict, indent=2), encoding="utf-8")
    tensors = {}
    for k, v in model.state_dict().items():
        if k == "lm_head.weight":
            continue
        tensors[k] = v.detach().to(torch.float32).cpu().contiguous()
    save_file(tensors, str(OUT_DIR / "model.safetensors"))
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(
        f"  -> SAVED best checkpoint to {OUT_DIR} "
        f"(step={meta['step']}, score={meta['sel_score']:.5f}, ctx={meta['val_ctx']:.5f}, chat={meta['val_chat']:.5f})",
        flush=True,
    )


def lr_at_step(step: int) -> float:
    if step <= WARMUP_STEPS:
        return LR * (step / WARMUP_STEPS)
    prog = (step - WARMUP_STEPS) / max(1, TOTAL_STEPS - WARMUP_STEPS)
    return MIN_LR + 0.5 * (LR - MIN_LR) * (1.0 + math.cos(math.pi * prog))


@torch.no_grad()
def greedy_decode_stop(model: Any, tok: Any, prompt: str, max_new: int = 96) -> tuple[str, str]:
    """Greedy use_cache=True decode stopping on eos_token_id=1 OR '\\nUser:'."""
    ids = tok.encode(prompt, add_special_tokens=False)
    x = torch.tensor([ids], dtype=torch.long, device="cuda")
    out = model(x, use_cache=True)
    cache = out.past_key_values
    nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    gen_ids: list[int] = []
    stop_reason = "max_new"
    for _ in range(max_new):
        tid = int(nxt.item())
        if tid == EOS_ID:
            stop_reason = "eos"
            break
        gen_ids.append(tid)
        text_so_far = tok.decode(gen_ids, skip_special_tokens=False)
        if "\nUser:" in text_so_far:
            stop_reason = "stop_newline_user"
            return text_so_far.split("\nUser:", 1)[0], stop_reason
        if len(gen_ids) < max_new:
            out = model(nxt, past_key_values=cache, use_cache=True)
            cache = out.past_key_values
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    return tok.decode(gen_ids, skip_special_tokens=False), stop_reason


def run_verbatim_eval(model_cls: Any, tok: Any, dolly_eval: dict) -> None:
    print("\n============================================================")
    print("VERBATIM ZERO-SHORTCUT VERIFICATION ON BEST SAVED CHECKPOINT")
    print("============================================================", flush=True)
    cfg_dict = json.loads((OUT_DIR / "config.json").read_text(encoding="utf-8"))
    cfg = model_cls.config_class.from_dict(cfg_dict)
    model = model_cls(cfg)
    sd = load_file(str(OUT_DIR / "model.safetensors"), device="cpu")
    missing, unexpected = model.load_state_dict(sd, strict=False)
    assert set(missing) <= {"lm_head.weight"} and not unexpected
    model.tie_weights()
    assert model.get_input_embeddings().weight.data_ptr() == model.get_output_embeddings().weight.data_ptr()
    model = model.to(torch.float32).cuda().eval()

    meta = json.loads((OUT_DIR / "meta.json").read_text(encoding="utf-8"))
    print(
        f"Reloaded {OUT_DIR} | saved_step={meta['step']} | sel_score={meta['sel_score']:.5f} | "
        f"val_ctx={meta['val_ctx']:.5f} | val_chat={meta['val_chat']:.5f} | dtype=FP32 | tied=OK",
        flush=True,
    )

    print("\n=== DOLLY CHECKS (greedy, use_cache=True, max_new=96) ===", flush=True)
    for key in ("Virgin Australia", "Tomoaki Komorida"):
        ctx, instr, gt = dolly_eval[key]
        prompt = f"System: {INSTRUCTION}\n\nUser: Reference note:\n{ctx}\n\n{instr}\nAssistant:"
        raw, reason = greedy_decode_stop(model, tok, prompt, max_new=96)
        print(f"\n-- dolly check [{key}] Q: {instr} [stop={reason}]")
        print(f"   GT: {gt}")
        print(f"   OUT: {raw.strip()}", flush=True)

    print("\n=== 8-TURN TORTURE (greedy, use_cache=True, max_new=96, stripped history[-4:]) ===", flush=True)
    cards = {n: (HELDOUT / f"{n}.txt").read_text(encoding="utf-8").strip()
             for n in ("led", "room_cooler", "dc_motor_pwm")}
    history: list[tuple[str, str]] = []
    for i, (q, card_name) in enumerate(zip(TORTURE, ROUTE), 1):
        parts = [f"System: {INSTRUCTION}\n\n"]
        for u, a in history[-4:]:
            parts.append(f"User: {u}\nAssistant: {a}\n")
        cur = f"Reference note:\n{cards[card_name]}\n\n{q}" if card_name else q
        parts.append(f"User: {cur}\nAssistant:")
        prompt = "".join(parts)
        raw, reason = greedy_decode_stop(model, tok, prompt, max_new=96)
        reply = raw.strip()
        print(f"T{i} you> {q}")
        print(f"[CARD: {card_name or 'NONE'}] [stop={reason}]")
        print(reply)
        print(flush=True)
        history.append((q, reply))


def main() -> None:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    t_start = time.time()

    tok = AutoTokenizer.from_pretrained(REPO, trust_remote_code=True, local_files_only=True)
    assert tok.eos_token_id == EOS_ID and tok.pad_token_id == PAD_ID
    schedule, val_ctx, val_chat, dolly_eval = build_datasets(tok)

    print(f"\nLoading {REPO} in FP32 master weights...", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        REPO, trust_remote_code=True, local_files_only=True, dtype=torch.float32
    ).cuda()
    model_cls = type(model)
    model.tie_weights()

    # Check exact parameter count and deduped FP32 optimizer group
    seen: set[int] = set()
    trainable = []
    for p in model.parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        p.requires_grad = True
        trainable.append(p)
    n_train = sum(p.numel() for p in trainable)
    assert n_train == 49_814_726, f"Expected 49,814,726 params, got {n_train:,}"
    print(f"Model ready: trainable={n_train:,} ({len(trainable)} tensors, FP32 master)", flush=True)

    run_pretrain_assertions(model, val_ctx[0], val_ctx[1])

    opt = torch.optim.AdamW(trainable, lr=LR, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    assert all(p.dtype == torch.float32 for g in opt.param_groups for p in g["params"]), "Non-FP32 param in opt!"
    print(f"Optimizer assert PASS: all {len(trainable)} param tensors are torch.float32.", flush=True)

    def run_micro(mb: list[dict], total_tok: int) -> float:
        x, attn, b_idx, t_idx, tgt = collate_batch(mb)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = model.model(x, attention_mask=attn, use_cache=False)
            if isinstance(h, tuple):
                h = h[0]
            logits = F.linear(h[b_idx, t_idx], model.lm_head.weight).float()
        loss = F.cross_entropy(logits, tgt, reduction="sum", label_smoothing=0.0) / total_tok
        loss.backward()
        return loss.item()

    # Smoke step on worst-case buckets to verify peak VRAM < 3.5 GB
    torch.cuda.reset_peak_memory_stats()
    model.train()
    opt.zero_grad(set_to_none=True)
    run_micro([{"input_ids": [100] * 383 + [EOS_ID], "target_pos": list(range(191, 383))} for _ in range(4)], 4 * 192)
    opt.step()
    opt.zero_grad(set_to_none=True)
    smoke_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
    smoke_resv = torch.cuda.max_memory_reserved() / (1024 ** 3)
    print(f"Smoke step (4x384 worst-case): alloc={smoke_alloc:.3f} GB, resv={smoke_resv:.3f} GB (cap < 3.500 GB)", flush=True)
    assert smoke_alloc < 3.5, f"VRAM exceeded 3.5 GB: {smoke_alloc:.3f} GB"

    # Reload pristine base weights so Step 0 is truly untrained
    del model, opt, trainable
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(
        REPO, trust_remote_code=True, local_files_only=True, dtype=torch.float32
    ).cuda()
    model.tie_weights()
    seen.clear()
    trainable = []
    for p in model.parameters():
        if p.data_ptr() in seen:
            continue
        seen.add(p.data_ptr())
        p.requires_grad = True
        trainable.append(p)
    opt = torch.optim.AdamW(trainable, lr=LR, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    assert all(p.dtype == torch.float32 for g in opt.param_groups for p in g["params"])

    # Step 0 unsmoothed eval
    eval_rows = []
    vc0 = evaluate_ce(model, val_ctx)
    vh0 = evaluate_ce(model, val_chat)
    sc0 = vc0 + 0.5 * vh0
    best_score, best_step = sc0, 0
    eval_rows.append((0, vc0, vh0, sc0, 0.0))
    print(f"\n[EVAL step=  0] val_ctx={vc0:.5f} | val_chat={vh0:.5f} | score(ctx+0.5*chat)={sc0:.5f}", flush=True)
    save_ckpt(model, {"step": 0, "sel_score": sc0, "val_ctx": vc0, "val_chat": vh0})

    # 600-step SFT loop
    torch.cuda.reset_peak_memory_stats()
    t_loop = time.time()
    win_nll = 0.0
    win_tok = 0

    for step in range(1, TOTAL_STEPS + 1):
        model.train()
        cur_lr = lr_at_step(step)
        for g in opt.param_groups:
            g["lr"] = cur_lr
        opt.zero_grad(set_to_none=True)

        step_items = schedule[(step - 1) * EFF_BATCH : step * EFF_BATCH]
        total_tok = sum(len(e["target_pos"]) for e in step_items)
        step_loss = 0.0
        for mb in pack_microbatches(step_items):
            step_loss += run_micro(mb, total_tok)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        win_nll += step_loss * total_tok
        win_tok += total_tok

        if step == 10:
            sps = (time.time() - t_loop) / 10.0
            print(
                f"  step= 10/{TOTAL_STEPS} | {sps:.2f}s/step (ETA ~{sps*(TOTAL_STEPS-10)/60:.1f} min) | "
                f"lr={cur_lr:.2e} | tr_ce={step_loss:.4f} | "
                f"alloc={torch.cuda.max_memory_allocated()/1024**3:.3f} GB, resv={torch.cuda.max_memory_reserved()/1024**3:.3f} GB",
                flush=True,
            )
        elif step % 75 == 0 and step % EVAL_EVERY != 0:
            sps = (time.time() - t_loop) / step
            print(
                f"  step={step:3d}/{TOTAL_STEPS} | {sps:.2f}s/step | lr={cur_lr:.2e} | "
                f"tr_ce={win_nll/win_tok:.4f} | elapsed={time.time()-t_start:.0f}s",
                flush=True,
            )

        if step % EVAL_EVERY == 0:
            tr_ce = win_nll / win_tok
            win_nll = 0.0
            win_tok = 0
            vc = evaluate_ce(model, val_ctx)
            vh = evaluate_ce(model, val_chat)
            sc = vc + 0.5 * vh
            saved = sc < best_score
            print(
                f"[EVAL step={step:3d}] val_ctx={vc:.5f} | val_chat={vh:.5f} | score={sc:.5f} | "
                f"tr_ce={tr_ce:.4f} | lr={cur_lr:.2e} | {'NEW BEST!' if saved else f'keep step {best_step}'} | elapsed={time.time()-t_start:.0f}s",
                flush=True,
            )
            eval_rows.append((step, vc, vh, sc, tr_ce))
            if saved:
                best_score, best_step = sc, step
                save_ckpt(model, {
                    "step": step, "sel_score": sc, "val_ctx": vc, "val_chat": vh,
                    "peak_alloc_gb": torch.cuda.max_memory_allocated() / (1024 ** 3),
                })

    peak_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
    peak_resv = torch.cuda.max_memory_reserved() / (1024 ** 3)
    print("\n============================================================")
    print("STEP 0..600 VALIDATION TABLE (unsmoothed, label_smoothing=0.0)")
    print("============================================================")
    print(f"{'Step':>4s} | {'val_ctx':>9s} | {'val_chat':>9s} | {'score':>9s} | {'tr_ce':>8s} | Best")
    for st, vc, vh, sc, tc in eval_rows:
        mark = "<- BEST" if st == best_step else ""
        print(f"{st:4d} | {vc:9.5f} | {vh:9.5f} | {sc:9.5f} | {tc:8.4f} | {mark}")
    print(f"Peak VRAM: alloc={peak_alloc:.3f} GB, resv={peak_resv:.3f} GB (smoke={smoke_alloc:.3f} GB, cap < 3.500 GB)")
    print(f"Best saved checkpoint: step={best_step}, score={best_score:.5f}, total_time={time.time()-t_start:.1f}s", flush=True)

    del model, opt, trainable
    torch.cuda.empty_cache()

    run_verbatim_eval(model_cls, tok, dolly_eval)


if __name__ == "__main__":
    main()
