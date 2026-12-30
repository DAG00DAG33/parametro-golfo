#!/usr/bin/env python3
"""Train Stack 3 MoE-32 Performing Baseline + 3 Genuinely New 1-Variable Ablations
(mHC · Dual-Timescale Momentum · Multi-Token Prediction) on Parámetro golfo.

All 4 variants automatically compute iso-FLOPs token counts strictly <= 2.95e17 (98.3% of Minigolfo 3e17 budget),
loading the exact ordered prefix of rubenfb23/parametro-golfo-train @ afaac338583a34e7437504a26f2bfb12f7424285.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download
from transformers import PreTrainedTokenizerFast

THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from modeling_stack3 import Stack3Config, Stack3ForCausalLM, count_total_and_active_params
from optim import Stack3Optimizer

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {
    "minigolfo": {"flops": 3.0e17, "max_unique_rows": 500_000, "max_tokens": 1_000_000_000},
    "golfo": {"flops": 1.2e18, "max_unique_rows": 2_000_000, "max_tokens": 4_000_000_000},
}
CTX = 1000
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(max_unique_rows: int) -> np.ndarray:
    """Load strictly the first `max_unique_rows` rows in exact order (Minigolfo rule: <= 500,000 distinct rows!)."""
    n_files = max(1, min(4, math.ceil(max_unique_rows / 500_000)))
    parts = []
    for i in range(n_files):
        path = hf_hub_download(DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION)
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    arr = np.concatenate(parts) if len(parts) > 1 else parts[0]
    return arr[:max_unique_rows]


def build_lang_marker_tables(tok: PreTrainedTokenizerFast) -> np.ndarray:
    scores = np.zeros((tok.vocab_size, 4), dtype=np.float32)
    eu_words = {"eta", "dira", "dute", "izan", "baina", "ere", "ez", "du", "da", "zen", "ziren", "dago", "bait", "gabe", "gure", "bere", "hori", "hau", "hauen", "urte", "euskal", "herri", "batek", "batzuk", "egin", "behar", "ahal", "gero", "arte", "baino", "guzti", "handi", "zela", "dela"}
    ca_words = {"els", "les", "amb", "però", "aquest", "aquesta", "aquests", "aquestes", "també", "com", "més", "dels", "pel", "pels", "cap", "molt", "això", "així", "quan", "només", "entre", "des", "sense", "altres", "catalunya", "català", "generalitat", "barcelona", "són", "està", "va", "van", "hi", "ho", "què", "qui"}
    gl_words = {"dos", "das", "coa", "coas", "cos", "tamén", "non", "unha", "unhas", "pola", "polo", "polos", "polas", "máis", "aos", "ás", "dende", "mentres", "despois", "galicia", "galego", "galega", "xunta", "outra", "outro", "outros", "están", "foron", "foi", "sendo", "tivo", "facer", "algunha", "mesmo", "neste", "nesta"}
    es_words = {"los", "las", "del", "por", "para", "con", "una", "como", "más", "pero", "sus", "este", "esta", "estos", "estas", "también", "entre", "desde", "sobre", "todo", "todos", "porque", "cuando", "donde", "muy", "sin", "hasta", "año", "años", "españa", "gobierno", "ley", "artículo", "son", "está", "fue", "fueron"}

    for piece, tid in tok.get_vocab().items():
        s = piece.replace("Ġ", " ").replace("▁", " ").strip().lower()
        if not s:
            continue
        if "·" in s or "l'" in s or "d'" in s or "n'" in s or "ny" in s:
            scores[tid, 1] += 1.5
        if "nh" in s or ("ñ" not in s and s in gl_words):
            scores[tid, 2] += 1.0
        if s in eu_words or s.endswith(("tzeko", "tzen", "aren", "eko", "rako")):
            scores[tid, 3] += 2.0
        if s in ca_words:
            scores[tid, 1] += 2.0
        if s in gl_words:
            scores[tid, 2] += 2.0
        if s in es_words:
            scores[tid, 0] += 1.0
    return scores


def classify_blocks_fast(rows: np.ndarray, marker_scores: np.ndarray) -> np.ndarray:
    n = len(rows)
    out = np.zeros(n, dtype=np.uint8)
    chunk = 32768
    for i in range(0, n, chunk):
        sub = rows[i : i + chunk, :CTX]
        s = marker_scores[sub].sum(axis=1)
        best = np.where(s.max(axis=1) >= 3.0, s.argmax(axis=1), 0)
        out[i : i + chunk] = best.astype(np.uint8)
    return out


def wsd_lr_scale(frac: float, warmup: float = 0.02, stable_end: float = 0.72, floor: float = 0.01) -> float:
    if frac < warmup:
        return max(1e-3, frac / max(warmup, 1e-6))
    if frac < stable_end:
        return 1.0
    decay_frac = min(1.0, (frac - stable_end) / max(1.0 - stable_end, 1e-6))
    return floor + (1.0 - floor) * math.sqrt(max(0.0, 1.0 - decay_frac))


def save_checkpoint(model: Stack3ForCausalLM, ema_state: dict[str, torch.Tensor] | None, out_dir: Path, tok: PreTrainedTokenizerFast) -> None:
    tmp = out_dir.with_name(f".{out_dir.name}.tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)
    saved_live = None
    if ema_state is not None:
        saved_live = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state, strict=True)
    try:
        model.save_pretrained(tmp, safe_serialization=True)
        tok.save_pretrained(tmp)
    finally:
        if saved_live is not None:
            model.load_state_dict(saved_live, strict=True)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.replace(out_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--variante", default="stack3-moe-base")
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--microbatch", type=int, default=32)
    ap.add_argument("--batch", type=int, default=64, help="Batch size in 1000-token blocks (default 64 for 1.7B tokens)")
    ap.add_argument("--pasos", type=int)
    ap.add_argument("--tokens", type=int, help="Override auto iso-FLOPs token count")
    ap.add_argument("--muon-lr", type=float, default=0.015)
    ap.add_argument("--emb-lr", type=float, default=0.008)
    ap.add_argument("--head-lr", type=float, default=0.004)
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--aux-loss-coef", type=float, default=0.005)
    ap.add_argument("--bias-update-rate", type=float, default=0.002)
    # 3 Controlled 1-variable ablation switches:
    ap.add_argument("--use-mhc", action="store_true", help="Ablation 1: DeepSeek 4-stream Birkhoff mHC residuals")
    ap.add_argument("--use-dualmom", action="store_true", help="Ablation 2: AdEMAMix + Dual-Timescale NorMuon on MoE-32")
    ap.add_argument("--use-mtp", action="store_true", help="Ablation 3: DeepSeek-V3 Sequential MTP (t+2) head")
    ap.add_argument("--mtp-weight", type=float, default=0.25)
    ap.add_argument("--mtp-off-frac", type=float, default=0.75, help="Turn off MTP during final 25% cooldown (saves FLOPs + aligns ck_100!)")
    ap.add_argument("--lang-weight", action="store_true", default=True)
    ap.add_argument("--no-lang-weight", dest="lang_weight", action="store_false")
    ap.add_argument("--no-compile", action="store_true")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    out: Path = args.salida
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.semilla)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = Stack3Config(
        vocab_size=16384,
        hidden_size=512,
        num_hidden_layers=12,
        num_attention_heads=8,
        num_key_value_heads=4,
        num_experts=16,
        num_experts_per_tok=2,
        expert_intermediate_size=768,
        shared_intermediate_size=960,
        max_position_embeddings=CTX,
        logit_softcap=30.0,
        value_embed_dim=64,
        value_embed_pairs=3,
        smear_gate_dim=16,
        bigram_p1=65521,
        bigram_p2=65519,
        bigram_embed_dim=32,
        copy_dim=64,
        use_mhc=args.use_mhc,
        mhc_streams=4,
        mhc_sinkhorn_iters=6,
        use_mtp=args.use_mtp,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=True,
    )

    model = Stack3ForCausalLM(cfg).to(device)
    total_params, active_params, mtp_flops_params = count_total_and_active_params(model)
    eff_train_params = active_params + (args.mtp_off_frac * mtp_flops_params if args.use_mtp else 0.0)

    stage_cfg = STAGES[args.etapa]
    stage_flops = stage_cfg["flops"]
    max_unique_rows = stage_cfg["max_unique_rows"]
    if args.tokens is not None:
        schedule_tokens = args.tokens
    elif args.pasos is not None:
        schedule_tokens = args.pasos * args.batch * CTX
    else:
        # Auto-compute exact iso-FLOPs tokens staying safely <= 98.0% of 3e17 budget (and <= 2.00 exact epochs)
        max_tok = int((stage_flops * 0.98) // (6.0 * eff_train_params))
        schedule_tokens = min(stage_cfg["max_tokens"], (max_tok // 1_000_000) * 1_000_000)

    flops_total = round(6.0 * eff_train_params * schedule_tokens)
    parcial = flops_total < 0.85 * stage_flops
    total_rows_target = schedule_tokens // CTX
    est_rep_rows = max(0, total_rows_target - max_unique_rows)

    print(
        f"[stack3] variante={args.variante} mhc={args.use_mhc} dualmom={args.use_dualmom} mtp={args.use_mtp} "
        f"total={total_params:,} active={active_params:,} eff_train={eff_train_params:,.0f} "
        f"tokens={schedule_tokens:,} ({total_rows_target/max_unique_rows:.2f} ep, rep={est_rep_rows:,}) "
        f"flops={flops_total:.4e} ({flops_total/stage_flops*100:.2f}%)",
        flush=True,
    )

    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    )

    # Strict Minigolfo data rule: load ONLY first `max_unique_rows` rows in exact order, wrap without shuffling if D > 500M
    rows = load_rows(max_unique_rows)
    n_unique = len(rows)
    max_rows = total_rows_target
    schedule_tokens = max_rows * CTX

    lang_ids: np.ndarray | None = None
    lang_target_w = torch.tensor([0.84, 1.35, 1.35, 1.45], device=device, dtype=torch.float32)
    if args.lang_weight:
        t_cls = time.time()
        lang_ids = classify_blocks_fast(rows, build_lang_marker_tables(tok))
        counts = np.bincount(lang_ids, minlength=4)
        fracs = counts / max(1, counts.sum())
        print(
            f"[lang] Classified {len(lang_ids):,} blocks in {time.time()-t_cls:.1f}s: "
            f"ES={fracs[0]*100:.1f}% CA={fracs[1]*100:.1f}% GL={fracs[2]*100:.1f}% EU={fracs[3]*100:.1f}%",
            flush=True,
        )

    steps_plan: list[tuple[int, int]] = []
    pos = 0
    while pos < max_rows:
        bsz = min(args.batch, max_rows - pos)
        if bsz < min(args.batch, args.microbatch) and steps_plan:
            break
        steps_plan.append((pos, pos + bsz))
        pos += bsz

    total_steps = len(steps_plan)
    actual_tokens = steps_plan[-1][1] * CTX
    print(f"[stack3] total_steps={total_steps} actual_tokens={actual_tokens:,} batch={args.batch} micro={args.microbatch}", flush=True)

    if args.no_compile or not torch.cuda.is_available():
        forward_fn = model.forward_train
    elif args.use_mhc or args.use_mtp:
        # Per-block compile: compiles in ~14s (avoids unrolling 24 Sinkhorn loops or 75% MTP recompile!)
        for blk in model.blocks:
            blk.compile()
        if model.mtp_head is not None:
            model.mtp_head.compile()
        model._three_branch_log_probs = torch.compile(model._three_branch_log_probs)
        forward_fn = model.forward_train
    else:
        forward_fn = torch.compile(model.forward_train)
    opt = Stack3Optimizer(
        model,
        muon_lr=args.muon_lr,
        emb_lr=args.emb_lr,
        head_lr=args.head_lr,
        use_dualmom=args.use_dualmom,
        warmup_steps=max(100, int(0.20 * total_steps)),
    )

    use_ema = args.ema_decay > 0
    ema_state: dict[str, torch.Tensor] | None = (
        {k: v.detach().float().clone() for k, v in model.state_dict().items()} if use_ema else None
    )

    resume_path = out / "resume.pt"
    start_step, elapsed_prev = 0, 0.0
    if resume_path.is_file():
        st = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        if ema_state is not None and st.get("ema") is not None:
            for k, v in st["ema"].items():
                ema_state[k].copy_(v.to(device))
        start_step = int(st["step"])
        elapsed_prev = float(st.get("elapsed", 0.0))
        print(f"[resume] Resumed from step {start_step}/{total_steps} ({elapsed_prev:.1f}s prior)", flush=True)

    ck_targets = [(round(f * 100), int(round(actual_tokens * f))) for f in CHECKPOINTS]
    already_seen = steps_plan[start_step - 1][1] * CTX if start_step > 0 else 0
    next_ck_idx = sum(1 for _, tok_t in ck_targets if already_seen >= tok_t)

    log_f = open(out / "log.jsonl", "a", encoding="utf-8")
    t0 = mark = time.time()
    loss_acc = 0.0
    tok_window = 0
    steps_window = 0

    for step_idx in range(start_step, total_steps):
        r0, r1 = steps_plan[step_idx]
        tokens_seen_after = r1 * CTX
        frac = tokens_seen_after / actual_tokens
        lr_scale = wsd_lr_scale(frac)
        mtp_active = args.use_mtp and (frac < args.mtp_off_frac)
        mtp_lam = args.mtp_weight * max(0.0, 1.0 - max(0.0, (frac - 0.55) / max(1e-6, args.mtp_off_frac - 0.55))) if mtp_active else 0.0

        # Deterministic in-order wrap-around over rows[:n_unique] (zero shuffling!)
        row_idx = np.arange(r0, r1) % n_unique
        batch_t = torch.from_numpy(rows[row_idx].astype(np.int64))
        n_rows = r1 - r0
        if lang_ids is not None:
            ramp = min(1.0, frac / 0.55)
            bl = torch.from_numpy(lang_ids[row_idx].astype(np.int64)).to(device)
            bw = 1.0 + ramp * (lang_target_w[bl] - 1.0)
            bw = bw / bw.mean().clamp_min(1e-6)
        else:
            bw = None

        opt.zero_grad()
        step_loss = 0.0
        layer_count_acc: list[torch.Tensor] | None = None
        offset = 0

        for chunk in batch_t.split(args.microbatch):
            csz = len(chunk)
            chunk = chunk.to(device, non_blocking=True)
            x_in, y_tgt = chunk[:, :-1], chunk[:, 1:]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                log_probs, aux_loss, l_counts, mtp_logits = forward_fn(x_in, y_tgt if mtp_active else None)
                tok_loss = F.nll_loss(
                    log_probs.float().reshape(-1, cfg.vocab_size),
                    y_tgt.reshape(-1),
                    reduction="none",
                ).view(csz, -1).mean(dim=-1)
                main_loss = (tok_loss * bw[offset : offset + csz]).mean() if bw is not None else tok_loss.mean()
                loss = main_loss + args.aux_loss_coef * aux_loss

                if mtp_logits is not None and mtp_lam > 0.0:
                    # Strictly intra-doc t+2 target: ignore positions where y_tgt[:, :-1] == <eos>
                    y2 = y_tgt[:, 1:]
                    y2_masked = torch.where(y_tgt[:, :-1].eq(cfg.eos_token_id), torch.full_like(y2, -100), y2)
                    mtp_loss = F.cross_entropy(mtp_logits.reshape(-1, cfg.vocab_size), y2_masked.reshape(-1), ignore_index=-100)
                    loss = loss + mtp_lam * mtp_loss

            scale = csz / n_rows
            (loss * scale).backward()
            step_loss += tok_loss.detach().mean().item() * scale
            if layer_count_acc is None:
                layer_count_acc = [c.detach().clone() for c in l_counts]
            else:
                for li, c in enumerate(l_counts):
                    layer_count_acc[li].add_(c.detach())
            offset += csz

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        cur_lr = opt.step(lr_scale, step_idx)

        # DeepSeek Aux-Loss-Free Expert Bias Balancing (cleanly outside forward/compile!)
        if layer_count_acc is not None and args.bias_update_rate > 0:
            gamma = args.bias_update_rate * (1.0 - 0.5 * frac)
            with torch.no_grad():
                for blk, cnt in zip(model.blocks, layer_count_acc):
                    err = cnt.mean() - cnt
                    blk.moe.expert_bias.add_(gamma * err.sign())
                    blk.moe.expert_bias.clamp_(-2.0, 2.0)

        if ema_state is not None:
            alpha = max(1.0 / (step_idx + 1), 1.0 - args.ema_decay)
            with torch.no_grad():
                ema_list, cur_list = [], []
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_list.append(ema_state[k])
                        cur_list.append(v.detach().float())
                    else:
                        ema_state[k].copy_(v)
                if ema_list:
                    torch._foreach_lerp_(ema_list, cur_list, alpha)

        done = step_idx + 1
        loss_acc += step_loss
        tok_window += n_rows * CTX
        steps_window += 1

        if done % 25 == 0 or done == total_steps:
            mean_loss = loss_acc / steps_window
            if not math.isfinite(mean_loss):
                raise RuntimeError(f"Non-finite loss at step {done}")
            dt = max(1e-6, time.time() - mark)
            line = {
                "paso": done,
                "tokens": tokens_seen_after,
                "perdida": round(mean_loss, 4),
                "lr": round(cur_lr, 6),
                "tokens_por_s": round(tok_window / dt),
            }
            print(json.dumps(line), file=log_f, flush=True)
            print(line, flush=True)
            loss_acc, tok_window, steps_window, mark = 0.0, 0, 0, time.time()

        while next_ck_idx < len(ck_targets) and (tokens_seen_after >= ck_targets[next_ck_idx][1] or done == total_steps):
            pct, _ = ck_targets[next_ck_idx]
            ck_name = f"ck_{pct:03d}"
            save_checkpoint(model, ema_state, out / ck_name, tok)
            tmp_res = out / "resume.tmp.pt"
            torch.save(
                {
                    "step": done,
                    "elapsed": elapsed_prev + (time.time() - t0),
                    "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "ema": {k: v.detach().cpu() for k, v in ema_state.items()} if ema_state is not None else None,
                    "opt": opt.state_dict(),
                },
                tmp_res,
            )
            tmp_res.replace(resume_path)
            print(f"[checkpoint] saved {ck_name} + resume.pt @ {tokens_seen_after:,} tokens", flush=True)
            next_ck_idx += 1

    log_f.close()
    seconds = elapsed_prev + (time.time() - t0)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    vram_gb = round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else 0.0
    final_flops = round(6.0 * eff_train_params * actual_tokens)
    actual_rows = steps_plan[-1][1]
    filas_unicas = min(actual_rows, n_unique)
    filas_repetidas = max(0, actual_rows - n_unique)
    summary = {
        "etapa": args.etapa,
        "variante": args.variante,
        "parcial": parcial,
        "semilla": args.semilla,
        "parametros": total_params,
        "parametros_activos": active_params,
        "tokens": actual_tokens,
        "filas_unicas": filas_unicas,
        "filas_repetidas": filas_repetidas,
        "flops_6nd": final_flops,
        "gpus": 1,
        "gpu": gpu_name,
        "segundos": round(seconds),
        "horas_gpu": round(seconds / 3600, 3),
        "tokens_por_s": round(actual_tokens / max(1e-6, seconds)),
        "vram_max_gb": vram_gb,
        "use_mhc": args.use_mhc,
        "use_dualmom": args.use_dualmom,
        "use_mtp": args.use_mtp,
        "batch": args.batch,
        "dataset": DATASET,
        "revision": REVISION,
        "torch": torch.__version__,
    }
    (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
