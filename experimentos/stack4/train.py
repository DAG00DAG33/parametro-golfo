#!/usr/bin/env python3
"""Train Stack 4 Scalable Frontier MoE-48 + 4-Stream mHC + 3 Uncharted Moonshots
(Dynamic-K 0..6 Routing · 2:1 Hybrid Gated DeltaNet · Byte/Morphology CharFactor)
under strict 500,000-row Minigolfo rules (<= 2.94e17 FLOPs, exact filas_repetidas).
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

from modeling_stack4 import Stack4Config, Stack4ForCausalLM, count_total_and_active_params
from optim import Stack4Optimizer

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {
    "minigolfo": {"flops": 3.0e17, "max_unique_rows": 500_000, "max_tokens": 1_000_000_000},
    "golfo": {"flops": 1.2e18, "max_unique_rows": 2_000_000, "max_tokens": 4_000_000_000},
}
CTX = 1000
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(max_unique_rows: int) -> np.ndarray:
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


def wsd_lr_scale(frac: float, warmup: float = 0.02, stable_end: float = 0.68, floor: float = 0.005) -> float:
    if frac < warmup:
        return max(1e-3, frac / max(warmup, 1e-6))
    if frac < stable_end:
        return 1.0
    decay_frac = min(1.0, (frac - stable_end) / max(1.0 - stable_end, 1e-6))
    return floor + (1.0 - floor) * math.sqrt(max(0.0, 1.0 - decay_frac))


def save_checkpoint(model: Stack4ForCausalLM, ema_state: dict[str, torch.Tensor] | None, out_dir: Path, tok: PreTrainedTokenizerFast) -> None:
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
    ap.add_argument("--variante", default="stack4-base")
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--microbatch", type=int, default=8)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--pasos", type=int)
    ap.add_argument("--tokens", type=int)
    ap.add_argument("--muon-lr", type=float, default=0.015)
    ap.add_argument("--emb-lr", type=float, default=0.008)
    ap.add_argument("--head-lr", type=float, default=0.0035)
    ap.add_argument("--ema-decay", type=float, default=0.997)
    ap.add_argument("--aux-loss-coef", type=float, default=0.005)
    ap.add_argument("--bias-update-rate", type=float, default=0.003)
    # Moonshot 1-variable switches:
    ap.add_argument("--use-dynk", action="store_true", help="Moonshot A: Strictly Causal Dynamic Top-K (0..6) MoE-48")
    ap.add_argument("--use-deltanet", action="store_true", help="Moonshot B: 2:1 Hybrid Chunkwise Gated DeltaNet + Full Attn")
    ap.add_argument("--use-charfactor", action="store_true", help="Moonshot C: Native UTF-8 CharCNN residual embed/lm_head")
    ap.add_argument("--use-attnres", action="store_true", help="Moonshot D: Exact Full Attention Residuals (Kimi 2026) replacing mHC")
    ap.add_argument("--use-mhc-attnres", action="store_true", help="Moonshot E: 4-stream Birkhoff mHC + zero-init Full Attention Residuals")
    ap.add_argument("--no-compile", action="store_true")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    out: Path = args.salida
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.semilla)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tok_json = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_json),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    )

    cfg = Stack4Config(
        vocab_size=16384,
        hidden_size=512,
        num_hidden_layers=18,
        num_attention_heads=8,
        num_key_value_heads=2,
        num_experts=48,
        num_experts_per_tok=3,
        expert_intermediate_size=384,
        shared_intermediate_size=768,
        max_position_embeddings=CTX,
        logit_softcap=30.0,
        canon_kernel=6,
        value_embed_dim=64,
        value_embed_pairs=3,
        engram_layers=[0, 6, 12],
        engram_p1=65521,
        engram_p2=65519,
        engram_embed_dim=32,
        copy_dim=64,
        mhc_streams=4,
        mhc_sinkhorn_iters=4,
        lex_dropout=0.10,
        resid_dropout=0.03,
        use_dynk=args.use_dynk,
        dynk_max_k=6,
        use_deltanet=args.use_deltanet,
        deltanet_heads=6,
        deltanet_head_dim=64,
        deltanet_chunk_size=64,
        use_charfactor=args.use_charfactor,
        char_max_bytes=16,
        char_embed_dim=64,
        use_attnres=args.use_attnres,
        use_mhc_attnres=args.use_mhc_attnres,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=True,
    )

    model = Stack4ForCausalLM(cfg).to(device)
    if args.use_charfactor:
        model.load_vocab_bytes(tok_json)

    total_params, active_params = count_total_and_active_params(model)
    stage_cfg = STAGES[args.etapa]
    stage_flops = stage_cfg["flops"]
    max_unique_rows = stage_cfg["max_unique_rows"]

    if args.tokens is not None:
        schedule_tokens = args.tokens
    elif args.pasos is not None:
        schedule_tokens = args.pasos * args.batch * CTX
    else:
        # Leave 2.5% headroom (97.5% of 3e17) for dynk empirical mean_k fluctuation & conservative safety
        target_frac = 0.970 if args.use_dynk else 0.978
        max_tok = int((stage_flops * target_frac) // (6.0 * active_params))
        schedule_tokens = min(stage_cfg["max_tokens"], (max_tok // 1_000_000) * 1_000_000)

    flops_est = round(6.0 * active_params * schedule_tokens)
    parcial = flops_est < 0.85 * stage_flops
    total_rows_target = schedule_tokens // CTX
    est_rep_rows = max(0, total_rows_target - max_unique_rows)

    print(
        f"[stack4] variante={args.variante} dynk={args.use_dynk} deltanet={args.use_deltanet} charfactor={args.use_charfactor} "
        f"attnres={args.use_attnres} mhc_attnres={args.use_mhc_attnres} "
        f"total={total_params:,} active={active_params:,} "
        f"tokens={schedule_tokens:,} ({total_rows_target/max_unique_rows:.2f} ep, rep={est_rep_rows:,}) "
        f"flops={flops_est:.4e} ({flops_est/stage_flops*100:.2f}%)",
        flush=True,
    )

    rows = load_rows(max_unique_rows)
    n_unique = len(rows)
    max_rows = total_rows_target

    t_cls = time.time()
    lang_ids = classify_blocks_fast(rows, build_lang_marker_tables(tok))
    counts = np.bincount(lang_ids, minlength=4)
    fracs = counts / max(1, counts.sum())
    print(
        f"[lang] Classified {n_unique:,} unique blocks in {time.time()-t_cls:.1f}s: "
        f"ES={fracs[0]*100:.1f}% CA={fracs[1]*100:.1f}% GL={fracs[2]*100:.1f}% EU={fracs[3]*100:.1f}%",
        flush=True,
    )

    # Eval-aligned language weights (40/20/20/20 vs ~69/11/10/10 train -> wRouter from step 0 + progressive loss ramp)
    lang_target_w = torch.tensor([0.84, 1.35, 1.35, 1.45], device=device, dtype=torch.float32)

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
    print(f"[stack4] total_steps={total_steps} actual_tokens={actual_tokens:,} batch={args.batch} micro={args.microbatch}", flush=True)

    # Per-block compile (fast 15s compile for 18L 4-stream mHC + clean support for dynk & deltanet!)
    if not args.no_compile and torch.cuda.is_available():
        for blk in model.blocks:
            blk.compile()
        if model.char_enc is not None:
            model.char_enc.compile()
        model._three_branch_log_probs = torch.compile(model._three_branch_log_probs)

    opt = Stack4Optimizer(
        model,
        muon_lr=args.muon_lr,
        emb_lr=args.emb_lr,
        head_lr=args.head_lr,
        warmup_steps=max(100, int(0.20 * total_steps)),
    )

    use_ema = args.ema_decay > 0
    ema_state: dict[str, torch.Tensor] | None = (
        {k: (v.detach().float().clone() if v.is_floating_point() else v.detach().clone()) for k, v in model.state_dict().items()} if use_ema else None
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
    k_sum_total = 0.0
    k_steps_total = 0

    for step_idx in range(start_step, total_steps):
        r0, r1 = steps_plan[step_idx]
        tokens_seen_after = r1 * CTX
        frac = tokens_seen_after / actual_tokens
        lr_scale = wsd_lr_scale(frac)

        row_idx = np.arange(r0, r1) % n_unique
        batch_t = torch.from_numpy(rows[row_idx].astype(np.int64))
        n_rows = r1 - r0
        bl = torch.from_numpy(lang_ids[row_idx].astype(np.int64)).to(device)

        # wRouter weights active from step 0; loss weights ramp smoothly 0 -> 1 over first 55%
        wrouter_w = lang_target_w[bl]
        wrouter_w = wrouter_w / wrouter_w.mean().clamp_min(1e-6)
        ramp = min(1.0, frac / 0.55)
        loss_bw = 1.0 + ramp * (lang_target_w[bl] - 1.0)
        loss_bw = loss_bw / loss_bw.mean().clamp_min(1e-6)

        opt.zero_grad()
        step_loss = 0.0
        layer_count_acc: list[torch.Tensor] | None = None
        layer_k_acc: list[float] | None = None
        offset = 0

        for chunk in batch_t.split(args.microbatch):
            csz = len(chunk)
            chunk = chunk.to(device, non_blocking=True)
            x_in, y_tgt = chunk[:, :-1], chunk[:, 1:]
            # Per-token wRouter weights [csz, T]
            tw = wrouter_w[offset : offset + csz].unsqueeze(1).expand(csz, CTX)

            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                log_probs, aux_loss, l_counts, l_ks = model.forward_train(x_in, tok_w=tw)
                tok_loss = F.nll_loss(
                    log_probs.float().reshape(-1, cfg.vocab_size),
                    y_tgt.reshape(-1),
                    reduction="none",
                ).view(csz, -1).mean(dim=-1)
                main_loss = (tok_loss * loss_bw[offset : offset + csz]).mean()
                loss = main_loss + args.aux_loss_coef * aux_loss

            scale = csz / n_rows
            (loss * scale).backward()
            step_loss += tok_loss.detach().mean().item() * scale
            if layer_count_acc is None:
                layer_count_acc = [c.detach().clone() for c in l_counts]
                layer_k_acc = [float(k.item()) * scale for k in l_ks]
            else:
                for li, c in enumerate(l_counts):
                    layer_count_acc[li].add_(c.detach())
                    layer_k_acc[li] += float(l_ks[li].item()) * scale
            offset += csz

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        cur_lr = opt.step(lr_scale, step_idx)

        # wRouter aux-loss-free bias update + DynK threshold PID controller (cleanly outside compile!)
        if layer_count_acc is not None and args.bias_update_rate > 0:
            gamma = args.bias_update_rate * (1.0 - 0.5 * frac)
            with torch.no_grad():
                for li, (blk, cnt) in enumerate(zip(model.blocks, layer_count_acc)):
                    err = cnt.mean() - cnt
                    blk.moe.expert_bias.add_(gamma * err.sign())
                    blk.moe.expert_bias.sub_(blk.moe.expert_bias.mean())
                    blk.moe.expert_bias.clamp_(-2.5, 2.5)
                    if args.use_dynk and layer_k_acc is not None:
                        k_err = layer_k_acc[li] - float(cfg.num_experts_per_tok)
                        # Smoothly damped proportional controller keeping empirical mean_k locked to 3.00!
                        blk.moe.dynk_tau.add_(0.001 * k_err).clamp_(-0.5, 1.5)

        if layer_k_acc is not None:
            step_mean_k = sum(layer_k_acc) / len(layer_k_acc)
            k_sum_total += step_mean_k
            k_steps_total += 1
        else:
            step_mean_k = float(cfg.num_experts_per_tok)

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
            if args.use_dynk:
                line["mean_k"] = round(step_mean_k, 3)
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

    emp_mean_k = (k_sum_total / max(1, k_steps_total)) if args.use_dynk else float(cfg.num_experts_per_tok)
    _, emp_active_params = count_total_and_active_params(model, mean_k_override=emp_mean_k)
    final_flops = round(6.0 * emp_active_params * actual_tokens)
    actual_rows = steps_plan[-1][1]

    summary = {
        "etapa": args.etapa,
        "variante": args.variante,
        "parcial": parcial,
        "semilla": args.semilla,
        "parametros": total_params,
        "parametros_activos": emp_active_params,
        "mean_k_empirico": round(emp_mean_k, 4),
        "tokens": actual_tokens,
        "filas_unicas": min(actual_rows, n_unique),
        "filas_repetidas": max(0, actual_rows - n_unique),
        "flops_6nd": final_flops,
        "gpus": 1,
        "gpu": gpu_name,
        "segundos": round(seconds),
        "horas_gpu": round(seconds / 3600, 3),
        "tokens_por_s": round(actual_tokens / max(1e-6, seconds)),
        "vram_max_gb": vram_gb,
        "use_dynk": args.use_dynk,
        "use_deltanet": args.use_deltanet,
        "use_charfactor": args.use_charfactor,
        "use_attnres": args.use_attnres,
        "use_mhc_attnres": args.use_mhc_attnres,
        "batch": args.batch,
        "dataset": DATASET,
        "revision": REVISION,
        "torch": torch.__version__,
    }
    (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
