#!/usr/bin/env python3
"""Train Stack 1 (modded-nanogpt core, with optional --bigram-hash) on Parámetro golfo.

Compatible with lab/colab/run_job.py and parametro-golfo's official eval & leaderboard tools:
  - Uses exact dataset rubenfb23/parametro-golfo-train @ revision afaac338583a34e7437504a26f2bfb12f7424285
  - Saves ck_010, ck_025, ck_050, ck_075, ck_100 as self-contained HF models (with official tokenizer)
  - Exports EMA weight average at checkpoints for sharper final BPB
  - Writes log.jsonl and resumen.json matching baseline schema
"""
from __future__ import annotations

import argparse
import json
import math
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

from modeling_stack1 import Stack1Config, Stack1ForCausalLM, count_params
from optim import Stack1Optimizer

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {
    "minigolfo": {"tokens": 500_000_000, "flops": 3.0e17, "ficheros": 1},
    "golfo": {"tokens": 2_000_000_000, "flops": 1.2e18, "ficheros": 4},
}
CTX = 1000
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def load_rows(needed_tokens: int) -> np.ndarray:
    n_files = max(1, min(4, math.ceil(needed_tokens / 500_000_000)))
    parts = []
    for i in range(n_files):
        path = hf_hub_download(DATASET, f"data/train-{i:05d}-of-00004.parquet", repo_type="dataset", revision=REVISION)
        col = pq.read_table(path, columns=["tokens"]).column("tokens").combine_chunks()
        parts.append(col.flatten().to_numpy().reshape(-1, CTX + 1))
    return np.concatenate(parts) if len(parts) > 1 else parts[0]


def wsd_lr_scale(frac: float, warmup: float = 0.02, stable_end: float = 0.70, floor: float = 0.02) -> float:
    """Warmup -> Stable -> Sqrt Cooldown schedule."""
    if frac < warmup:
        return max(1e-3, frac / max(warmup, 1e-6))
    if frac < stable_end:
        return 1.0
    decay_frac = min(1.0, (frac - stable_end) / max(1.0 - stable_end, 1e-6))
    return floor + (1.0 - floor) * math.sqrt(max(0.0, 1.0 - decay_frac))


def save_checkpoint(
    model: Stack1ForCausalLM,
    ema_state: dict[str, torch.Tensor] | None,
    out_dir: Path,
    tok: PreTrainedTokenizerFast,
) -> None:
    tmp = out_dir.with_name(f".{out_dir.name}.tmp")
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True, exist_ok=True)

    # Temporarily swap in EMA weights if enabled, save cleanly via HF save_pretrained, then restore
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
        import shutil
        shutil.rmtree(out_dir)
    tmp.replace(out_dir)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--etapa", choices=list(STAGES), default="minigolfo")
    ap.add_argument("--variante", default="stack1-core")
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--batch", type=int, default=32, help="Initial batch size in 1000-token blocks (default 32)")
    ap.add_argument("--batch-final", type=int, default=64, help="Final batch size after 25%% ramp (set equal to --batch to disable ramp)")
    ap.add_argument("--pasos", type=int, help="Optional fixed step count (overrides --tokens)")
    ap.add_argument("--tokens", type=int, help="Optional total schedule tokens (e.g. 50000000 for a full mini-schedule with cooldown)")
    ap.add_argument("--auto-tokens", action="store_true", help="Auto-compute tokens from stage FLOPs budget (6*N*D <= 99.4% stage FLOPs)")
    ap.add_argument("--hasta-tokens", type=int, help="Stop early at this token count while keeping the FULL stage LR schedule & saving resume.pt (resumable to 500M!)")
    ap.add_argument("--bigram-hash", action="store_true", help="Enable 65536x64 Bigram Hash lexical table (auto-trims MLP to keep iso-FLOPs)")
    ap.add_argument("--d-model", type=int, default=768, help="Hidden size (default 768)")
    ap.add_argument("--layers", type=int, default=12, help="Number of transformer layers (default 12)")
    ap.add_argument("--heads", type=int, default=12, help="Number of attention heads (default 12)")
    ap.add_argument("--mlp", type=int, help="Override MLP width (default: 2880 without bigram-hash, 2656 with bigram-hash at d=768)")
    ap.add_argument("--muon-lr", type=float, default=0.015)
    ap.add_argument("--emb-lr", type=float, default=0.006)
    ap.add_argument("--ema-decay", type=float, default=0.995, help="EMA weight decay (0 to disable)")
    ap.add_argument("--no-compile", action="store_true")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    out: Path = args.salida
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.semilla)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    mlp_width = args.mlp or (2656 if args.bigram_hash else 2880)
    cfg = Stack1Config(
        vocab_size=16384,
        hidden_size=args.d_model,
        num_hidden_layers=args.layers,
        num_attention_heads=args.heads,
        intermediate_size=mlp_width,
        max_position_embeddings=CTX,
        logit_softcap=30.0,
        value_embed_dim=64,
        value_embed_pairs=3,
        smear_gate_dim=16,
        bigram_hash_size=65536 if args.bigram_hash else 0,
        bigram_embed_dim=64 if args.bigram_hash else 0,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=True,
    )

    model = Stack1ForCausalLM(cfg).to(device)
    params = count_params(model)
    stage_tokens = STAGES[args.etapa]["tokens"]
    stage_flops = STAGES[args.etapa]["flops"]
    if args.tokens is not None:
        schedule_tokens = args.tokens
    elif args.auto_tokens:
        # Largest multiple-of-1M tokens staying safely <= 99.4% of stage FLOPs budget
        schedule_tokens = (int((stage_flops * 0.994) // (6 * params)) // 1_000_000) * 1_000_000
    else:
        schedule_tokens = stage_tokens
    if args.pasos is not None:
        schedule_tokens = args.pasos * args.batch * CTX
    stop_tokens = min(schedule_tokens, args.hasta_tokens) if args.hasta_tokens is not None else schedule_tokens
    flops_6nd = 6 * params * stop_tokens
    parcial = (stop_tokens < schedule_tokens) or (flops_6nd < 0.85 * stage_flops)

    print(
        f"[stack1] variante={args.variante} d={args.d_model} L={args.layers} H={args.heads} "
        f"bigram_hash={args.bigram_hash} mlp={mlp_width} params={params:,} "
        f"schedule_tokens={schedule_tokens:,} stop_tokens={stop_tokens:,} flops_6nd={flops_6nd:.4e}",
        flush=True,
    )

    rows = load_rows(schedule_tokens)
    max_rows = min(len(rows), schedule_tokens // CTX)
    schedule_tokens = max_rows * CTX

    # Build FULL schedule step plan (so --hasta-tokens uses the exact same LR & batch ramp as a full run!)
    steps_plan: list[tuple[int, int]] = []
    pos = 0
    ramp_row = max_rows if args.pasos is not None else int(max_rows * 0.25)
    while pos < max_rows:
        bsz = args.batch if pos < ramp_row else args.batch_final
        if pos + bsz > max_rows:
            if max_rows - pos < min(args.batch, args.microbatch):
                break
            bsz = max_rows - pos
        steps_plan.append((pos, pos + bsz))
        pos += bsz

    total_steps = len(steps_plan)
    schedule_actual_tokens = steps_plan[-1][1] * CTX
    stop_step = next((i + 1 for i, (_, r1) in enumerate(steps_plan) if r1 * CTX >= stop_tokens), total_steps)
    actual_tokens = steps_plan[stop_step - 1][1] * CTX
    print(
        f"[stack1] total_schedule_steps={total_steps} running_until_step={stop_step} "
        f"actual_tokens={actual_tokens:,} batch={args.batch}->{args.batch_final}",
        flush=True,
    )

    forward_model = model if (args.no_compile or not torch.cuda.is_available()) else torch.compile(model)
    opt = Stack1Optimizer(
        model,
        muon_lr=args.muon_lr,
        emb_lr=args.emb_lr,
        bigram_lr=args.emb_lr,
        batch_blocks=args.batch,
    )

    # EMA weight shadow copy on GPU (float32)
    use_ema = args.ema_decay > 0
    ema_state: dict[str, torch.Tensor] | None = (
        {k: v.detach().float().clone() for k, v in model.state_dict().items()} if use_ema else None
    )

    tok_path = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    )

    # Optional resume from resume.pt (enables continuing a --hasta-tokens pilot straight to 500M!)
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

    # Map checkpoint cuts based on FULL schedule tokens (so --hasta-tokens 50M saves ck_010!)
    ck_targets = [(round(f * 100), int(round(schedule_actual_tokens * f))) for f in CHECKPOINTS]
    already_seen = steps_plan[start_step - 1][1] * CTX if start_step > 0 else 0
    next_ck_idx = sum(1 for _, tok_t in ck_targets if already_seen >= tok_t)

    log_f = open(out / "log.jsonl", "a", encoding="utf-8")
    t0 = mark = time.time()
    loss_acc = 0.0
    tok_window = 0
    steps_window = 0

    for step_idx in range(start_step, stop_step):
        r0, r1 = steps_plan[step_idx]
        tokens_seen_after = r1 * CTX
        # Token-based fraction ensures WSD cooldown starts at exact 70% of tokens regardless of batch ramp
        frac = tokens_seen_after / schedule_actual_tokens
        lr_scale = wsd_lr_scale(frac)

        batch_np = rows[r0:r1].astype(np.int64)
        batch_t = torch.from_numpy(batch_np)
        opt.zero_grad()

        step_loss = 0.0
        n_rows = r1 - r0
        for chunk in batch_t.split(args.microbatch):
            chunk = chunk.to(device, non_blocking=True)
            x_in, y_tgt = chunk[:, :-1], chunk[:, 1:]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                out_lm = forward_model(x_in)
                loss = F.cross_entropy(out_lm.logits.float().reshape(-1, cfg.vocab_size), y_tgt.reshape(-1))
            weight = len(chunk) / n_rows
            (loss * weight).backward()
            step_loss += loss.detach().item() * weight

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        cur_lr = opt.step(lr_scale, step_idx)

        if ema_state is not None:
            # Effective EMA window ramps smoothly early: new_frac = max(1/(step+1), 1 - ema_decay)
            alpha = max(1.0 / (step_idx + 1), 1.0 - args.ema_decay)
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema_state[k].lerp_(v.detach().float(), alpha)
                    else:
                        ema_state[k].copy_(v)

        done = step_idx + 1
        loss_acc += step_loss
        tok_window += n_rows * CTX
        steps_window += 1

        if done % 25 == 0 or done == stop_step:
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

        # Save checkpoints when crossing 10/25/50/75/100% of schedule_actual_tokens
        while next_ck_idx < len(ck_targets) and (tokens_seen_after >= ck_targets[next_ck_idx][1] or done == total_steps):
            pct, _ = ck_targets[next_ck_idx]
            ck_name = f"ck_{pct:03d}"
            # Always save matched schedule checkpoint (e.g. ck_010 at 50M for --hasta-tokens, or ck_100 for --tokens)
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
    summary = {
        "etapa": args.etapa,
        "variante": args.variante,
        "parcial": parcial,
        "semilla": args.semilla,
        "parametros": params,
        "tokens": actual_tokens,
        "flops_6nd": 6 * params * actual_tokens,
        "gpus": 1,
        "gpu": gpu_name,
        "segundos": round(seconds),
        "horas_gpu": round(seconds / 3600, 3),
        "tokens_por_s": round(actual_tokens / max(1e-6, seconds)),
        "vram_max_gb": vram_gb,
        "hidden_size": args.d_model,
        "num_hidden_layers": args.layers,
        "num_attention_heads": args.heads,
        "bigram_hash": args.bigram_hash,
        "mlp_width": mlp_width,
        "batch_schedule": f"{args.batch}->{args.batch_final}",
        "dataset": DATASET,
        "revision": REVISION,
        "torch": torch.__version__,
    }
    (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
