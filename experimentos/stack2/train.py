#!/usr/bin/env python3
"""Train Stack 2 (Performing Dense Baseline vs +AdEMAMix Dual-Timescale Momentum) on Parámetro golfo.

Attributions:
  - Architecture builds on open ideas from modded-nanogpt and Parámetro golfo PRs:
    Tramontana (#81) & Pícaro (#82) by @ArthurOstapenko, Cauce Léxico (#48) by @EduardGilM,
    NorMuon V4 (#67) by @maarcoscuesta18, and Brétema (#75–#77) by @rubenfb23.
  - Controlled A/B variable: --use-ademamix swaps AdamW -> AdEMAMix (Pagliardini et al., ICLR 2025)
    on embeddings, Value Embeddings, Dual Coprime Bigrams, Copy/Suffix head, and scalars.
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

from modeling_stack2 import Stack2Config, Stack2ForCausalLM, count_params
from optim import Stack2Optimizer

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
STAGES = {
    "minigolfo": {"tokens": 500_000_000, "flops": 3.0e17},
    "golfo": {"tokens": 2_000_000_000, "flops": 1.2e18},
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


def build_lang_marker_tables(tok: PreTrainedTokenizerFast) -> np.ndarray:
    """Map every vocab token ID -> [es, ca, gl, eu] indicator score using high-precision
    characteristic lexical markers from the official 16k vocabulary (zero exam contact)."""
    scores = np.zeros((tok.vocab_size, 4), dtype=np.float32)
    # High-precision language-specific words/subwords (lowercased stripped of leading space marker)
    eu_words = {"eta", "dira", "dute", "izan", "baina", "ere", "ez", "du", "da", "zen", "ziren", "dago", "bait", "gabe", "gure", "bere", "hori", "hau", "hauen", "urte", "euskal", "herri", "batek", "batzuk", "egin", "behar", "ahal", "gero", "arte", "baino", "guzti", "handi", "zela", "dela"}
    ca_words = {"els", "les", "amb", "però", "aquest", "aquesta", "aquests", "aquestes", "també", "com", "més", "dels", "pel", "pels", "cap", "molt", "això", "així", "quan", "només", "entre", "des", "sense", "altres", "catalunya", "català", "generalitat", "barcelona", "són", "està", "va", "van", "hi", "ho", "què", "qui"}
    gl_words = {"dos", "das", "coa", "coas", "cos", "tamén", "non", "unha", "unhas", "pola", "polo", "polos", "polas", "máis", "aos", "ás", "dende", "mentres", "despois", "galicia", "galego", "galega", "xunta", "outra", "outro", "outros", "están", "foron", "foi", "sendo", "tivo", "facer", "algunha", "mesmo", "neste", "nesta"}
    es_words = {"los", "las", "del", "por", "para", "con", "una", "como", "más", "pero", "sus", "este", "esta", "estos", "estas", "también", "entre", "desde", "sobre", "todo", "todos", "porque", "cuando", "donde", "muy", "sin", "hasta", "año", "años", "españa", "gobierno", "ley", "artículo", "son", "está", "fue", "fueron"}

    vocab = tok.get_vocab()
    for piece, tid in vocab.items():
        s = piece.replace("Ġ", " ").replace("▁", " ").strip().lower()
        if not s:
            continue
        if "·" in s or "l'" in s or "d'" in s or "n'" in s or "ny" in s:
            scores[tid, 1] += 1.5
        if "nh" in s or "ñ" not in s and s in gl_words:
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
    """Classify each 1000-token training block into 0=ES, 1=CA, 2=GL, 3=EU in ~2s."""
    n = len(rows)
    out = np.zeros(n, dtype=np.uint8)
    chunk = 16384
    for i in range(0, n, chunk):
        sub = rows[i : i + chunk, :CTX]
        # Sum marker scores across tokens in each block -> [chunk, 4]
        s = marker_scores[sub].sum(axis=1)
        # Require non-trivial signal for minority langs; fallback ES (0)
        best = s.argmax(axis=1)
        best_val = s.max(axis=1)
        best = np.where(best_val >= 3.0, best, 0)
        out[i : i + chunk] = best.astype(np.uint8)
    return out


def wsd_lr_scale(frac: float, warmup: float = 0.02, stable_end: float = 0.70, floor: float = 0.02) -> float:
    if frac < warmup:
        return max(1e-3, frac / max(warmup, 1e-6))
    if frac < stable_end:
        return 1.0
    decay_frac = min(1.0, (frac - stable_end) / max(1.0 - stable_end, 1e-6))
    return floor + (1.0 - floor) * math.sqrt(max(0.0, 1.0 - decay_frac))


def save_checkpoint(
    model: Stack2ForCausalLM,
    ema_state: dict[str, torch.Tensor] | None,
    out_dir: Path,
    tok: PreTrainedTokenizerFast,
) -> None:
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
    ap.add_argument("--variante", default="stack2-base")
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--salida", type=Path, required=True)
    ap.add_argument("--microbatch", type=int, default=16)
    ap.add_argument("--batch", type=int, default=32, help="Batch size in 1000-token blocks (default 32)")
    ap.add_argument("--pasos", type=int)
    ap.add_argument("--tokens", type=int)
    ap.add_argument("--muon-lr", type=float, default=0.015)
    ap.add_argument("--emb-lr", type=float, default=0.006)
    ap.add_argument("--head-lr", type=float, default=0.003)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    # Controlled A/B switch: AdEMAMix (Dual-Timescale Momentum)
    ap.add_argument("--use-ademamix", action="store_true", help="Swap AdamW -> AdEMAMix (Dual-Timescale Momentum) on non-Muon params")
    ap.add_argument("--ademamix-alpha", type=float, default=5.0)
    ap.add_argument("--ademamix-beta3", type=float, default=0.999)
    # Gentle progressive language loss weighting (inspired by Pícaro #82)
    ap.add_argument("--lang-weight", action="store_true", default=True)
    ap.add_argument("--no-lang-weight", dest="lang_weight", action="store_false")
    ap.add_argument("--lang-ramp-frac", type=float, default=0.55)
    ap.add_argument("--no-compile", action="store_true")
    return ap.parse_args(argv)


def main() -> None:
    args = parse_args()
    out: Path = args.salida
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(args.semilla)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cfg = Stack2Config(
        vocab_size=16384,
        hidden_size=640,
        num_hidden_layers=16,
        num_attention_heads=10,
        num_key_value_heads=5,
        intermediate_size=2912,
        max_position_embeddings=CTX,
        logit_softcap=30.0,
        value_embed_dim=64,
        value_embed_pairs=3,
        smear_gate_dim=16,
        bigram_p1=65521,
        bigram_p2=65519,
        bigram_embed_dim=32,
        copy_dim=64,
        bos_token_id=0,
        eos_token_id=1,
        tie_word_embeddings=True,
    )

    model = Stack2ForCausalLM(cfg).to(device)
    params = count_params(model)
    stage_tokens = STAGES[args.etapa]["tokens"]
    stage_flops = STAGES[args.etapa]["flops"]
    schedule_tokens = args.tokens if args.tokens is not None else stage_tokens
    if args.pasos is not None:
        schedule_tokens = args.pasos * args.batch * CTX
    flops_6nd = 6 * params * schedule_tokens
    parcial = flops_6nd < 0.85 * stage_flops

    print(
        f"[stack2] variante={args.variante} use_ademamix={args.use_ademamix} lang_weight={args.lang_weight} "
        f"params={params:,} tokens={schedule_tokens:,} flops_6nd={flops_6nd:.4e} ({flops_6nd/stage_flops*100:.2f}%)",
        flush=True,
    )

    tok_path = ROOT / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    tok = PreTrainedTokenizerFast(
        tokenizer_file=str(tok_path),
        bos_token="<bos>",
        eos_token="<eos>",
        clean_up_tokenization_spaces=False,
    )

    rows = load_rows(schedule_tokens)
    max_rows = min(len(rows), schedule_tokens // CTX)
    rows = rows[:max_rows]
    schedule_tokens = max_rows * CTX

    # Precompute lightweight per-block language tags on training stream (exact sequential order preserved!)
    lang_ids: np.ndarray | None = None
    # Gentle bounded target weights (ES=0.84, CA=1.35, GL=1.35, EU=1.45 -> ~1.73x max/min ratio)
    lang_target_w = torch.tensor([0.84, 1.35, 1.35, 1.45], device=device, dtype=torch.float32)
    if args.lang_weight:
        t_cls = time.time()
        markers = build_lang_marker_tables(tok)
        lang_ids = classify_blocks_fast(rows, markers)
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
    print(f"[stack2] total_steps={total_steps} actual_tokens={actual_tokens:,} batch={args.batch} micro={args.microbatch}", flush=True)

    forward_model = model if (args.no_compile or not torch.cuda.is_available()) else torch.compile(model)
    opt = Stack2Optimizer(
        model,
        muon_lr=args.muon_lr,
        emb_lr=args.emb_lr,
        head_lr=args.head_lr,
        use_ademamix=args.use_ademamix,
        ademamix_alpha=args.ademamix_alpha,
        ademamix_beta3=args.ademamix_beta3,
        ademamix_warmup_steps=max(100, int(0.25 * total_steps)),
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

        batch_t = torch.from_numpy(rows[r0:r1].astype(np.int64))
        n_rows = r1 - r0

        # Compute progressive gentle per-block weights normalized to mean 1.0 over the full batch
        if lang_ids is not None:
            ramp = min(1.0, frac / max(args.lang_ramp_frac, 1e-6))
            bl = torch.from_numpy(lang_ids[r0:r1].astype(np.int64)).to(device)
            bw = 1.0 + ramp * (lang_target_w[bl] - 1.0)
            bw = bw / bw.mean().clamp_min(1e-6)
        else:
            bw = None

        opt.zero_grad()
        step_loss = 0.0
        offset = 0
        for chunk in batch_t.split(args.microbatch):
            csz = len(chunk)
            chunk = chunk.to(device, non_blocking=True)
            x_in, y_tgt = chunk[:, :-1], chunk[:, 1:]
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                out_lm = forward_model(x_in)
                # out_lm.logits are exact log-probabilities from the 3-branch head
                tok_loss = F.nll_loss(
                    out_lm.logits.float().reshape(-1, cfg.vocab_size),
                    y_tgt.reshape(-1),
                    reduction="none",
                ).view(csz, -1).mean(dim=-1)  # [csz]
                if bw is not None:
                    w_chunk = bw[offset : offset + csz]
                    loss = (tok_loss * w_chunk).mean()
                else:
                    loss = tok_loss.mean()
            scale = csz / n_rows
            (loss * scale).backward()
            step_loss += tok_loss.detach().mean().item() * scale
            offset += csz

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        cur_lr = opt.step(lr_scale, step_idx)

        if ema_state is not None:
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
        "use_ademamix": args.use_ademamix,
        "ademamix_alpha": args.ademamix_alpha if args.use_ademamix else 0.0,
        "ademamix_beta3": args.ademamix_beta3 if args.use_ademamix else 0.0,
        "lang_weight": args.lang_weight,
        "batch": args.batch,
        "dataset": DATASET,
        "revision": REVISION,
        "torch": torch.__version__,
    }
    (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
