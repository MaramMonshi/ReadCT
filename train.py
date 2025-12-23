# src/train.py

import os
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import time
import random
import argparse
from kornia.augmentation._3d import RandomAffine3D

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from torch.amp import autocast, GradScaler
from tqdm.auto import tqdm


import re
from nltk.translate.bleu_score import corpus_bleu, SmoothingFunction

from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer

from transformers import logging as tr_logging
from bert_score import BERTScorer

from peft import LoraConfig, get_peft_model

from src.split import split_by_case
from src.data import (
    CTDataset,
    collate_fn,
    PAD_ID,
    SOS_ID,
    EOS_ID,
    tok,
    VOCAB_SIZE,
)
from src.model import ReadCT

import glob  # ← added for auto-resume latest helper

# ─── 1. Hyperparameters & PEFT Config ─────────────────────────────────────────────
MAX_SEQ_LEN   = 300 #to improve result
BATCH_SIZE    = 8      
NUM_EPOCHS    = 10
LEARNING_RATE = 1e-4

D_FIXED       = 256
H_FIXED       = 512
W_FIXED       = 512

EMBED_SIZE    = 256
HIDDEN_SIZE   = 512


# ← NEW: configure & inject LoRA adapters
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "fc_enc",                             # encoder→fc_enc
        "proj_vis",                           # decoder→proj_vis
        "pixel_conn.proj",                    # PixelShuffleConnector.proj
        "cln_scale",                          # layer norm scale
        "cln_shift",                          # layer norm shift
        "slice_tr.encoder.layers.0.self_attn.out_proj",  # self‐attention output
        "slice_tr.encoder.layers.0.linear1",  # FFN first linear
        "slice_tr.encoder.layers.0.linear2",  # FFN second linear
        "fc_out",                             # final output projection
    ],
    bias="none",
)
# ────────────────────────────────────────────────────────────────────────────────

# ────────────────────────────────────────────────────────────────────────────────

def decode(seq_ids):
    """Convert token-ID list back to string, trimming special tokens."""
    seq = [i for i in seq_ids if i not in (PAD_ID, SOS_ID)]
    if EOS_ID in seq:
        seq = seq[: seq.index(EOS_ID)]
    return tok.decode(seq)


def main():
    p = argparse.ArgumentParser(description="Train ReadCT")
    p.add_argument('--train-csv',    type=str,   required=True,
                   help="Path to train_reports_sample.csv")
    p.add_argument('--valid-csv',    type=str,   required=True,
                   help="Path to validation_reports_sample.csv")
    p.add_argument('--train-root',   type=str,   required=True,
                   help="Base directory for train volumes")
    p.add_argument('--valid-root',   type=str,   required=True,
                   help="Base directory for validation volumes")
    p.add_argument('--batch-size',   type=int,   default=16)
    p.add_argument('--epochs',       type=int,   default=1)
    p.add_argument('--lr',           type=float, default=1e-4)#5e-5 or 3e-5
    p.add_argument('--embed-size',   type=int,   default=256)
    p.add_argument('--hidden-size',  type=int,   default=512)
    p.add_argument('--max-seq-len',  type=int,   default=300)
    p.add_argument('--depth',        type=int,   default=256)
    p.add_argument('--height',       type=int,   default=512)
    p.add_argument('--width',        type=int,   default=512)
    p.add_argument('--num-workers',  type=int,   default=4)
    p.add_argument('--lora-r',       type=int,   default=8)
    p.add_argument('--lora-alpha',   type=int,   default=16)
    p.add_argument('--lora-dropout', type=float, default=0.1)
    p.add_argument('--label-smoothing', type=float, default=0.05)
    p.add_argument('--seed',         type=int,   default=42)

    # ─── Resume / Checkpointing options ────────────────────────────────────────────
    p.add_argument('--resume', action='store_true',
                   help="Resume training from checkpoint if found")
    p.add_argument('--ckpt-path', type=str, default='best_checkpoint.pt',
                   help="Path to checkpoint to load/save the current best")
    p.add_argument('--ckpt-dir', type=str, default='checkpoints',
                   help="Directory to store all per-epoch checkpoints (e.g., ckpt_e01.pt)")
    p.add_argument('--epochs-per-run', type=int, default=None,
                   help="If set, run only this many epochs beyond the last checkpoint")
    p.add_argument('--auto-resume-latest', action='store_true',
                   help="If set with --resume, automatically pick the newest ckpt_e*.pt in --ckpt-dir")

    args = p.parse_args()

    # ─── Reproducibility ─────────────────────────────────────────────────────────────
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # ─── Device ──────────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    
    # ─── Define GPU-Based Augmentation (Kornia) ─────────────────────────────
    # For report generation, flips can invert “left/right” or “apical/basal” semantics and hurt learning. Prefer mild in-plane rotations and (optionally) tiny translations or scale.
    
    try:
        # Kornia ≤ 0.7.x commonly uses `scales` + `resample`
        augment_gpu = torch.nn.Sequential(
            RandomAffine3D(
                degrees=(0.0, 0.0, 7.0),
                translate=(0.0, 0.02, 0.02),
                scales=(0.98, 1.02),
                resample="bilinear",
                p=0.7,
            ),
        ).to(device)
    except TypeError:
        # Some builds use `scale` (singular) and no `resample`
        augment_gpu = torch.nn.Sequential(
            RandomAffine3D(
                degrees=(0.0, 0.0, 7.0),
                translate=(0.0, 0.02, 0.02),
                scale=(0.98, 1.02),
                p=0.7,
            ),
        ).to(device)

    # ─── 1. Patient-wise split (CaseID): Train/Val from train_sub, Test from valid_sub ───
    train_df, val_df, test_df = split_by_case(
        args.train_csv, args.valid_csv, train_frac=0.90, seed=args.seed
    )
    print(f"Split → train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")



    # ─── 3. Datasets & Loaders ──────────────────────────────────────────────────────
    # Instantiate your datasets
    train_ds = CTDataset(
        train_df,
        train_root   = args.train_root,
        valid_root   = args.valid_root,
        max_seq_len  = args.max_seq_len,
        depth_fixed  = args.depth,
        height_fixed = args.height,
        width_fixed  = args.width,
        augment      = False, #avoid double augmentation
    ) 
    val_ds = CTDataset(
        val_df,
        train_root   = args.train_root,
        valid_root   = args.valid_root,
        max_seq_len  = args.max_seq_len,
        depth_fixed  = args.depth,
        height_fixed = args.height,
        width_fixed  = args.width,
        augment      = False,
    )

    # Use spawn context + persistent workers for speed
    mp_ctx = torch.multiprocessing.get_context("spawn")
    common_kwargs = dict(
        collate_fn             = collate_fn,
        pin_memory             = False,
        prefetch_factor        = 2,
        persistent_workers     = True,
        multiprocessing_context= mp_ctx,
    )

    # Training loader
    train_loader = DataLoader(
        train_ds,
        batch_size   = args.batch_size,
        shuffle      = True,
        num_workers  = 4,
        **common_kwargs
    )

    # Validation loader (fewer workers is often enough)
    val_loader = DataLoader(
        val_ds,
        batch_size   = args.batch_size,
        shuffle      = False,
        num_workers  = 2,
        **common_kwargs
    )

    # ─── 4. Model + LoRA ────────────────────────────────────────────────────────────
    base_model = ReadCT(
        vocab_size=VOCAB_SIZE,
        embed_size=args.embed_size,
        hidden_size=args.hidden_size,
        max_seq_len=args.max_seq_len,
    ).to(device)

    # Use the global peft_config (with target_modules) defined at top
    model = get_peft_model(base_model, peft_config).to(device)
    
        # Unfreeze key parts explicitly
    for p in model.get_base_model().lstm.parameters():
        p.requires_grad = True
    for p in model.get_base_model().embedding.parameters():
        p.requires_grad = True

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.05)
    # If outputs remain too short, try 0.02 → 0.00 for the next run.

    # ─── 5. Mixed Precision & Metrics ───────────────────────────────────────────────
    scaler = GradScaler()
    tr_logging.set_verbosity_error()        
    best_bleu4 = 0.0

    # ─── 5a. Auto-pick latest epoch checkpoint if requested ─────────────────────────
    best_path = args.ckpt_path  # <- fixed destination for BEST model (do not mutate)
    resume_path = None          # <- may point to latest epoch ckpt for resuming
    
    if args.resume and args.auto_resume_latest:
        os.makedirs(args.ckpt_dir, exist_ok=True)
        pattern = os.path.join(args.ckpt_dir, "ckpt_e*.pt")
        candidates = sorted(glob.glob(pattern))
        if candidates:
            resume_path = candidates[-1]
            print(f"🧭 --auto-resume-latest: found latest epoch ckpt → {resume_path}")
        else:
            print(f"🧭 --auto-resume-latest: no ckpt_e*.pt found in {args.ckpt_dir}; will try explicit --ckpt-path for resume if present")
    else:
        # If user supplied --resume without --auto-resume-latest, try args.ckpt_path for resume
        resume_path = args.ckpt_path if args.resume else None


    # ─── 5b. RESUME LOGIC (new) ──────────────────────────────────────────────────────
    start_epoch = 0
    best_bleu4  = 0.0

    # 1) Prefer resuming from resume_path if set and exists
    if args.resume and resume_path and os.path.isfile(resume_path):
        print(f"🔄 Resuming from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)

        missing, unexpected = model.load_state_dict(ckpt['model_state_dict'], strict=False)
        if missing or unexpected:
            print("⚠️ load_state_dict warnings:",
                  f"\n  missing keys: {len(missing)}",
                  f"\n  unexpected keys: {len(unexpected)}")

        if 'optimizer_state_dict' in ckpt:
            try:
                optimizer.load_state_dict(ckpt['optimizer_state_dict'])
                # 🔁 Force the learning rate to the current args.lr
                for g in optimizer.param_groups:
                    g['lr'] = args.lr
            except Exception as e:
                print("⚠️ optimizer state load failed (continuing fresh optimizer):", e)
        if 'scaler_state_dict' in ckpt:
            try:
                scaler.load_state_dict(ckpt['scaler_state_dict'])
            except Exception as e:
                print("⚠️ scaler state load failed (continuing fresh scaler):", e)

        start_epoch = int(ckpt.get('epoch', 0))
        best_bleu4  = float(ckpt.get('best_bleu4', 0.0))

        # 2) If a separate best model exists, reconcile its BLEU with the resumed one
        if os.path.isfile(best_path):
            try:
                best_ckpt = torch.load(best_path, map_location='cpu')
                best_bleu4 = max(best_bleu4, float(best_ckpt.get('best_bleu4', 0.0)))
            except Exception as e:
                print("⚠️ could not read best checkpoint to reconcile BLEU-4:", e)

        print(f"✅ Resume ready → start_epoch={start_epoch}, best_bleu4={best_bleu4:.4f}")

    else:
        if args.resume:
            print("➡️  --resume was set but no valid resume file found. Starting fresh.")
        else:
            print("➡️  Starting fresh (no resume).")


    # Ensure checkpoint directory exists
    os.makedirs(args.ckpt_dir, exist_ok=True)

    # ─── Determine stopping epoch (unchanged logic) ─────────────────────────────
    TOTAL_EPOCHS = args.epochs
    if args.epochs_per_run is not None:
        TOTAL_EPOCHS = start_epoch + args.epochs_per_run
        print(f"➡️  Using epochs-per-run = {args.epochs_per_run}, so training will stop at epoch {TOTAL_EPOCHS}")


    # ─── 6. Training Loop ────────────────────────────────────────────────────────────
    for epoch in range(start_epoch + 1, TOTAL_EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        total_loss = 0.0

        for volumes, captions in tqdm(train_loader, desc=f"Train Epoch {epoch}"):
            volumes, captions = volumes.to(device), captions.to(device)
                
            # 🔁 Kornia augmentation in mixed precision
            with autocast(device_type="cuda", dtype=torch.float16):
                volumes = augment_gpu(volumes)

            optimizer.zero_grad()
            with autocast(device_type='cuda'):
                # after (proper next-token prediction):
                caps_in  = captions[:, :-1]   # drop last token (EOS/PAD) from inputs
                caps_out = captions[:,  1:]   # gold next tokens
                logits   = model(volumes, captions=caps_in)
                loss     = criterion(logits.reshape(-1, VOCAB_SIZE), caps_out.reshape(-1))
                # logits = model(volumes, captions=captions)  # (B, T, V)
                # loss   = criterion(
                #     logits.reshape(-1, VOCAB_SIZE),
                #     captions.reshape(-1)
                # )

            scaler.scale(loss).backward()
            
                        # ↓↓↓ unscale then clip ↓↓↓
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            # ↑↑↑ unscale then clip ↑↑↑
    
            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.detach().cpu())

        avg = total_loss / len(train_loader)
        print(f"→ Epoch {epoch}: Avg Loss = {avg:.4f}")

        # ─── Validation (every epoch) ───────────────────────────────────────────────
        model.eval()
        preds, refs = [], []
        with torch.no_grad():
            for vols, caps in val_loader:
                vols = vols.to(device, non_blocking=True)
                out_ids = model(vols).cpu().numpy()
                cap_np  = caps.cpu().numpy()
                for p_seq, r_seq in zip(out_ids, cap_np):
                    preds.append(decode(p_seq.tolist()))
                    refs.append(decode(r_seq.tolist()))

        print(f"→ Validation: Collected {len(preds)} preds & {len(refs)} refs")


        # — Compute standardized metrics (corpus-level BLEU + normalized METEOR/ROUGE) —

        def normalize(s: str) -> str:
            s = s.lower().strip()
            s = re.sub(r"\s+", " ", s)
            return s

        preds_norm = [normalize(p) for p in preds]
        refs_norm  = [normalize(r) for r in refs]

        # Tokenize
        preds_tok = [p.split() for p in preds_norm]
        refs_tok  = [[r.split()] for r in refs_norm]   # list of list-of-refs per hyp

        smooth = SmoothingFunction().method1

        # Corpus BLEU-n
        bleu1 = corpus_bleu(refs_tok, preds_tok, weights=(1.0, 0.0, 0.0, 0.0), smoothing_function=smooth)
        bleu2 = corpus_bleu(refs_tok, preds_tok, weights=(0.5, 0.5, 0.0, 0.0), smoothing_function=smooth)
        bleu3 = corpus_bleu(refs_tok, preds_tok, weights=(1/3, 1/3, 1/3, 0.0), smoothing_function=smooth)
        bleu4 = corpus_bleu(refs_tok, preds_tok, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

        # METEOR (mean over sentences, on normalized strings)
        meteor_avg = sum(
            meteor_score([r.split()], p.split()) for p, r in zip(preds_norm, refs_norm)
        ) / max(1, len(preds_norm))

        # ROUGE-L (F1) on normalized strings
        rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rL_vals = []
        for pred, ref in zip(preds_norm, refs_norm):
            sc = rouge.score(ref, pred)
            rL_vals.append(sc["rougeL"].fmeasure)
        rougeL_f = sum(rL_vals) / max(1, len(rL_vals))

        epoch_end   = time.time()
        epoch_time  = epoch_end - epoch_start

        # — Build & print table for this epoch —
        df = pd.DataFrame([{
            "Epoch":        epoch,
            "Runtime (s)":  f"{epoch_time:.1f}",
            "Avg Loss":     f"{avg:.4f}",
            "BLEU-1":       f"{bleu1:.4f}",
            "BLEU-2":       f"{bleu2:.4f}",
            "BLEU-3":       f"{bleu3:.4f}",
            "BLEU-4":       f"{bleu4:.4f}",  # corpus-level BLEU-4 (primary)
            "METEOR":       f"{meteor_avg:.4f}",
            "ROUGE-L":      f"{rougeL_f:.4f}",
        }])
        print(df.to_string(index=False))


        # ... after computing metrics and printing df ...

        # — Save/update best by BLEU-4 —
        is_new_best = False
        if bleu4 > best_bleu4:
            best_bleu4 = bleu4
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'epoch': epoch,
                'best_bleu4': best_bleu4,
            }, best_path)
            is_new_best = True
            print(f"✅ New best checkpoint at epoch {epoch} (BLEU-4 = {bleu4:.4f}) → {best_path}")

        # — Always save a per-epoch checkpoint with the *current* best_bleu4 —
        short_name = os.path.join(args.ckpt_dir, f"ckpt_e{epoch:02d}.pt")
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'epoch': epoch,
            'best_bleu4': best_bleu4,  # <- up-to-date value
        }, short_name)
        print(f"💾 Saved epoch checkpoint: {short_name}")


if __name__ == "__main__":
    main()


# first
# python -m src.train \
#   --train-csv /home/jupyter/dataset/ctrate/radiology_text_reports/train_sub.csv \
#   --valid-csv /home/jupyter/dataset/ctrate/radiology_text_reports/valid_sub.csv \
#   --train-root /home/jupyter/dataset/ctrate/train_fixed \
#   --valid-root /home/jupyter/dataset/ctrate/valid_fixed \
#   --batch-size 16 \
#   --max-seq-len 300 \
#   --epochs-per-run 1 \
#   --ckpt-dir /home/jupyter/ReadCT/checkpoints \
#   --lr 1e-4 \
#   --label-smoothing 0.05


# all others
# python -m src.train \
#   --train-csv /home/jupyter/dataset/ctrate/radiology_text_reports/train_sub.csv \
#   --valid-csv /home/jupyter/dataset/ctrate/radiology_text_reports/valid_sub.csv \
#   --train-root /home/jupyter/dataset/ctrate/train_fixed \
#   --valid-root /home/jupyter/dataset/ctrate/valid_fixed \
#   --batch-size 16 \
#   --max-seq-len 300 \
#   --epochs-per-run 1 \
#   --resume \
#   --auto-resume-latest \
#   --ckpt-dir /home/jupyter/ReadCT/checkpoints \
#   --lr 1e-4 \
#   --label-smoothing 0.05



#   --auto-resume-latest \
