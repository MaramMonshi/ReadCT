import argparse
import glob
import os
import random
import re
import time

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from kornia.augmentation._3d import RandomAffine3D
from nltk.translate.bleu_score import SmoothingFunction, corpus_bleu
from nltk.translate.meteor_score import meteor_score
from peft import LoraConfig, get_peft_model
from rouge_score import rouge_scorer
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.data import CTDataset, EOS_ID, PAD_ID, SOS_ID, VOCAB_SIZE, collate_fn, tok
from src.model import ReadCT
from src.split import split_by_case


# LoRA configuration
peft_config = LoraConfig(
    r=8,
    lora_alpha=16,
    target_modules=[
        "fc_enc",
        "proj_vis",
        "pixel_conn.proj",
        "cln_scale",
        "cln_shift",
        "slice_tr.encoder.layers.0.self_attn.out_proj",
        "slice_tr.encoder.layers.0.linear1",
        "slice_tr.encoder.layers.0.linear2",
        "fc_out",
    ],
    bias="none",
)

def decode(seq_ids):
    """Convert token-ID list back to string, trimming special tokens."""
    seq = [i for i in seq_ids if i not in (PAD_ID, SOS_ID)]
    if EOS_ID in seq:
        seq = seq[: seq.index(EOS_ID)]
    return tok.decode(seq)

# Training and validation
def main():
    p = argparse.ArgumentParser(description="Train ReadCT")
    p.add_argument('--train-csv',    type=str,   required=True,
                   help="Path to CT-RATE train_sub.csv")
    p.add_argument('--valid-csv',    type=str,   required=True,
                   help="Path to CT-RATE valid_sub.csv")
    p.add_argument('--train-root',   type=str,   required=True,
                   help="Base directory for train volumes")
    p.add_argument('--valid-root',   type=str,   required=True,
                   help="Base directory for validation volumes")
    p.add_argument('--batch-size',   type=int,   default=16)
    p.add_argument('--epochs',       type=int,   default=4)
    p.add_argument('--lr',           type=float, default=1e-4)
    p.add_argument('--embed-size',   type=int,   default=256)
    p.add_argument('--hidden-size',  type=int,   default=512)
    p.add_argument('--max-seq-len',  type=int,   default=300)
    p.add_argument('--depth',        type=int,   default=256)
    p.add_argument('--height',       type=int,   default=512)
    p.add_argument('--width',        type=int,   default=512)
    p.add_argument('--seed',         type=int,   default=42)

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

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Device:", device)

    try:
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
        augment_gpu = torch.nn.Sequential(
            RandomAffine3D(
                degrees=(0.0, 0.0, 7.0),
                translate=(0.0, 0.02, 0.02),
                scale=(0.98, 1.02),
                p=0.7,

            ),
        ).to(device)

    train_df, val_df, test_df = split_by_case(
        args.train_csv, args.valid_csv, train_frac=0.90, seed=args.seed
    )
    print(f"Split train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

    train_ds = CTDataset(
        train_df,
        train_root   = args.train_root,
        valid_root   = args.valid_root,
        max_seq_len  = args.max_seq_len,
        depth_fixed  = args.depth,
        height_fixed = args.height,
        width_fixed  = args.width,
    )
    val_ds = CTDataset(
        val_df,
        train_root   = args.train_root,
        valid_root   = args.valid_root,
        max_seq_len  = args.max_seq_len,
        depth_fixed  = args.depth,
        height_fixed = args.height,
        width_fixed  = args.width,
    )

    mp_ctx = torch.multiprocessing.get_context("spawn")
    common_kwargs = dict(
        collate_fn             = collate_fn,
        pin_memory             = False,
        prefetch_factor        = 2,
        persistent_workers     = True,
        multiprocessing_context= mp_ctx,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size   = args.batch_size,
        shuffle      = True,
        num_workers  = 4,
        **common_kwargs
    )

    val_loader = DataLoader(
        val_ds,
        batch_size   = args.batch_size,
        shuffle      = False,
        num_workers  = 2,
        **common_kwargs
    )

    base_model = ReadCT(
        vocab_size=VOCAB_SIZE,
        embed_size=args.embed_size,
        hidden_size=args.hidden_size,
        max_seq_len=args.max_seq_len,
    ).to(device)

    model = get_peft_model(base_model, peft_config).to(device)

    for p in model.get_base_model().lstm.parameters():
        p.requires_grad = True
    for p in model.get_base_model().embedding.parameters():
        p.requires_grad = True

    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
    )

    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID, label_smoothing=0.05)

    scaler = GradScaler()
    best_path = args.ckpt_path
    resume_path = None

    if args.resume and args.auto_resume_latest:
        os.makedirs(args.ckpt_dir, exist_ok=True)
        pattern = os.path.join(args.ckpt_dir, "ckpt_e*.pt")
        candidates = sorted(glob.glob(pattern))
        if candidates:
            resume_path = candidates[-1]
            print(f"Resuming from latest epoch checkpoint: {resume_path}")
        else:
            resume_path = args.ckpt_path
    else:
        resume_path = args.ckpt_path if args.resume else None

    start_epoch = 0
    best_bleu4  = 0.0

    if args.resume and resume_path and os.path.isfile(resume_path):
        print(f"Resuming from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)

        model.load_state_dict(ckpt["model_state_dict"], strict=True)

        if 'optimizer_state_dict' in ckpt:
            try:
                optimizer.load_state_dict(ckpt['optimizer_state_dict'])

                for g in optimizer.param_groups:
                    g['lr'] = args.lr
            except Exception as e:
                print("optimizer state load failed (continuing fresh optimizer):", e)
        if 'scaler_state_dict' in ckpt:
            try:
                scaler.load_state_dict(ckpt['scaler_state_dict'])
            except Exception as e:
                print("scaler state load failed (continuing fresh scaler):", e)

        start_epoch = int(ckpt.get('epoch', 0))
        best_bleu4  = float(ckpt.get('best_bleu4', 0.0))

        if os.path.isfile(best_path):
            try:
                best_ckpt = torch.load(best_path, map_location='cpu')
                best_bleu4 = max(best_bleu4, float(best_ckpt.get('best_bleu4', 0.0)))
            except Exception as e:
                print("could not read best checkpoint to reconcile BLEU-4:", e)

        print(f"Resume ready start_epoch={start_epoch}, best_bleu4={best_bleu4:.4f}")

    else:
        if args.resume:
            print("--resume was set but no valid resume file found. Starting fresh.")
        else:
            print("Starting fresh (no resume).")

    os.makedirs(args.ckpt_dir, exist_ok=True)

    TOTAL_EPOCHS = args.epochs
    if args.epochs_per_run is not None:
        TOTAL_EPOCHS = start_epoch + args.epochs_per_run
        print(f"Using epochs-per-run = {args.epochs_per_run}, so training will stop at epoch {TOTAL_EPOCHS}")

    for epoch in range(start_epoch + 1, TOTAL_EPOCHS + 1):
        epoch_start = time.time()
        model.train()
        total_loss = 0.0

        for volumes, captions in tqdm(train_loader, desc=f"Train Epoch {epoch}"):
            volumes, captions = volumes.to(device), captions.to(device)

            with autocast(device_type="cuda", dtype=torch.float16):
                volumes = augment_gpu(volumes)

            optimizer.zero_grad()
            with autocast(device_type='cuda'):
                caps_in  = captions[:, :-1]
                caps_out = captions[:,  1:]
                logits   = model(volumes, captions=caps_in)
                loss     = criterion(logits.reshape(-1, VOCAB_SIZE), caps_out.reshape(-1))

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            scaler.step(optimizer)
            scaler.update()

            total_loss += float(loss.detach().cpu())

        avg = total_loss / len(train_loader)
        print(f"Epoch {epoch}: Avg Loss = {avg:.4f}")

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

        print(f"Validation: Collected {len(preds)} preds & {len(refs)} refs")

        def normalize(s: str) -> str:
            s = s.lower().strip()
            s = re.sub(r"\s+", " ", s)
            return s

        preds_norm = [normalize(p) for p in preds]
        refs_norm  = [normalize(r) for r in refs]

        preds_tok = [p.split() for p in preds_norm]
        refs_tok  = [[r.split()] for r in refs_norm]

        smooth = SmoothingFunction().method1

        bleu1 = corpus_bleu(refs_tok, preds_tok, weights=(1.0, 0.0, 0.0, 0.0), smoothing_function=smooth)
        bleu2 = corpus_bleu(refs_tok, preds_tok, weights=(0.5, 0.5, 0.0, 0.0), smoothing_function=smooth)
        bleu3 = corpus_bleu(refs_tok, preds_tok, weights=(1/3, 1/3, 1/3, 0.0), smoothing_function=smooth)
        bleu4 = corpus_bleu(refs_tok, preds_tok, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smooth)

        meteor_avg = sum(
            meteor_score([r.split()], p.split()) for p, r in zip(preds_norm, refs_norm)
        ) / max(1, len(preds_norm))

        rouge = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
        rL_vals = []
        for pred, ref in zip(preds_norm, refs_norm):
            sc = rouge.score(ref, pred)
            rL_vals.append(sc["rougeL"].fmeasure)
        rougeL_f = sum(rL_vals) / max(1, len(rL_vals))

        epoch_end   = time.time()
        epoch_time  = epoch_end - epoch_start

        df = pd.DataFrame([{
            "Epoch":        epoch,
            "Runtime (s)":  f"{epoch_time:.1f}",
            "Avg Loss":     f"{avg:.4f}",
            "BLEU-1":       f"{bleu1:.4f}",
            "BLEU-2":       f"{bleu2:.4f}",
            "BLEU-3":       f"{bleu3:.4f}",
            "BLEU-4":       f"{bleu4:.4f}",
            "METEOR":       f"{meteor_avg:.4f}",
            "ROUGE-L":      f"{rougeL_f:.4f}",
        }])
        print(df.to_string(index=False))

        if bleu4 > best_bleu4:
            best_bleu4 = bleu4
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scaler_state_dict': scaler.state_dict(),
                'epoch': epoch,
                'best_bleu4': best_bleu4,
            }, best_path)
            print(f"New best checkpoint at epoch {epoch} (BLEU-4 = {bleu4:.4f}) {best_path}")

        short_name = os.path.join(args.ckpt_dir, f"ckpt_e{epoch:02d}.pt")
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'scaler_state_dict': scaler.state_dict(),
            'epoch': epoch,
            'best_bleu4': best_bleu4,
        }, short_name)
        print(f"Saved epoch checkpoint: {short_name}")

if __name__ == "__main__":
    main()

