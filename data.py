# src/data.py
# defines CTDataset
# gcsfuse --implicit-dirs ctdataset ~/dataset

import os
import glob
import random
import numpy as np

import nibabel as nib
import torch
from torch.utils.data import Dataset

from tokenizers.implementations import SentencePieceBPETokenizer


# Load the tokenizer from vocab + merges (used during training)
tok = SentencePieceBPETokenizer(
    vocab="/home/jupyter/dataset/ctrate/rad_bpe-vocab.json",
    merges="/home/jupyter/dataset/ctrate/rad_bpe-merges.txt"
)

# Add special tokens (ensure consistency with training)
tok.add_special_tokens(["<sos>", "<eos>", "<pad>", "<unk>"])

# Retrieve special token IDs
PAD_ID = tok.token_to_id("<pad>")
SOS_ID = tok.token_to_id("<sos>")
EOS_ID = tok.token_to_id("<eos>")

VOCAB_SIZE = tok.get_vocab_size()
PAD_ID     = tok.token_to_id("<pad>")

class CTDataset(Dataset):
    def __init__(self, dataframe, train_root, valid_root,
                 max_seq_len=300, depth_fixed=256, height_fixed=512, width_fixed=512,
                 augment=False):  # ← NEW: add augment flag
        self.df = dataframe.reset_index(drop=True)
        self.train_root   = train_root
        self.valid_root   = valid_root
        self.max_seq_len  = max_seq_len
        self.depth_fixed  = depth_fixed
        self.height_fixed = height_fixed
        self.width_fixed  = width_fixed
        self.augment      = augment  # ← NEW

    def __len__(self):
        return len(self.df)

    def encode_text(self, text):
        tokens = tok.encode(str(text)).ids[: self.max_seq_len - 2]
        seq = [SOS_ID] + tokens + [EOS_ID]
        if len(seq) < self.max_seq_len:
            seq += [PAD_ID] * (self.max_seq_len - len(seq))
        return torch.tensor(seq, dtype=torch.long)

    def pad_or_crop_slices(self, volume_np):
        D, H, W = volume_np.shape
        df, hf, wf = self.depth_fixed, self.height_fixed, self.width_fixed

        # Depth
        if D > df:
            start = (D - df) // 2
            volume_np = volume_np[start:start+df]
        elif D < df:
            pad_before = (df - D) // 2
            pad_after  = df - D - pad_before
            volume_np = np.pad(volume_np, ((pad_before, pad_after), (0,0), (0,0)), mode='constant')
        # Height
        if H > hf:
            start_h = (H - hf) // 2
            volume_np = volume_np[:, start_h:start_h+hf]
        elif H < hf:
            pad_hb = (hf - H)//2
            pad_ha = hf - H - pad_hb
            volume_np = np.pad(volume_np, ((0,0),(pad_hb,pad_ha),(0,0)), mode='constant')
        # Width
        Wn = volume_np.shape[2]
        if Wn > wf:
            start_w = (Wn - wf)//2
            volume_np = volume_np[:,:,start_w:start_w+wf]
        elif Wn < wf:
            pad_wb = (wf - Wn)//2
            pad_wa = wf - Wn - pad_wb
            volume_np = np.pad(volume_np, ((0,0),(0,0),(pad_wb,pad_wa)), mode='constant')

        return volume_np

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        volume_name = row["VolumeName"]
        case_id     = row["CaseID"]
        subfolder   = "_".join(volume_name.split("_")[:3])

        root_dir = self.train_root if volume_name.startswith("train_") else self.valid_root
        path = os.path.join(root_dir, case_id, subfolder, volume_name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing file: {path}")

        volume_np = nib.load(path).get_fdata().astype(np.float32)

        # ─── Light 3D augmentation ────────────────────────────────────────────
        if self.augment:
            # random flip along depth axis
            if random.random() < 0.5:
                volume_np = volume_np[::-1, :, :]
            # random 90° rotation in the axial plane
            k = random.randint(0, 3)
            volume_np = np.rot90(volume_np, k, axes=(1, 2))
        # ───────────────────────────────────────────────────────────────────────

        volume_np = self.pad_or_crop_slices(volume_np)
        # ← NEW: ensure no negative strides before converting
        volume_np = volume_np.copy()

        volume_np = volume_np[None]  # (1, D, H, W)
        volume_tensor = torch.tensor(volume_np)

        target_seq = self.encode_text(row["Findings_EN"])
        return volume_tensor, target_seq

# Collate function
def collate_fn(batch):
    volumes = torch.stack([item[0] for item in batch], dim=0)  # (B,1,D,H,W)
    targets = torch.stack([item[1] for item in batch], dim=0)  # (B, L)
    return volumes, targets

