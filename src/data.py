import os
from pathlib import Path

import nibabel as nib
import numpy as np
import torch
from tokenizers.implementations import SentencePieceBPETokenizer
from torch.utils.data import Dataset


TOKENIZER_DIR = Path(
    os.environ.get("READCT_TOKENIZER_DIR", Path(__file__).resolve().parents[1] / "tokenizer")
)

vocab_path = TOKENIZER_DIR / "rad_bpe-vocab.json"
merges_path = TOKENIZER_DIR / "rad_bpe-merges.txt"
if not vocab_path.is_file() or not merges_path.is_file():
    raise FileNotFoundError(
        f"ReadCT tokenizer files not found in {TOKENIZER_DIR}. "
        "Place the original vocab and merges there or set READCT_TOKENIZER_DIR."
    )

tok = SentencePieceBPETokenizer(vocab=str(vocab_path), merges=str(merges_path))
tok.add_special_tokens(["<sos>", "<eos>", "<pad>", "<unk>"])

PAD_ID = tok.token_to_id("<pad>")
SOS_ID = tok.token_to_id("<sos>")
EOS_ID = tok.token_to_id("<eos>")
VOCAB_SIZE = tok.get_vocab_size()


class CTDataset(Dataset):
    def __init__(
        self,
        dataframe,
        train_root,
        valid_root,
        max_seq_len=300,
        depth_fixed=256,
        height_fixed=512,
        width_fixed=512,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.train_root = train_root
        self.valid_root = valid_root
        self.max_seq_len = max_seq_len
        self.depth_fixed = depth_fixed
        self.height_fixed = height_fixed
        self.width_fixed = width_fixed

    def __len__(self):
        return len(self.df)

    def encode_text(self, text):
        token_ids = tok.encode(str(text)).ids[: self.max_seq_len - 2]
        ids = [SOS_ID] + token_ids + [EOS_ID]
        if len(ids) < self.max_seq_len:
            ids += [PAD_ID] * (self.max_seq_len - len(ids))
        return torch.tensor(ids, dtype=torch.long)

    def pad_or_crop_slices(self, volume_np):
        depth, height, width = volume_np.shape
        df, hf, wf = self.depth_fixed, self.height_fixed, self.width_fixed

        if depth > df:
            start = (depth - df) // 2
            volume_np = volume_np[start : start + df]
        elif depth < df:
            before = (df - depth) // 2
            after = df - depth - before
            volume_np = np.pad(
                volume_np, ((before, after), (0, 0), (0, 0)), mode="constant"
            )

        if height > hf:
            start = (height - hf) // 2
            volume_np = volume_np[:, start : start + hf]
        elif height < hf:
            before = (hf - height) // 2
            after = hf - height - before
            volume_np = np.pad(
                volume_np, ((0, 0), (before, after), (0, 0)), mode="constant"
            )

        if width > wf:
            start = (width - wf) // 2
            volume_np = volume_np[:, :, start : start + wf]
        elif width < wf:
            before = (wf - width) // 2
            after = wf - width - before
            volume_np = np.pad(
                volume_np, ((0, 0), (0, 0), (before, after)), mode="constant"
            )

        return volume_np

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        volume_name = row["VolumeName"]
        case_id = row["CaseID"]
        subfolder = "_".join(volume_name.split("_")[:3])

        root = self.train_root if volume_name.startswith("train_") else self.valid_root
        path = os.path.join(root, case_id, subfolder, volume_name)
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing CT volume: {path}")

        volume_np = nib.load(path).get_fdata().astype(np.float32)
        volume_np = self.pad_or_crop_slices(volume_np)
        volume = torch.tensor(volume_np.copy()[None])
        findings = self.encode_text(row["Findings_EN"])
        return volume, findings


def collate_fn(batch):
    volumes = torch.stack([volume for volume, _ in batch], dim=0)
    findings = torch.stack([target for _, target in batch], dim=0)
    return volumes, findings
