import torch
import torch.nn as nn

from src.data import EOS_ID, PAD_ID, SOS_ID


class PixelShuffleConnector(nn.Module):
    def __init__(self, embed_dim, downsample_factor=2):
        super().__init__()
        self.ps = nn.PixelShuffle(downsample_factor)
        self.proj = nn.Linear(embed_dim // (downsample_factor**2), embed_dim)

    def forward(self, x):
        batch, channels, *spatial = x.shape
        if len(spatial) == 3:
            x = x.view(batch, channels * spatial[0], spatial[1], spatial[2])
        tokens = self.ps(x).flatten(2).transpose(1, 2)
        return self.proj(tokens)


class SliceTransformer(nn.Module):
    def __init__(self, emb_dim, num_heads=4, num_layers=1):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=emb_dim, nhead=num_heads, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, seq):
        return self.encoder(seq)


class ReadCT(nn.Module):
    def __init__(self, vocab_size, embed_size=256, hidden_size=512, max_seq_len=300):
        super().__init__()
        self.vocab_size = vocab_size
        self.embed_size = embed_size
        self.hidden_size = hidden_size
        self.max_seq_len = max_seq_len

        # 3D CNN encoder
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, 3, stride=2, padding=1),
            nn.BatchNorm3d(16),
            nn.ReLU(inplace=True),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm3d(32),
            nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1, 1, 1)),
        )
        self.fc_enc = nn.Linear(64, hidden_size)

        # Visual conditioning and text decoder
        self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_ID)
        self.proj_vis = nn.Linear(64, embed_size)
        self.pixel_conn = PixelShuffleConnector(embed_size, downsample_factor=2)
        self.layer_norm = nn.LayerNorm(embed_size)
        self.cln_scale = nn.Linear(64, embed_size)
        self.cln_shift = nn.Linear(64, embed_size)
        self.slice_tr = SliceTransformer(emb_dim=embed_size, num_heads=4, num_layers=1)
        self.lstm = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.fc_out = nn.Linear(hidden_size, vocab_size)

    def forward(self, volumes, captions=None):
        batch = volumes.size(0)
        feature = self.encoder(volumes).view(batch, 64)
        h0 = self.fc_enc(feature).unsqueeze(0)
        c0 = torch.zeros_like(h0, device=volumes.device)

        scale = self.cln_scale(feature).unsqueeze(1)
        shift = self.cln_shift(feature).unsqueeze(1)
        visual = self.proj_vis(feature).unsqueeze(-1).unsqueeze(-1)
        visual_token = self.pixel_conn(visual).mean(dim=1, keepdim=True)

        if captions is not None:
            embeddings = self.embedding(captions)
            embeddings = torch.cat([visual_token, embeddings], dim=1)
            embeddings = self.layer_norm(embeddings)
            embeddings = embeddings * (1 + scale) + shift
            embeddings = self.slice_tr(embeddings)
            outputs, _ = self.lstm(embeddings, (h0, c0))
            return self.fc_out(outputs)[:, 1:, :]

        # Greedy decoding
        generated = torch.full((batch, 1), SOS_ID, dtype=torch.long, device=volumes.device)
        histories = [[] for _ in range(batch)]
        predictions = []
        min_len = 12
        block_size = 8

        for step in range(self.max_seq_len):
            embeddings = self.embedding(generated)
            embeddings = torch.cat([visual_token, embeddings], dim=1)
            embeddings = self.layer_norm(embeddings)
            embeddings = embeddings * (1 + scale) + shift
            embeddings = self.slice_tr(embeddings)
            outputs, _ = self.lstm(embeddings, (h0, c0))
            next_token = self.fc_out(outputs[:, -1, :]).argmax(dim=1, keepdim=True)
            predictions.append(next_token)

            for idx in range(batch):
                histories[idx].append(int(next_token[idx, 0].item()))

            if step + 1 >= min_len and (next_token == EOS_ID).all():
                break

            repeated = any(
                len(history) >= 2 * block_size
                and history[-block_size:] == history[-2 * block_size : -block_size]
                for history in histories
            )
            if repeated:
                break

            generated = torch.cat([generated, next_token], dim=1)

        return torch.cat(predictions, dim=1)
