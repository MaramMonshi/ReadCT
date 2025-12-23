# src/model.py
# defines ReadCT

import torch
import torch.nn as nn
import torch.nn.functional as F



from src.data import PAD_ID, VOCAB_SIZE 
from src.data import SOS_ID, EOS_ID

# === 6. Define the CNN2Text Model with SentencePiece-BPE Support ===
# PixelShuffle connector (for visual-token injection)
class PixelShuffleConnector(nn.Module):
    def __init__(self, embed_dim, downsample_factor=2):
        super(PixelShuffleConnector, self).__init__()
        self.ps   = nn.PixelShuffle(downsample_factor)
        self.proj = nn.Linear(embed_dim // (downsample_factor**2), embed_dim)

    def forward(self, x):
        B, C, *sp = x.shape
        if len(sp) == 3:
            x = x.view(B, C * sp[0], sp[1], sp[2])
        x = self.ps(x)
        tokens = x.flatten(2).transpose(1, 2)
        return self.proj(tokens)

# # Slice-aware transformer module
# class SliceTransformer(nn.Module):
#     def __init__(self, emb_dim, num_heads=4, num_layers=1, max_slices=100):
#         super(SliceTransformer, self).__init__()
#         layer = nn.TransformerEncoderLayer(d_model=emb_dim, nhead=num_heads, batch_first=True)
#         self.encoder    = nn.TransformerEncoder(layer, num_layers=num_layers)
#         self.max_slices = max_slices
#         self.rel_bias   = nn.Parameter(torch.zeros(2 * max_slices + 1))

#     def forward(self, seq):
#         B, T, E = seq.shape
#         idx     = torch.arange(T, device=seq.device)
#         rel     = (idx[None, :] - idx[:, None]) + self.max_slices
#         bias    = self.rel_bias[rel]
#         # Fixed line:
#         out = self.encoder(seq)
#         return out

class SliceTransformer(nn.Module):
    def __init__(self, emb_dim, num_heads=4, num_layers=1):
        super(SliceTransformer, self).__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=emb_dim,
            nhead=num_heads,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, seq):
        # seq: (B, T, E)
        return self.encoder(seq)


# ReadCT architecture
class ReadCT(nn.Module):
    def __init__(self, vocab_size, embed_size=256, hidden_size=512, max_seq_len=300):
        super(ReadCT, self).__init__()
        self.vocab_size  = vocab_size
        self.embed_size  = embed_size
        self.hidden_size = hidden_size
        self.max_seq_len = max_seq_len

        # 3D CNN Encoder
        self.encoder = nn.Sequential(
            nn.Conv3d(1, 16, 3, stride=2, padding=1),
            nn.BatchNorm3d(16), nn.ReLU(inplace=True),
            nn.Conv3d(16, 32, 3, stride=2, padding=1),
            nn.BatchNorm3d(32), nn.ReLU(inplace=True),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            nn.BatchNorm3d(64), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool3d((1,1,1)),
        )

        self.fc_enc     = nn.Linear(64, hidden_size)

        # Decoder components
        self.embedding  = nn.Embedding(vocab_size, embed_size, padding_idx=PAD_ID)
        self.proj_vis   = nn.Linear(64, embed_size)
        self.pixel_conn = PixelShuffleConnector(embed_size, downsample_factor=2)
        self.layer_norm = nn.LayerNorm(embed_size)
        self.cln_scale  = nn.Linear(64, embed_size)
        self.cln_shift  = nn.Linear(64, embed_size)
        self.slice_tr   = SliceTransformer(emb_dim=embed_size, num_heads=4, num_layers=1)

        self.lstm       = nn.LSTM(embed_size, hidden_size, batch_first=True)
        self.fc_out     = nn.Linear(hidden_size, vocab_size)

    def forward(self, volumes, captions=None):
        B = volumes.size(0)
        feat64 = self.encoder(volumes).view(B, 64)
        h0     = self.fc_enc(feat64).unsqueeze(0)
        c0     = torch.zeros_like(h0, device=volumes.device)

        cln_scale = self.cln_scale(feat64).unsqueeze(1)
        cln_shift = self.cln_shift(feat64).unsqueeze(1)

        if captions is not None:
            embeddings = self.embedding(captions)
            vis_feat   = self.proj_vis(feat64)
            vis_map    = vis_feat.unsqueeze(-1).unsqueeze(-1)
            ps_tokens  = self.pixel_conn(vis_map)
            vis_tok    = ps_tokens.mean(dim=1, keepdim=True)
            embeddings = torch.cat([vis_tok, embeddings], dim=1)
            embeddings = self.layer_norm(embeddings)
            embeddings = embeddings * (1 + cln_scale) + cln_shift
            embeddings = self.slice_tr(embeddings)
            outputs, _ = self.lstm(embeddings, (h0, c0))
            logits     = self.fc_out(outputs)
            return logits[:, 1:, :]  # drop vis token

        # else:
#             # ---- Inference (greedy) mirroring training: start with visual token; early-stop on EOS ----
#             # visual token from encoder features
#             vis_feat  = self.proj_vis(feat64)                      # (B, E)
#             vis_map   = vis_feat.unsqueeze(-1).unsqueeze(-1)       # (B, E, 1, 1)
#             ps_tokens = self.pixel_conn(vis_map)                    # (B, Tps, E)
#             vis_tok   = ps_tokens.mean(dim=1, keepdim=True)         # (B, 1, E)

#             # apply the same normalization/conditioning used in training
#             emb = self.layer_norm(vis_tok)                          # (B, 1, E)
#             emb = emb * (1 + cln_scale) + cln_shift                 # (B, 1, E)

#             preds  = []
#             hidden = (h0, c0)                                       # h0 from fc_enc(feat64), c0 zeros

#             min_len = 12  # try 10–20 #new
#             for t in range(self.max_seq_len):
#                 out, hidden = self.lstm(emb, hidden)                # out: (B, 1, H)
#                 logit       = self.fc_out(out.squeeze(1))           # (B, V)
#                 topi        = logit.argmax(dim=1, keepdim=True)     # (B, 1)
#                 preds.append(topi)

#                 # early stop when all predicted EOS
#                 # if (topi == EOS_ID).all():
#                 # allow EOS only after min_len tokens
#                 if (t + 1) >= min_len and (topi == EOS_ID).all(): #new
#                     break

#                 # next-step input = embedding of previously predicted token
#                 emb = self.embedding(topi)                          # (B, 1, E)
#                 emb = self.layer_norm(emb)
#                 emb = emb * (1 + cln_scale) + cln_shift

#             return torch.cat(preds, dim=1)                          # (B, T_gen)


        else:
            # ── Inference (greedy) using the same pipeline: vis-token → CLN → slice_tr → LSTM ──
            device = volumes.device

            # 1) Visual token from encoder features
            vis_feat  = self.proj_vis(feat64)                    # (B, E)
            vis_map   = vis_feat.unsqueeze(-1).unsqueeze(-1)     # (B, E, 1, 1)
            ps_tokens = self.pixel_conn(vis_map)                 # (B, Tps, E)
            vis_tok   = ps_tokens.mean(dim=1, keepdim=True)      # (B, 1, E)

            # 2) Start prefix with SOS for all samples (decoder input tokens)
            B = volumes.size(0)
            generated_tokens = torch.full(
                (B, 1), SOS_ID, dtype=torch.long, device=device
            )  # (B, 1) — [SOS]

            # For repetition guard we keep a Python list of predicted tokens
            generated_lists = [[] for _ in range(B)]

            preds      = []
            min_len    = 12   # allow EOS only after this many generated tokens
            block_size = 8    # repetition window for "AAAA...AAAA" style loops

            for t in range(self.max_seq_len):
                # 3) Embed the current prefix tokens: [SOS, y1, ..., y_t]
                tok_emb = self.embedding(generated_tokens)            # (B, T_pref, E)

                # 4) Prepend visual token: sequence is [vis_tok, prefix_tokens]
                seq_emb = torch.cat([vis_tok, tok_emb], dim=1)        # (B, 1+T_pref, E)

                # 5) Apply same CLN conditioning as training
                seq_emb = self.layer_norm(seq_emb)
                seq_emb = seq_emb * (1 + cln_scale) + cln_shift       # broadcast along time

                # 6) Transformer on the full sequence
                tr_out = self.slice_tr(seq_emb)                       # (B, 1+T_pref, E)

                # 7) LSTM over the full sequence, starting from (h0, c0)
                outputs, _ = self.lstm(tr_out, (h0, c0))              # (B, 1+T_pref, H)

                # 8) Use only the LAST time step to predict the next token
                last_out = outputs[:, -1, :]                          # (B, H)
                logit    = self.fc_out(last_out)                      # (B, V)
                topi     = logit.argmax(dim=1, keepdim=True)          # (B, 1)

                preds.append(topi)

                # 9) Update repetition history with the *predicted* token
                for b in range(B):
                    generated_lists[b].append(int(topi[b, 0].item()))

                # 10) Early-stop on EOS only if all are EOS and we generated enough tokens
                if (t + 1) >= min_len and (topi == EOS_ID).all():
                    break

                # 11) Repetition guard: stop if last 'block_size' tokens
                #     repeat the previous 'block_size' tokens for any sample
                stop_for_repetition = False
                for b in range(B):
                    seq = generated_lists[b]
                    if len(seq) >= 2 * block_size:
                        if seq[-block_size:] == seq[-2*block_size:-block_size]:
                            stop_for_repetition = True
                            break
                if stop_for_repetition:
                    break

                # 12) Append predicted token to prefix for next step
                generated_tokens = torch.cat([generated_tokens, topi], dim=1)

            # 13) Concatenate predictions along time: shape (B, T_gen)
            return torch.cat(preds, dim=1)

