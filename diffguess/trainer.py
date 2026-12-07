"""Two-stage training routines for DiffGuess (Stage 1 pretraining & Stage 2 conditioning)."""

import os
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

from .data import PasswordPairDataset, collate_password_batch
from .model import DiffGuessModel, ModelConfig
from .vocab import PAD_ID


def train_stage1(
    sources: Sequence[str],
    targets: Sequence[str],
    out_dir: str,
    cfg: Optional[ModelConfig] = None,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-4,
    device: Optional[torch.device] = None,
) -> str:
    """Stage 1: Train base encoder-decoder Transformer on all training pairs."""
    os.makedirs(out_dir, exist_ok=True)
    cfg = cfg or ModelConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = PasswordPairDataset(sources, targets)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_password_batch)

    model = DiffGuessModel(cfg, use_cluster_fusion=False).to(device)
    criterion = nn.NLLLoss(ignore_index=PAD_ID)
    optimizer = optim.Adam(model.parameters(), lr=lr)

    best_loss = float("inf")
    best_path = os.path.join(out_dir, "stage1_best.pth")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for enc_in, dec_in, dec_out in loader:
            enc_in = enc_in.to(device)
            dec_in = dec_in.to(device)
            dec_out = dec_out.to(device)

            log_probs, _ = model(enc_in, dec_in)
            loss = criterion(log_probs.view(-1, log_probs.size(-1)), dec_out.view(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1

        avg_loss = total_loss / max(steps, 1)
        print(f"[Stage 1] Epoch {epoch:02d}/{epochs:02d} | loss={avg_loss:.6f}")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), best_path)

    last_path = os.path.join(out_dir, "stage1_model.pth")
    torch.save(model.state_dict(), last_path)
    return last_path


def train_stage2(
    sources: Sequence[str],
    targets: Sequence[str],
    cluster_labels: np.ndarray,
    centroids: np.ndarray,
    stage1_ckpt: str,
    out_dir: str,
    cfg: Optional[ModelConfig] = None,
    epochs: int = 20,
    batch_size: int = 32,
    lr: float = 1e-4,
    freeze_encoder: bool = True,
    device: Optional[torch.device] = None,
) -> str:
    """Stage 2: Freeze encoder and train cluster-conditioned decoder with gated fusion."""
    os.makedirs(out_dir, exist_ok=True)
    cfg = cfg or ModelConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = PasswordPairDataset(sources, targets, cluster_labels=cluster_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_password_batch)

    model = DiffGuessModel(cfg, use_cluster_fusion=True).to(device)
    state = torch.load(stage1_ckpt, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=False)

    if freeze_encoder:
        for param in model.encoder.parameters():
            param.requires_grad = False

    centroids_tensor = torch.from_numpy(centroids).float().to(device)
    criterion = nn.NLLLoss(ignore_index=PAD_ID)
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)

    best_loss = float("inf")
    best_path = os.path.join(out_dir, "stage2_best.pth")

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for enc_in, dec_in, dec_out, labels in loader:
            enc_in = enc_in.to(device)
            dec_in = dec_in.to(device)
            dec_out = dec_out.to(device)
            cluster_diff = centroids_tensor[labels.to(device)]

            log_probs, _ = model(enc_in, dec_in, cluster_diff=cluster_diff)
            loss = criterion(log_probs.view(-1, log_probs.size(-1)), dec_out.view(-1))

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            steps += 1

        avg_loss = total_loss / max(steps, 1)
        print(f"[Stage 2] Epoch {epoch:02d}/{epochs:02d} | loss={avg_loss:.6f}")
        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save(model.state_dict(), best_path)

    last_path = os.path.join(out_dir, "stage2_model.pth")
    torch.save(model.state_dict(), last_path)
    return last_path
