#!/usr/bin/env python3
"""
Galaxy-MAE: Pre-training Entry Point for AstroPT MAE

This script provides a clean, professional, and self-contained training entry point
for training a Masked Autoencoder (MAE) on astronomical images from the DESI Legacy Survey.
It supports both standalone training of a pure PyTorch MAE baseline and provides clear
instructions for training within the official AstroPT framework using the T4 config.

Usage (Standalone Pure-PyTorch MAE Baseline):
    python scripts/train_astropt_mae.py --config configs/galaxy_mae_t4.py

Usage (AstroPT Framework Pre-training):
    1. Clone the AstroPT repository: git clone https://github.com/Smith42/astroPT.git
    2. Run the AstroPT training entry point with our custom config:
       python scripts/train.py configs/galaxy_mae_t4.py --compile=False --num_workers=0
"""

import os
import sys
import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, IterableDataset
from datasets import load_dataset
from torchvision import transforms
from tqdm import tqdm

# ----------------------------------------------------------------------
# Model Architecture (Pure PyTorch MAE Baseline)
# ----------------------------------------------------------------------

class PatchEmbed(nn.Module):
    """Projection layer to split image into patches and embed them."""
    def __init__(self, img_size=256, patch_size=16, in_chans=3, embed_dim=384):
        super().__init__()
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)
        self.num_patches = (img_size // patch_size) ** 2

    def forward(self, x):
        x = self.proj(x)  # (B, D, H/P, W/P)
        return x.flatten(2).transpose(1, 2)  # (B, N, D)


class MAE(nn.Module):
    """Masked Autoencoder (MAE) with Transformer Encoder."""
    def __init__(self, img_size=256, patch_size=16, embed_dim=384, depth=6, num_heads=6, mask_ratio=0.75):
        super().__init__()
        self.patch_embed = PatchEmbed(img_size, patch_size, 3, embed_dim)
        num_patches = self.patch_embed.num_patches

        # Encoder tokens and embeddings
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, batch_first=True, dropout=0.0
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)

        # Decoder/Prediction
        self.mask_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.mask_ratio = mask_ratio
        self.pred = nn.Linear(embed_dim, patch_size**2 * 3)
        self.patch_size = patch_size

        self.initialize_weights()

    def initialize_weights(self):
        nn.init.normal_(self.pos_embed, std=0.02)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.mask_token, std=0.02)

    def random_masking(self, x):
        """Randomly mask a portion of the patch embeddings."""
        B, N, D = x.shape
        len_keep = int(N * (1 - self.mask_ratio))

        noise = torch.rand(B, N, device=x.device)
        ids_shuffle = torch.argsort(noise, dim=1)
        ids_restore = torch.argsort(ids_shuffle, dim=1)

        ids_keep = ids_shuffle[:, :len_keep]
        x_masked = torch.gather(x, dim=1, index=ids_keep.unsqueeze(-1).repeat(1, 1, D))

        mask = torch.ones([B, N], device=x.device)
        mask[:, :len_keep] = 0
        mask = torch.gather(mask, dim=1, index=ids_restore)

        return x_masked, mask, ids_restore

    def forward(self, imgs):
        x = self.patch_embed(imgs)
        B, N, D = x.shape
        x = x + self.pos_embed[:, 1:, :]

        # Apply random masking
        x, mask, ids_restore = self.random_masking(x)

        # Append class token
        cls_tokens = (self.cls_token + self.pos_embed[:, :1, :]).expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)

        # Encode
        x = self.encoder(x)
        x = x[:, 1:, :]  # remove class token

        # Reconstruct masked tokens
        mask_tokens = self.mask_token.repeat(B, ids_restore.shape[1] - x.shape[1], 1)
        x_ = torch.cat([x, mask_tokens], dim=1)
        x_ = torch.gather(x_, dim=1, index=ids_restore.unsqueeze(-1).repeat(1, 1, D))

        # Predict pixel values for each patch
        pred = self.pred(x_)
        return pred, mask


def patchify(imgs, patch_size=16):
    """Convert batch of images to batch of patch-level flat representations."""
    B, C, H, W = imgs.shape
    p = patch_size
    h = w = H // p
    x = imgs.reshape(B, C, h, p, w, p)
    x = torch.einsum("nchpwq->nhwpqc", x)
    return x.reshape(B, h * w, p * p * C)


# ----------------------------------------------------------------------
# Streaming Dataset Pipeline
# ----------------------------------------------------------------------

class GalaxyStream(IterableDataset):
    """Streaming dataset wrapper for Smith42/galaxies on HuggingFace."""
    def __init__(self, max_samples=18000, img_size=256):
        self.ds = load_dataset("Smith42/galaxies", split="train", streaming=True)
        self.max_samples = max_samples
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])

    def __iter__(self):
        count = 0
        for ex in self.ds:
            if count >= self.max_samples:
                break
            yield self.transform(ex["image"].convert("RGB"))
            count += 1


# ----------------------------------------------------------------------
# Training Loop Execution
# ----------------------------------------------------------------------

def run_standalone_training(args):
    # Setup directories
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    # Instantiate Model
    model = MAE(
        img_size=args.img_size,
        patch_size=args.patch_size,
        embed_dim=args.embed_dim,
        depth=args.depth,
        num_heads=args.num_heads,
        mask_ratio=args.mask_ratio
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters())/1e6:.2f} M")
    print(f"Starting training loop: {args.max_iters} steps on ~{args.max_samples} galaxies...")

    train_loader = DataLoader(
        GalaxyStream(max_samples=args.max_samples, img_size=args.img_size),
        batch_size=args.batch_size,
        num_workers=0
    )

    model.train()
    step = 0
    loss_history = []
    data_iter = iter(train_loader)
    pbar = tqdm(total=args.max_iters)

    while step < args.max_iters:
        try:
            imgs = next(data_iter)
        except StopIteration:
            data_iter = iter(train_loader)
            imgs = next(data_iter)

        imgs = imgs.to(device)
        pred, mask = model(imgs)
        target = patchify(imgs, args.patch_size)

        # Reconstruction loss (MSE on masked patches only)
        loss = ((pred - target) ** 2).mean(dim=-1)
        loss = (loss * mask).sum() / mask.sum()
        loss = loss / args.grad_accum_steps
        loss.backward()

        if (step + 1) % args.grad_accum_steps == 0:
            optimizer.step()
            optimizer.zero_grad()

        if step % args.log_interval == 0:
            cur_loss = loss.item() * args.grad_accum_steps
            loss_history.append(cur_loss)
            print(f"Step {step:5d} | Loss {cur_loss:.4f}")
            with open(out_dir / "loss_log.txt", "a") as f:
                f.write(f"{step},{cur_loss:.6f}\n")

        if step > 0 and step % args.ckpt_interval == 0:
            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "step": step,
                "loss_history": loss_history,
            }
            torch.save(ckpt, out_dir / f"mae_step_{step:05d}.pt")
            print(f"Checkpoint saved at step {step}")

        step += 1
        pbar.update(1)

    pbar.close()

    # Save final model
    ckpt = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "loss_history": loss_history,
    }
    torch.save(ckpt, out_dir / "mae_final.pt")
    print(f"Final checkpoint saved to {out_dir / 'mae_final.pt'}")


# ----------------------------------------------------------------------
# CLI Interface
# ----------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Galaxy-MAE Training Utility")
    parser.add_argument("--standalone", action="store_true", default=True,
                        help="Run standalone pure-PyTorch MAE training baseline.")
    parser.add_argument("--img_size", type=int, default=256, help="Input image dimension (H/W).")
    parser.add_argument("--patch_size", type=int, default=16, help="Patch size (P).")
    parser.add_argument("--embed_dim", type=int, default=384, help="Embedding dimension.")
    parser.add_argument("--depth", type=int, default=6, help="Transformer block depth.")
    parser.add_argument("--num_heads", type=int, default=6, help="Attention heads.")
    parser.add_argument("--mask_ratio", type=float, default=0.75, help="Masking fraction.")
    parser.add_argument("--batch_size", type=int, default=16, help="Mini-batch size.")
    parser.add_argument("--grad_accum_steps", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--learning_rate", type=float, default=2e-4, help="AdamW learning rate.")
    parser.add_argument("--weight_decay", type=float, default=0.05, help="Weight decay parameter.")
    parser.add_argument("--max_iters", type=int, default=1000, help="Total training steps.")
    parser.add_argument("--max_samples", type=int, default=18000, help="Maximum streaming dataset samples.")
    parser.add_argument("--log_interval", type=int, default=50, help="Steps between log outputs.")
    parser.add_argument("--ckpt_interval", type=int, default=500, help="Steps between checkpointing.")
    parser.add_argument("--out_dir", type=str, default="checkpoints/mae_full", help="Checkpoint output folder.")

    args = parser.parse_args()

    print("======================================================================")
    print("Galaxy-MAE: Masked Autoencoder Pre-training on DESI Legacy Survey")
    print("======================================================================")
    print("\n[INFO] To run the custom AstroPT framework pre-training:")
    print("  1. Clone: git clone https://github.com/Smith42/astroPT.git")
    print("  2. Run: python scripts/train.py configs/galaxy_mae_t4.py --compile=False\n")

    if args.standalone:
        print("[INFO] Launching standalone Pure-PyTorch MAE baseline...\n")
        run_standalone_training(args)


if __name__ == "__main__":
    main()
