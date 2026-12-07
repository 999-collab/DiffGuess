"""Command-line interface for DiffGuess."""

import argparse
import json
import os
import random

import numpy as np
import torch

from diffguess.clustering import (
    cluster_differential_vectors,
    extract_differential_vectors,
    save_clustering_artifacts,
)
from diffguess.data import DEFAULT_DELIM, load_password_pairs
from diffguess.decoding import generate_guesses_parallel
from diffguess.model import DiffGuessModel, ModelConfig
from diffguess.trainer import train_stage1, train_stage2


def set_seed(seed: int = 42) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DiffGuess: Cluster-Conditioned Targeted Password Guessing")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # 1. Stage 1 pretraining
    p1 = subparsers.add_parser("pretrain", help="Stage 1: Pretrain base encoder-decoder Transformer")
    p1.add_argument("--train-file", required=True)
    p1.add_argument("--out-dir", required=True)
    p1.add_argument("--delimiter", default=DEFAULT_DELIM)
    p1.add_argument("--epochs", type=int, default=20)
    p1.add_argument("--batch-size", type=int, default=32)
    p1.add_argument("--lr", type=float, default=1e-4)
    p1.add_argument("--max-samples", type=int, default=None)

    # 2. Differential clustering
    p2 = subparsers.add_parser("cluster", help="Extract differential vectors and run MiniBatchKMeans")
    p2.add_argument("--train-file", required=True)
    p2.add_argument("--stage1-ckpt", required=True)
    p2.add_argument("--out-dir", required=True)
    p2.add_argument("--delimiter", default=DEFAULT_DELIM)
    p2.add_argument("--num-clusters", type=int, default=None, help="Auto-select via SSE elbow + Silhouette if omitted")
    p2.add_argument("--batch-size", type=int, default=256)
    p2.add_argument("--max-samples", type=int, default=None)

    # 3. Stage 2 cluster-conditioned training
    p3 = subparsers.add_parser("train", help="Stage 2: Train cluster-conditioned decoder with frozen encoder")
    p3.add_argument("--train-file", required=True)
    p3.add_argument("--stage1-ckpt", required=True)
    p3.add_argument("--cluster-dir", required=True)
    p3.add_argument("--out-dir", required=True)
    p3.add_argument("--delimiter", default=DEFAULT_DELIM)
    p3.add_argument("--epochs", type=int, default=20)
    p3.add_argument("--batch-size", type=int, default=32)
    p3.add_argument("--lr", type=float, default=1e-4)
    p3.add_argument("--max-samples", type=int, default=None)

    # 4. Parallel hybrid generation
    p4 = subparsers.add_parser("generate", help="Generate guesses via hybrid routing and parallel beam search")
    p4.add_argument("--test-file", required=True)
    p4.add_argument("--stage2-ckpt", required=True)
    p4.add_argument("--cluster-dir", required=True)
    p4.add_argument("--out-file", required=True)
    p4.add_argument("--delimiter", default=DEFAULT_DELIM)
    p4.add_argument("--batch-size", type=int, default=4)
    p4.add_argument("--max-active", type=int, default=10)
    p4.add_argument("--beam-width", type=int, default=300)
    p4.add_argument("--n-seq", type=int, default=300)
    p4.add_argument("--temperature", type=float, default=1.5)
    p4.add_argument("--total-candidates", type=int, default=1000)
    p4.add_argument("--max-samples", type=int, default=20000)
    p4.add_argument("--hash-target", action="store_true")

    for sub in (p1, p2, p3, p4):
        sub.add_argument("--seed", type=int, default=42)

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if hasattr(args, "seed"):
        set_seed(args.seed)
    cfg = ModelConfig()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.command == "pretrain":
        sources, targets = load_password_pairs(args.train_file, delimiter=args.delimiter, max_samples=args.max_samples)
        ckpt = train_stage1(
            sources,
            targets,
            out_dir=args.out_dir,
            cfg=cfg,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
        )
        print(f"Saved Stage 1 checkpoint: {ckpt}")

    elif args.command == "cluster":
        sources, targets = load_password_pairs(args.train_file, delimiter=args.delimiter, max_samples=args.max_samples)
        model = DiffGuessModel(cfg, use_cluster_fusion=False).to(device)
        model.load_state_dict(torch.load(args.stage1_ckpt, map_location=device, weights_only=True))
        v_diff = extract_differential_vectors(model, sources, targets, batch_size=args.batch_size, device=device)
        labels, centroids = cluster_differential_vectors(v_diff, num_clusters=args.num_clusters, seed=args.seed)
        save_clustering_artifacts(args.out_dir, labels, centroids, v_diff=v_diff)
        print(f"Saved {centroids.shape[0]} clusters to {args.out_dir}")

    elif args.command == "train":
        sources, targets = load_password_pairs(args.train_file, delimiter=args.delimiter, max_samples=args.max_samples)
        labels = np.load(os.path.join(args.cluster_dir, "cluster_labels.npy"))
        centroids = np.load(os.path.join(args.cluster_dir, "cluster_centroids.npy"))
        ckpt = train_stage2(
            sources,
            targets,
            cluster_labels=labels,
            centroids=centroids,
            stage1_ckpt=args.stage1_ckpt,
            out_dir=args.out_dir,
            cfg=cfg,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            device=device,
        )
        print(f"Saved Stage 2 checkpoint: {ckpt}")

    elif args.command == "generate":
        sources, _ = load_password_pairs(
            args.test_file,
            delimiter=args.delimiter,
            max_samples=args.max_samples,
            is_hash_target=args.hash_target,
        )
        labels = np.load(os.path.join(args.cluster_dir, "cluster_labels.npy"))
        centroids = np.load(os.path.join(args.cluster_dir, "cluster_centroids.npy"))
        model = DiffGuessModel(cfg, use_cluster_fusion=True).to(device)
        model.load_state_dict(torch.load(args.stage2_ckpt, map_location=device, weights_only=True))
        generate_guesses_parallel(
            model=model,
            sources=sources,
            centroids=centroids,
            cluster_labels=labels,
            output_path=args.out_file,
            batch_size=args.batch_size,
            max_active=args.max_active,
            beam_width=args.beam_width,
            n_sequences=args.n_seq,
            temperature=args.temperature,
            total_candidates=args.total_candidates,
            device=device,
        )
        print(f"Saved guesses to {args.out_file}")


if __name__ == "__main__":
    main()
