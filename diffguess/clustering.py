"""Differential latent vector extraction and behavioral clustering (MiniBatchKMeans)."""

import os
from typing import Optional, Sequence, Tuple

import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize
import torch
from torch.utils.data import DataLoader

from .data import PasswordPairDataset, collate_password_batch
from .model import DiffGuessModel
from .vocab import PAD_ID


@torch.no_grad()
def extract_differential_vectors(
    model: DiffGuessModel,
    sources: Sequence[str],
    targets: Sequence[str],
    batch_size: int = 256,
    device: Optional[torch.device] = None,
) -> np.ndarray:
    """Extract raw differential latent vectors v_diff = v_tar - v_src from frozen encoder."""
    if device is None:
        device = next(model.parameters()).device
    model.eval()

    dataset = PasswordPairDataset(sources, targets)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_password_batch,
    )

    chunks = []
    for enc_src_in, _, dec_tar_out in loader:
        src_tokens = enc_src_in.to(device)
        # Strip trailing <EOS> padding if needed; encode_target_output ends with <EOS>
        # Pool over non-PAD tokens for clean representation.
        tar_tokens = dec_tar_out.to(device)

        enc_src, _ = model.encoder(src_tokens)
        enc_tar, _ = model.encoder(tar_tokens)

        src_mask = (src_tokens != PAD_ID).unsqueeze(-1).float()
        tar_mask = (tar_tokens != PAD_ID).unsqueeze(-1).float()

        v_src = (enc_src * src_mask).sum(dim=1) / src_mask.sum(dim=1).clamp(min=1.0)
        v_tar = (enc_tar * tar_mask).sum(dim=1) / tar_mask.sum(dim=1).clamp(min=1.0)
        chunks.append((v_tar - v_src).cpu().numpy())

    return np.concatenate(chunks, axis=0)


def select_cluster_count_elbow_silhouette(
    features: np.ndarray,
    k_min: int = 5,
    k_max: int = 30,
    batch_size: int = 4096,
    seed: int = 42,
    silhouette_sample_size: int = 10000,
) -> int:
    """Select K >= 5 using the SSE elbow region refined by Silhouette score."""
    n_samples = features.shape[0]
    k_max = min(k_max, max(k_min, n_samples - 1))
    if k_max <= k_min:
        return min(k_min, max(1, n_samples))

    ks = list(range(k_min, k_max + 1))
    inertias = []
    labels_by_k = {}

    for k in ks:
        mbk = MiniBatchKMeans(n_clusters=k, batch_size=min(batch_size, n_samples), random_state=seed, n_init=3)
        labels = mbk.fit_predict(features)
        inertias.append(float(mbk.inertia_))
        labels_by_k[k] = labels

    if len(ks) <= 2:
        return ks[0]

    # Distance from line connecting first and last points on (k, inertia) curve.
    x = np.array(ks, dtype=np.float64)
    y = np.array(inertias, dtype=np.float64)
    x_norm = (x - x[0]) / max(x[-1] - x[0], 1e-12)
    y_norm = (y - y[-1]) / max(y[0] - y[-1], 1e-12)
    p1 = np.array([x_norm[0], y_norm[0]])
    p2 = np.array([x_norm[-1], y_norm[-1]])
    line_vec = p2 - p1
    line_len = np.linalg.norm(line_vec)
    dists = [
        abs(np.cross(line_vec, np.array([x_norm[i], y_norm[i]]) - p1)) / max(line_len, 1e-12)
        for i in range(len(ks))
    ]
    elbow_idx = int(np.argmax(dists))
    cand_indices = sorted(set([max(0, elbow_idx - 1), elbow_idx, min(len(ks) - 1, elbow_idx + 1)]))

    rng = np.random.default_rng(seed)
    if n_samples > silhouette_sample_size:
        sub_idx = rng.choice(n_samples, size=silhouette_sample_size, replace=False)
    else:
        sub_idx = np.arange(n_samples)

    best_k = ks[elbow_idx]
    best_sil = -1.0
    for idx in cand_indices:
        k = ks[idx]
        sub_labels = labels_by_k[k][sub_idx]
        if len(np.unique(sub_labels)) < 2:
            continue
        sil = float(silhouette_score(features[sub_idx], sub_labels))
        if sil > best_sil:
            best_sil = sil
            best_k = k

    return best_k


def cluster_differential_vectors(
    v_diff: np.ndarray,
    num_clusters: Optional[int] = None,
    pca_dim: int = 32,
    batch_size: int = 4096,
    n_init: int = 3,
    seed: int = 42,
    k_min: int = 5,
    k_max: int = 30,
) -> Tuple[np.ndarray, np.ndarray]:
    """L2-normalize, apply PCA(32), cluster via MiniBatchKMeans, and return original-space centroids."""
    v_norm = normalize(v_diff, norm="l2")
    n_components = min(pca_dim, v_norm.shape[0], v_norm.shape[1])
    pca = PCA(n_components=n_components, random_state=seed)
    v_reduced = pca.fit_transform(v_norm)

    if num_clusters is None:
        num_clusters = select_cluster_count_elbow_silhouette(
            v_reduced,
            k_min=k_min,
            k_max=k_max,
            batch_size=batch_size,
            seed=seed,
        )

    eff_batch = min(batch_size, v_reduced.shape[0])
    kmeans = MiniBatchKMeans(
        n_clusters=num_clusters,
        batch_size=eff_batch,
        random_state=seed,
        n_init=n_init,
    )
    labels = kmeans.fit_predict(v_reduced).astype(np.int64)

    # Compute cluster centroids in original differential vector space (Eq. 2).
    d_model = v_diff.shape[1]
    centroids = np.zeros((num_clusters, d_model), dtype=np.float32)
    for cid in range(num_clusters):
        mask = labels == cid
        if np.any(mask):
            centroids[cid] = v_diff[mask].mean(axis=0)

    return labels, centroids


def save_clustering_artifacts(
    out_dir: str,
    labels: np.ndarray,
    centroids: np.ndarray,
    v_diff: Optional[np.ndarray] = None,
) -> None:
    """Save cluster labels, centroids, and optional differential matrix to out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, "cluster_labels.npy"), labels)
    np.save(os.path.join(out_dir, "cluster_centroids.npy"), centroids)
    if v_diff is not None:
        np.save(os.path.join(out_dir, "v_diff_matrix.npy"), v_diff.astype(np.float32))
