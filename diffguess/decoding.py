"""Paper-aligned hybrid routing and vectorized parallel cluster beam search.

Key design points matching the paper:
1. Active clusters: N_active = min(K, max_active), default max_active=10.
2. Dual-track allocation: N_static = ceil(0.3 * N_active), N_dynamic = N_active - N_static.
3. No unconditional/zero-vector path: only the N_active cluster-conditioned branches are decoded.
4. Per-branch decoding budget: beam_width=300, n_sequences=300, temperature=1.5.
5. Scale-aware Bayesian joint scoring: log P(C_i) + log P(y | x, C_i), deduplicated to top 1,000.
"""

from collections import Counter
import json
import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import PasswordPairDataset, collate_password_batch
from .model import DiffGuessModel
from .vocab import EOS_ID, PAD_ID, SAT_ID, decode_tokens


def compute_routing_allocation(num_clusters: int, max_active: int = 10) -> Tuple[int, int, int]:
    """Compute (N_active, N_static, N_dynamic) according to Eqs. (7)-(8) of the paper."""
    n_active = min(num_clusters, max_active)
    n_static = math.ceil(0.3 * n_active)
    n_dynamic = n_active - n_static
    return n_active, n_static, n_dynamic


@torch.no_grad()
def parallel_cluster_beam_search(
    model: DiffGuessModel,
    enc_input: torch.Tensor,
    enc_outputs: torch.Tensor,
    cluster_diff: torch.Tensor,
    max_len: int = 32,
    beam_width: int = 300,
    n_sequences: int = 300,
    temperature: float = 1.5,
    top_k_expand: int = 30,
) -> List[List[Tuple[Tuple[int, ...], float]]]:
    """Vectorized parallel beam search across P = batch_size * N_active cluster streams."""
    device = enc_input.device
    num_streams = enc_input.size(0)
    max_steps = max_len - 1
    choose = min(top_k_expand, model.cfg.vocab_size)

    seqs = torch.zeros((num_streams, beam_width, max_steps), dtype=enc_input.dtype, device=device)
    seq_lens = torch.zeros((num_streams, beam_width), dtype=torch.long, device=device)
    scores = torch.full((num_streams, beam_width), float("-inf"), dtype=torch.float32, device=device)
    next_tok = torch.zeros((num_streams, beam_width), dtype=enc_input.dtype, device=device)
    is_done = torch.zeros((num_streams, beam_width), dtype=torch.bool, device=device)
    valid_mask = torch.zeros((num_streams, beam_width), dtype=torch.bool, device=device)

    scores[:, 0] = 0.0
    next_tok[:, 0] = SAT_ID
    valid_mask[:, 0] = True

    for step in range(max_steps):
        active_mask = valid_mask & (~is_done)
        done_mask = valid_mask & is_done
        active_pos = active_mask.nonzero(as_tuple=False)
        if active_pos.numel() == 0:
            break

        p_ids = active_pos[:, 0]
        s_ids = active_pos[:, 1]
        num_active_nodes = p_ids.size(0)

        if step == 0:
            dec_inputs = next_tok[p_ids, s_ids].unsqueeze(1)
        else:
            prefix = seqs[p_ids, s_ids, :step]
            dec_inputs = torch.cat([prefix, next_tok[p_ids, s_ids].unsqueeze(1)], dim=1)

        parent_scores = scores[p_ids, s_ids]
        enc_in_exp = enc_input.index_select(0, p_ids)
        enc_out_exp = enc_outputs.index_select(0, p_ids)
        cluster_exp = cluster_diff.index_select(0, p_ids)

        log_probs_full, _ = model.decoder(dec_inputs, enc_in_exp, enc_out_exp, cluster_exp)
        scaled_log_probs = log_probs_full[:, -1] / temperature
        topk_vals, topk_idx = scaled_log_probs.topk(choose, dim=-1)
        cand_scores = parent_scores.unsqueeze(1) + topk_vals

        counts = torch.bincount(p_ids, minlength=num_streams)
        max_new = int(counts.max().item()) * choose
        stream_starts = torch.zeros(num_streams, dtype=torch.long, device=device)
        if num_streams > 1:
            stream_starts[1:] = torch.cumsum(counts[:-1], dim=0)
        local_parent_idx = torch.arange(num_active_nodes, device=device) - stream_starts.index_select(0, p_ids)

        new_scores = torch.full((num_streams, max_new), float("-inf"), dtype=torch.float32, device=device)
        new_parent_row = torch.zeros((num_streams, max_new), dtype=torch.long, device=device)
        new_words = torch.zeros((num_streams, max_new), dtype=enc_input.dtype, device=device)
        new_valid = torch.zeros((num_streams, max_new), dtype=torch.bool, device=device)

        col_base = local_parent_idx.unsqueeze(1) * choose + torch.arange(choose, device=device).unsqueeze(0)
        p_grid = p_ids.unsqueeze(1).expand(num_active_nodes, choose)
        row_grid = torch.arange(num_active_nodes, device=device).unsqueeze(1).expand(num_active_nodes, choose)

        new_scores[p_grid, col_base] = cand_scores.to(torch.float32)
        new_parent_row[p_grid, col_base] = row_grid
        new_words[p_grid, col_base] = topk_idx.to(enc_input.dtype)
        new_valid[p_grid, col_base] = True

        old_done_scores = torch.where(done_mask, scores, torch.full_like(scores, float("-inf")))
        all_scores = torch.cat([old_done_scores, new_scores], dim=1)
        all_valid = torch.cat([done_mask, new_valid], dim=1)

        k_keep = min(beam_width, all_scores.size(1))
        top_vals, top_pos = all_scores.topk(k_keep, dim=1)
        keep_valid = all_valid.gather(1, top_pos)
        from_done = top_pos < beam_width

        next_seqs = torch.zeros_like(seqs)
        next_lens = torch.zeros_like(seq_lens)
        next_scores = torch.full_like(scores, float("-inf"))
        next_tok_buf = torch.zeros_like(next_tok)
        next_done = torch.zeros_like(is_done)
        next_valid = torch.zeros_like(valid_mask)

        old_idx = top_pos.clamp(max=beam_width - 1)
        done_take = from_done & keep_valid
        if done_take.any():
            d_p, d_k = done_take.nonzero(as_tuple=True)
            d_old = old_idx[d_p, d_k]
            next_seqs[d_p, d_k] = seqs[d_p, d_old]
            next_lens[d_p, d_k] = seq_lens[d_p, d_old]
            next_scores[d_p, d_k] = top_vals[d_p, d_k]
            next_tok_buf[d_p, d_k] = EOS_ID
            next_done[d_p, d_k] = True
            next_valid[d_p, d_k] = True

        new_take = (~from_done) & keep_valid
        if new_take.any():
            n_p, n_k = new_take.nonzero(as_tuple=True)
            n_col = top_pos[n_p, n_k] - beam_width
            parent_r = new_parent_row[n_p, n_col]
            w_chosen = new_words[n_p, n_col]

            next_seqs[n_p, n_k, : step + 1] = dec_inputs[parent_r]
            next_lens[n_p, n_k] = step + 1
            next_scores[n_p, n_k] = top_vals[n_p, n_k]
            next_tok_buf[n_p, n_k] = w_chosen
            next_done[n_p, n_k] = w_chosen == EOS_ID
            next_valid[n_p, n_k] = True

        seqs = next_seqs
        seq_lens = next_lens
        scores = next_scores
        next_tok = next_tok_buf
        is_done = next_done
        valid_mask = next_valid

    order = torch.argsort(scores, dim=1, descending=True)
    seqs_sorted = torch.gather(seqs, 1, order.unsqueeze(-1).expand(-1, -1, max_steps)).cpu().numpy()
    lens_sorted = torch.gather(seq_lens, 1, order).cpu().numpy()
    scores_sorted = torch.gather(scores, 1, order).cpu().numpy()
    valid_sorted = torch.gather(valid_mask, 1, order).cpu().numpy()

    results: List[List[Tuple[Tuple[int, ...], float]]] = []
    for p in range(num_streams):
        stream_out: List[Tuple[Tuple[int, ...], float]] = []
        seen = set()
        for j in range(beam_width):
            if not valid_sorted[p, j]:
                continue
            length = int(lens_sorted[p, j])
            seq = tuple(seqs_sorted[p, j, :length].tolist())
            if seq not in seen:
                stream_out.append((seq, float(scores_sorted[p, j])))
                seen.add(seq)
                if len(stream_out) >= n_sequences:
                    break
        results.append(stream_out)
    return results


@torch.no_grad()
def generate_guesses_parallel(
    model: DiffGuessModel,
    sources: Sequence[str],
    centroids: np.ndarray,
    cluster_labels: np.ndarray,
    output_path: str,
    batch_size: int = 4,
    max_active: int = 10,
    beam_width: int = 300,
    n_sequences: int = 300,
    temperature: float = 1.5,
    total_candidates: int = 1000,
    device: Optional[torch.device] = None,
) -> None:
    """Run hybrid routing + parallel cluster-conditioned decoding and save ranked guesses."""
    device = device or next(model.parameters()).device
    model.eval()

    centroids_tensor = torch.from_numpy(centroids).float().to(device)
    num_clusters, d_model = centroids_tensor.size()
    n_active, n_static, n_dynamic = compute_routing_allocation(num_clusters, max_active=max_active)

    counts = Counter(int(x) for x in cluster_labels.tolist())
    total_train = max(len(cluster_labels), 1)
    log_priors: Dict[int, float] = {
        cid: math.log(max(counts.get(cid, 1), 1) / total_train) for cid in range(num_clusters)
    }
    static_ids = [cid for cid, _ in counts.most_common(n_static)]
    static_set = set(static_ids)

    dataset = PasswordPairDataset(sources, sources)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_password_batch)

    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        for batch_idx, (enc_in_batch, _, _) in enumerate(loader):
            enc_in_batch = enc_in_batch.to(device)
            bsz, src_len = enc_in_batch.size()
            enc_out_batch, _ = model.encoder(enc_in_batch)

            # Single lightweight parallel forward pass to score all clusters per source password.
            sat_tokens = torch.full((bsz * num_clusters, 1), SAT_ID, dtype=torch.long, device=device)
            enc_in_probe = enc_in_batch.unsqueeze(1).expand(bsz, num_clusters, src_len).reshape(bsz * num_clusters, src_len)
            enc_out_probe = enc_out_batch.unsqueeze(1).expand(bsz, num_clusters, src_len, d_model).reshape(
                bsz * num_clusters, src_len, d_model
            )
            cent_probe = centroids_tensor.unsqueeze(0).expand(bsz, num_clusters, d_model).reshape(bsz * num_clusters, d_model)

            _, gate_weights = model.decoder(sat_tokens, enc_in_probe, enc_out_probe, cent_probe)
            affinities_batch = gate_weights.mean(dim=(1, 2)).view(bsz, num_clusters).cpu().numpy()

            stream_enc_in = []
            stream_enc_out = []
            stream_clusters = []
            stream_priors = []
            src_strings: List[str] = []

            start_idx = batch_idx * batch_size
            for b_idx in range(bsz):
                src_strings.append(sources[start_idx + b_idx])
                affinities = affinities_batch[b_idx]
                dynamic_ids = [int(i) for i in np.argsort(affinities)[::-1] if int(i) not in static_set][:n_dynamic]
                expert_ids = static_ids + dynamic_ids

                stream_enc_in.append(enc_in_batch[b_idx : b_idx + 1].expand(n_active, -1))
                stream_enc_out.append(enc_out_batch[b_idx : b_idx + 1].expand(n_active, -1, -1))
                stream_clusters.append(centroids_tensor[expert_ids])
                stream_priors.append([log_priors[cid] for cid in expert_ids])

            all_enc_in = torch.cat(stream_enc_in, dim=0)
            all_enc_out = torch.cat(stream_enc_out, dim=0)
            all_clusters = torch.cat(stream_clusters, dim=0)

            all_streams = parallel_cluster_beam_search(
                model=model,
                enc_input=all_enc_in,
                enc_outputs=all_enc_out,
                cluster_diff=all_clusters,
                max_len=model.cfg.max_len,
                beam_width=beam_width,
                n_sequences=n_sequences,
                temperature=temperature,
            )

            offset = 0
            for b_idx in range(bsz):
                priors = stream_priors[b_idx]
                merged: List[Tuple[str, float]] = []
                for local_p, log_p in enumerate(priors):
                    for seq, cond_score in all_streams[offset + local_p]:
                        guess = decode_tokens(seq)
                        if guess:
                            merged.append((guess, cond_score + log_p))
                offset += n_active

                merged.sort(key=lambda item: item[1], reverse=True)
                unique_guesses: List[str] = []
                seen = set()
                for guess, _ in merged:
                    if guess not in seen:
                        unique_guesses.append(guess)
                        seen.add(guess)
                        if len(unique_guesses) >= total_candidates:
                            break

                f.write(f"{src_strings[b_idx]}\t{json.dumps(unique_guesses, ensure_ascii=False)}\n")
