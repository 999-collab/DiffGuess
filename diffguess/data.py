"""Dataset loading, preprocessing, and PyTorch DataLoader helpers."""

from typing import List, Optional, Sequence, Tuple
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

from .vocab import (
    PAD_ID,
    encode_source,
    encode_target_input,
    encode_target_output,
    is_valid_password,
)

DEFAULT_DELIM = " &# #& "


def load_password_pairs(
    path: str,
    delimiter: str = DEFAULT_DELIM,
    max_len: int = 30,
    max_samples: Optional[int] = None,
    allow_identical: bool = False,
    is_hash_target: bool = False,
) -> Tuple[List[str], List[str]]:
    """Load source-target password pairs from a delimited text file.

    Lines with invalid characters, length > max_len, or identical pairs
    (unless allow_identical=True) are filtered out to match preprocessing.
    """
    sources: List[str] = []
    targets: List[str] = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            raw = line.rstrip("\r\n")
            if delimiter not in raw:
                continue
            parts = raw.split(delimiter)
            if len(parts) < 2:
                continue
            src, tgt = parts[0], parts[1]
            if not is_valid_password(src, max_len=max_len):
                continue
            if is_hash_target:
                if not tgt:
                    continue
            else:
                if not is_valid_password(tgt, max_len=max_len):
                    continue
                if not allow_identical and src == tgt:
                    continue
            sources.append(src)
            targets.append(tgt)
            if max_samples is not None and len(sources) >= max_samples:
                break
    return sources, targets


class PasswordPairDataset(Dataset):
    """PyTorch dataset for source-target password pairs (with optional cluster IDs)."""

    def __init__(
        self,
        sources: Sequence[str],
        targets: Sequence[str],
        cluster_labels: Optional[np.ndarray] = None,
    ) -> None:
        if len(sources) != len(targets):
            raise ValueError("sources and targets must have identical length.")
        if cluster_labels is not None and len(cluster_labels) != len(sources):
            raise ValueError("cluster_labels length must match dataset size.")
        self.sources = list(sources)
        self.targets = list(targets)
        self.cluster_labels = cluster_labels

    def __len__(self) -> int:
        return len(self.sources)

    def __getitem__(self, idx: int):
        enc_in = torch.tensor(encode_source(self.sources[idx]), dtype=torch.long)
        dec_in = torch.tensor(encode_target_input(self.targets[idx]), dtype=torch.long)
        dec_out = torch.tensor(encode_target_output(self.targets[idx]), dtype=torch.long)
        if self.cluster_labels is not None:
            return enc_in, dec_in, dec_out, int(self.cluster_labels[idx])
        return enc_in, dec_in, dec_out


def collate_password_batch(batch):
    """Pad variable-length sequences in a batch using PAD_ID."""
    has_clusters = len(batch[0]) == 4
    enc_list = [item[0] for item in batch]
    dec_in_list = [item[1] for item in batch]
    dec_out_list = [item[2] for item in batch]

    enc_pad = pad_sequence(enc_list, batch_first=True, padding_value=PAD_ID)
    dec_in_pad = pad_sequence(dec_in_list, batch_first=True, padding_value=PAD_ID)
    dec_out_pad = pad_sequence(dec_out_list, batch_first=True, padding_value=PAD_ID)

    if has_clusters:
        labels = torch.tensor([item[3] for item in batch], dtype=torch.long)
        return enc_pad, dec_in_pad, dec_out_pad, labels
    return enc_pad, dec_in_pad, dec_out_pad
