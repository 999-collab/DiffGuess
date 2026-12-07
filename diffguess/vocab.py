"""Character vocabulary and tokenization utilities for DiffGuess."""

import string
from typing import Dict, List, Sequence

PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"
SAT_TOKEN = "<SAT>"
EOS_TOKEN = "<EOS>"

SPECIAL_TOKENS = {
    PAD_TOKEN: 0,
    UNK_TOKEN: 1,
    SAT_TOKEN: 2,
    EOS_TOKEN: 3,
}

# Printable ASCII characters (letters, digits, punctuation, space, tab).
ASCII_CHARS: List[str] = (
    list(string.ascii_letters)
    + list(string.digits)
    + list(string.punctuation)
    + [" ", "\t"]
)
VALID_CHAR_SET = set(ASCII_CHARS)


def build_vocab() -> tuple[Dict[str, int], Dict[int, str]]:
    """Build deterministic character-level vocabulary and inverse mapping."""
    token_to_idx: Dict[str, int] = dict(SPECIAL_TOKENS)
    for ch in ASCII_CHARS:
        if ch not in token_to_idx:
            token_to_idx[ch] = len(token_to_idx)
    idx_to_token: Dict[int, str] = {idx: tok for tok, idx in token_to_idx.items()}
    return token_to_idx, idx_to_token


TOKEN_TO_IDX, IDX_TO_TOKEN = build_vocab()
VOCAB_SIZE = len(TOKEN_TO_IDX)
PAD_ID = TOKEN_TO_IDX[PAD_TOKEN]
UNK_ID = TOKEN_TO_IDX[UNK_TOKEN]
SAT_ID = TOKEN_TO_IDX[SAT_TOKEN]
EOS_ID = TOKEN_TO_IDX[EOS_TOKEN]


def is_valid_password(pw: str, max_len: int = 30) -> bool:
    """Return True if password is non-empty, ASCII-only, and within max_len."""
    return 0 < len(pw) <= max_len and all(ch in VALID_CHAR_SET for ch in pw)


def encode_source(pw: str) -> List[int]:
    """Encode a source password into token IDs."""
    return [TOKEN_TO_IDX.get(ch, UNK_ID) for ch in pw]


def encode_target_input(pw: str) -> List[int]:
    """Encode a target password as decoder input (<SAT> + chars)."""
    return [SAT_ID] + [TOKEN_TO_IDX.get(ch, UNK_ID) for ch in pw]


def encode_target_output(pw: str) -> List[int]:
    """Encode a target password as decoder supervision (chars + <EOS>)."""
    return [TOKEN_TO_IDX.get(ch, UNK_ID) for ch in pw] + [EOS_ID]


def decode_tokens(token_ids: Sequence[int]) -> str:
    """Decode generated token IDs into a password string, stopping at <EOS>."""
    chars: List[str] = []
    for idx in token_ids:
        tid = int(idx)
        if tid in (PAD_ID, SAT_ID):
            continue
        if tid == EOS_ID:
            break
        tok = IDX_TO_TOKEN.get(tid, "")
        if tok == UNK_TOKEN:
            continue
        chars.append(tok)
    return "".join(chars)
