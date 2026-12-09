# Adapted from nanochat by Andrej Karpathy (MIT license):
#   https://github.com/karpathy/nanochat/blob/master/nanochat/tokenizer.py
"""
BPE Tokenizer in the style of GPT-4.

Import from nanochat's tokenizer.py:
- RustBPE Tokenizer for training
- tiktoken for efficient inference
"""

import os
import pickle
import rustbpe
import tiktoken
from .configs import TokenizerConfig
import torch

# -----------------------------------------------------------------------------
# Tokenizer based on RustBPE + tiktoken combo

class RustBPETokenizer:
    """Light wrapper around tiktoken (for efficient inference) but train with rustbpe"""

    def __init__(self, enc, bos_token: str):
        self.enc = enc
        self.bos_token_id = self.enc.encode_single_token(bos_token)

    @classmethod
    def train_from_iterator(cls, text_iterator, config: TokenizerConfig):
        # 1) train using rustbpe
        tokenizer = rustbpe.Tokenizer()
        tokenizer.train_from_iterator(text_iterator, config.vocab_size_no_special, pattern=config.split_pattern)
        # 2) construct the associated tiktoken encoding for inference
        pattern = tokenizer.get_pattern()
        mergeable_ranks_list = tokenizer.get_mergeable_ranks()
        mergeable_ranks = {bytes(k): v for k, v in mergeable_ranks_list}
        tokens_offset = len(mergeable_ranks)
        special_tokens = {name: tokens_offset + i for i, name in enumerate(config.special_tokens)}
        enc = tiktoken.Encoding(
            name="rustbpe",
            pat_str=pattern,
            mergeable_ranks=mergeable_ranks,
            special_tokens=special_tokens,
        )
        return cls(enc, config.bos_token)

    @classmethod
    def from_directory(cls, config: TokenizerConfig):
        pickle_path = os.path.join(config.file_path)
        with open(pickle_path, "rb") as f:
            enc = pickle.load(f)
        return cls(enc, config.bos_token)
    
    @classmethod
    def from_pretrained(cls, tiktoken_name):
        # https://github.com/openai/tiktoken/blob/eedc8563/tiktoken_ext/openai_public.py
        enc = tiktoken.get_encoding(tiktoken_name)
        # tiktoken calls the special document delimiter token "<|endoftext|>"
        # yes this is confusing because this token is almost always PREPENDED to the beginning of the document
        # it most often is used to signal the start of a new sequence to the LLM during inference etc.
        # so in nanoChat we always use "<|bos|>" short for "beginning of sequence", but historically it is often called "<|endoftext|>".
        return cls(enc, "<|endoftext|>")

    def get_bos_token_id(self):
        return self.bos_token_id
    
    def get_vocab_size(self):
        return self.enc.n_vocab

    def get_special_tokens(self):
        return self.enc.special_tokens_set

    def id_to_token(self, id):
        return self.enc.decode([id])
    
    def encode(self, text, prepend: int | None = None, append: int | None = None, num_threads=8):
        """Encode text (str or list[str]) into token ids."""
        if isinstance(text, str):
            ids = self.enc.encode_ordinary(text)
            if prepend is not None:
                ids.insert(0, prepend)
            if append is not None:
                ids.append(append)
        elif isinstance(text, list):
            ids = self.enc.encode_ordinary_batch(text, num_threads=num_threads)
            if prepend is not None:
                for row in ids:
                    row.insert(0, prepend)
            if append is not None:
                for row in ids:
                    row.append(append)
        else:
            raise ValueError(f"Invalid input type: {type(text)}")
        return ids

    def __call__(self, *args, **kwargs):
        return self.encode(*args, **kwargs)

    def decode(self, ids):
        return self.enc.decode(ids)

    def save(self, config: TokenizerConfig):
        with open(config.file_path, "wb") as f:
            pickle.dump(self.enc, f)
        print(f"Saved tokenizer encoding to {config.file_path}")

    @classmethod
    def load_token_bytes(
        cls,
        config: TokenizerConfig,
        device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """
        Load the token-id -> byte-length tensor written by `scripts/tok_train.py`.

        Needed by `evaluations.evaluate_loss_metrics` for bits-per-byte (and to
        share its valid-token mask with the canonical-PPL pass).
        """
        t = torch.load(config.bytes_path, map_location=device, weights_only=True)
        return t.to(device)