# Adapted from nanochat by Andrej Karpathy (MIT license):
#   https://github.com/karpathy/nanochat/blob/master/scripts/tok_train.py
"""
Train a BPE tokenizer with rustbpe, in the style of the GPT-4 tokenizer.

Trains on ClimbMix-400B parquets at `configs.DATA_DIR` and writes the
tokenizer + token_bytes under `configs.TOKENIZER_DIR`.
"""
import time
import argparse
import torch
from anchor_norm.gpt.tokenizer import RustBPETokenizer
from anchor_norm.gpt.configs import TokenizerConfig
from anchor_norm.gpt.datasets import ClimbMixDataset


def main() -> None:
    # -------------------------------------------------------------------------
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Train a BPE tokenizer')
    parser.add_argument('--max-chars', type=int, default=2_000_000_000, help='Maximum characters to train on (default: 2B)')
    parser.add_argument('--doc-cap', type=int, default=10_000, help='Maximum characters per document (default: 10,000)')
    parser.add_argument('--vocab-size', type=int, default=32768, help='Vocabulary size (default: 32768 = 2^15)')
    args = parser.parse_args()
    print(f"max_chars: {args.max_chars:,}")
    print(f"doc_cap: {args.doc_cap:,}")
    print(f"vocab_size: {args.vocab_size:,}")

    # -------------------------------------------------------------------------
    # Corpus iterator (raw text, callable before any tokenizer exists).
    batched_iter = ClimbMixDataset.parquets_iter_batched(split="train")
    tokenizer_dir = None  # default → configs.TOKENIZER_DIR

    # -------------------------------------------------------------------------
    # Text iterator
    def text_iterator():
        """
        1) Flatten the batches into a single iterator
        2) Crop every document to args.doc_cap characters
        3) Break when we've seen args.max_chars characters
        """
        nchars = 0
        for batch in batched_iter:
            for doc in batch:
                doc_text = doc
                if len(doc_text) > args.doc_cap:
                    doc_text = doc_text[:args.doc_cap]
                nchars += len(doc_text)
                yield doc_text
                if nchars > args.max_chars:
                    return
    text_iter = text_iterator()

    # -------------------------------------------------------------------------
    # Train the tokenizer
    t0 = time.time()
    tokconfig = TokenizerConfig(vocab_size=args.vocab_size, tokenizer_dir=tokenizer_dir)
    tokenizer = RustBPETokenizer.train_from_iterator(text_iter, tokconfig)
    t1 = time.time()
    train_time = t1 - t0
    print(f"Training time: {train_time:.2f}s")

    # -------------------------------------------------------------------------
    # Save the tokenizer to disk
    tokenizer.save(tokconfig)

    # -------------------------------------------------------------------------
    # Quick inline sanity check
    test_text = """Hello world! This is a test.
Numbers: 123, 4567, 89
Contractions: I'm, you're, it's
Special chars: @#$%^&*()
Unicode: 你好世界 🌍"""
    encoded = tokenizer.encode(test_text)
    decoded = tokenizer.decode(encoded)
    assert decoded == test_text

    # -------------------------------------------------------------------------
    # One more thing: we wish to cache a mapping from token id to number of bytes of that token
    # for efficient evaluation of bits per byte. Unlike the typical mean loss, this
    # allows us to report a loss that is invariant to the vocab size of the tokenizer.
    # The bits per byte on the validation set is then one of the primary metrics we care about.
    vocab_size = tokenizer.get_vocab_size()
    special_set = set(tokenizer.get_special_tokens())
    token_strings = [tokenizer.decode([token_id]) for token_id in range(vocab_size)]
    token_bytes = []
    for token_id in range(vocab_size):
        token_str = token_strings[token_id] # the Python string representation of this token
        if token_str in special_set:
            token_bytes.append(0) # special characters are not counted
        else:
            id_bytes = len(token_str.encode("utf-8")) # number of bytes that make up this token
            token_bytes.append(id_bytes)
    token_bytes = torch.tensor(token_bytes, dtype=torch.int32, device='cpu')
    torch.save(token_bytes, tokconfig.bytes_path)
    print(f"Saved token_bytes to {tokconfig.bytes_path}")


if __name__ == "__main__":
    main()
